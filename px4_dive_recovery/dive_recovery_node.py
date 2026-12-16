from datetime import datetime
from enum import Enum
import math
from math import nan
import traceback
from typing import Optional

import pandas as pd
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    QoSDurabilityPolicy,
    QoSHistoryPolicy,
    QoSProfile,
    QoSReliabilityPolicy,
    qos_profile_sensor_data,
)

from px4_msgs.msg import (
    HomePosition as Px4HomePosition,
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleAcceleration,
    VehicleAttitude,
    VehicleAttitudeSetpoint,
    VehicleCommand,
    VehicleCommandAck,
    VehicleGlobalPosition,
    VehicleLocalPosition,
)

from px4_dive_recovery.dive_controller import DiveRecoveryConfig
from px4_dive_recovery.dive_mission_fsm import DiveMissionFSM
from px4_dive_recovery.schemas import (
    ControlMode,
    HomePosition,
    MissionPhase,
    MissionStepOutput,
    VehicleState,
)


class NodeState(Enum):
    INIT = 0
    CHECKING_GPS = 1
    TRANSITION_TO_OFFBOARD = 2
    AWAITING_TRANSITION_ACK = 3
    EXECUTING_MISSION = 4
    SENDING_LOITER_COMMAND = 5
    AWAITING_LOITER_ACK = 6
    COMPLETED = 7
    ERROR = -1


class DiveRecoveryNode(Node):
    def __init__(self):
        super().__init__("dive_recovery_node")

        self.declare_parameter("target_lat", 0.0)
        self.declare_parameter("target_lon", 0.0)

        qos_command_pub = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )
        qos_command_ack_sub = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.vehicle_command_publisher = self.create_publisher(
            VehicleCommand,
            "/fmu/in/vehicle_command",
            qos_command_pub,
        )
        self.offboard_control_mode_publisher = self.create_publisher(
            OffboardControlMode,
            "/fmu/in/offboard_control_mode",
            qos_command_pub,
        )
        self.trajectory_setpoint_publisher = self.create_publisher(
            TrajectorySetpoint,
            "/fmu/in/trajectory_setpoint",
            qos_command_pub,
        )
        self.attitude_setpoint_publisher = self.create_publisher(
            VehicleAttitudeSetpoint,
            "/fmu/in/vehicle_attitude_setpoint",
            qos_command_pub,
        )

        self.vehicle_gps_position_sub = self.create_subscription(
            VehicleGlobalPosition,
            "/fmu/out/vehicle_global_position",
            self.vehicle_global_position_sub_callback,
            qos_profile_sensor_data,
        )
        self.home_position_sub = self.create_subscription(
            Px4HomePosition,
            "/fmu/out/home_position",
            self.home_position_sub_callback,
            qos_profile_sensor_data,
        )
        self.vehicle_local_position_sub = self.create_subscription(
            VehicleLocalPosition,
            "/fmu/out/vehicle_local_position",
            self.vehicle_local_position_sub_callback,
            qos_profile_sensor_data,
        )
        self.vehicle_command_ack_sub = self.create_subscription(
            VehicleCommandAck,
            "/fmu/out/vehicle_command_ack",
            self.vehicle_command_ack_sub_callback,
            qos_command_ack_sub,
        )
        self.vehicle_attitude_sub = self.create_subscription(
            VehicleAttitude,
            "/fmu/out/vehicle_attitude",
            self.vehicle_attitude_sub_callback,
            qos_profile_sensor_data,
        )
        self.vehicle_acceleration_sub = self.create_subscription(
            VehicleAcceleration,
            "/fmu/out/vehicle_acceleration",
            self.vehicle_acceleration_sub_callback,
            qos_profile_sensor_data,
        )

        param = self.get_parameter("target_lat").value
        self.target_lat = 0.0 if param is None else float(param)

        param = self.get_parameter("target_lon").value
        self.target_lon = 0.0 if param is None else float(param)

        self.has_gps_fix = False
        self.node_state = NodeState.INIT
        self.home_position: Optional[HomePosition] = None
        self.vehicle_state: VehicleState = VehicleState()

        self.config = DiveRecoveryConfig()
        self.fsm = DiveMissionFSM(self.config)

        self.last_timer_time = self.get_clock().now()
        self.timer = self.create_timer(0.05, self.timer_callback)

        self._log_rows: list = []
        self._log_active_phases = {
            MissionPhase.DIVING,
            MissionPhase.RECOVERY,
            MissionPhase.CLIMBING_TO_SAFE_ALT,
        }
        self._log_filename = (
            f"dive_recovery_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        )

    def timer_callback(self):
        try:
            current_time = self.get_clock().now()
            dt = (current_time - self.last_timer_time).nanoseconds / 1e9
            self.last_timer_time = current_time

            if dt <= 0.0 or dt > 0.5:
                dt = 0.05

            if (
                self.node_state == NodeState.EXECUTING_MISSION
                and self.fsm.phase in self._log_active_phases
                and self.vehicle_state is not None
            ):
                self._append_telemetry_log()

            match self.node_state:
                case NodeState.INIT:
                    self.get_logger().info(
                        "Node initialized; waiting for GPS fix and home position."
                    )
                    self.node_state = NodeState.CHECKING_GPS

                case NodeState.CHECKING_GPS:
                    if self.home_position is not None and self.has_gps_fix:
                        self.fsm.start(
                            self.home_position,
                            self.vehicle_state,
                            self.target_lat,
                            self.target_lon,
                        )
                        self.get_logger().warning(
                            "GPS and home position ready; requesting OFFBOARD mode."
                        )
                        self.node_state = NodeState.TRANSITION_TO_OFFBOARD

                case NodeState.TRANSITION_TO_OFFBOARD:
                    self._publish_approach_setpoint()
                    self.send_offboard_transition_signal()
                    self.node_state = NodeState.AWAITING_TRANSITION_ACK

                case NodeState.AWAITING_TRANSITION_ACK:
                    self._publish_approach_setpoint()

                case NodeState.EXECUTING_MISSION:
                    output = self.fsm.step(self.vehicle_state, dt)
                    self._publish_mission_output(output)
                    self._log_mission_step(output)

                    if self.fsm.is_completed:
                        self.node_state = NodeState.SENDING_LOITER_COMMAND

                case NodeState.SENDING_LOITER_COMMAND:
                    self._publish_level_flight_setpoint()
                    self.send_loiter_command()
                    self.node_state = NodeState.AWAITING_LOITER_ACK

                case NodeState.AWAITING_LOITER_ACK:
                    self._publish_level_flight_setpoint()

                case NodeState.COMPLETED:
                    self.get_logger().info("Mission completed.", once=True)

                case NodeState.ERROR:
                    pass

        except Exception as e:
            self.get_logger().error(
                f"Timer callback error: {e}\n{traceback.format_exc()}"
            )

    def _append_telemetry_log(self):
        true_speed = math.sqrt(
            self.vehicle_state.vx**2
            + self.vehicle_state.vy**2
            + self.vehicle_state.vz**2
        )
        target_pitch = self.fsm.controller.target_recovery_pitch
        self._log_rows.append(
            {
                "timestamp_s": self.get_clock().now().nanoseconds / 1e9,
                "phase": self.fsm.phase.name,
                "alt_amsl_m": round(self.vehicle_state.alt_amsl, 2),
                "true_speed_ms": round(true_speed, 2),
                "vx_ms": round(self.vehicle_state.vx, 2),
                "vy_ms": round(self.vehicle_state.vy, 2),
                "vz_ms": round(self.vehicle_state.vz, 2),
                "roll_deg": round(self.vehicle_state.roll, 2),
                "pitch_deg": round(self.vehicle_state.pitch, 2),
                "yaw_deg": round(self.vehicle_state.yaw, 2),
                "g_filtered": round(self.vehicle_state.n, 3),
                "g_raw": round(self.vehicle_state.n_raw, 3),
                "target_pitch_deg": (
                    round(target_pitch, 2) if target_pitch is not None else None
                ),
                "recovery_timer_s": round(self.fsm.controller.recovery_timer, 3),
            }
        )

    def _publish_approach_setpoint(self):
        self.send_offboard_heartbeat(True, False, False)
        sp = self.fsm.get_approach_setpoint()
        if sp is not None:
            self.send_trajectory_pos_setpoint(sp.north, sp.east, sp.down, sp.yaw_rad)

    def _publish_level_flight_setpoint(self):
        self.send_offboard_heartbeat(False, False, True)
        sp = self.fsm.get_level_flight_setpoint()
        self.send_attitude_setpoint(
            roll=sp.roll_rad,
            pitch=sp.pitch_rad,
            yaw=sp.yaw_rad,
            thrust=sp.thrust,
        )

    def _publish_mission_output(self, output: MissionStepOutput):
        if (
            output.control_mode == ControlMode.POSITION
            and output.position_setpoint is not None
        ):
            sp = output.position_setpoint
            self.send_offboard_heartbeat(True, False, False)
            self.send_trajectory_pos_setpoint(sp.north, sp.east, sp.down, sp.yaw_rad)
        elif (
            output.control_mode == ControlMode.ATTITUDE
            and output.attitude_setpoint is not None
        ):
            sp = output.attitude_setpoint
            self.send_offboard_heartbeat(False, False, True)
            self.send_attitude_setpoint(
                roll=sp.roll_rad,
                pitch=sp.pitch_rad,
                yaw=sp.yaw_rad,
                thrust=sp.thrust,
            )

    def _log_mission_step(self, output: MissionStepOutput):
        match output.previous_phase:
            case MissionPhase.FLYING_TO_DIVE_POSITION:
                self.get_logger().info(
                    f"[APPROACH] lat={self.vehicle_state.lat_deg:.7f} "
                    f"lon={self.vehicle_state.lon_deg:.7f} "
                    f"alt={self.vehicle_state.alt_amsl:.2f}m"
                )
                if output.phase_changed and output.phase == MissionPhase.DIVING:
                    self.get_logger().warning("Dive entry reached; entering dive.")

            case MissionPhase.DIVING:
                self.get_logger().info(
                    f"[DIVING] v=({self.vehicle_state.vx:.1f}, {self.vehicle_state.vy:.1f}, "
                    f"{self.vehicle_state.vz:.1f}) m/s "
                    f"roll={self.vehicle_state.roll:.1f}deg "
                    f"pitch={self.vehicle_state.pitch:.1f}deg "
                    f"alt={self.vehicle_state.alt_amsl:.1f}m"
                )
                if output.phase_changed and output.phase == MissionPhase.RECOVERY:
                    self.get_logger().warning(
                        "Minimum dive altitude reached; starting pull-up recovery."
                    )

            case MissionPhase.RECOVERY:
                out = output.recovery_output
                if out is None:
                    return
                if out.is_stall_warning:
                    self.get_logger().warning(
                        f"[RECOVERY] Stall protection active: V={out.true_speed:.1f} m/s"
                    )
                else:
                    self.get_logger().info(
                        f"[RECOVERY] V={out.true_speed:.1f} m/s "
                        f"G={self.vehicle_state.n:.2f} (cmd={out.active_target_g:.2f}, max={out.max_physical_g:.2f}) "
                        f"q={out.pitch_up_rate_deg:.1f}deg/s "
                        f"pitch={self.vehicle_state.pitch:.1f}->{out.target_pitch_deg:.1f}deg "
                        f"alt={self.vehicle_state.alt_amsl:.1f}m t={out.recovery_timer:.1f}s"
                    )
                    if (
                        output.phase_changed
                        and output.phase == MissionPhase.CLIMBING_TO_SAFE_ALT
                    ):
                        self.get_logger().warning(
                            "Recovery complete; climbing to safe altitude."
                        )

            case MissionPhase.CLIMBING_TO_SAFE_ALT:
                self.get_logger().info(
                    f"[CLIMB] pitch={self.vehicle_state.pitch:.1f}deg "
                    f"alt={self.vehicle_state.alt_amsl:.1f}m "
                    f"G={self.vehicle_state.n:.2f} (raw={self.vehicle_state.n_raw:.2f})"
                )

    def home_position_sub_callback(self, msg: Px4HomePosition):
        if not (msg.valid_hpos and msg.valid_alt):
            return

        if self.home_position is None:
            self.home_position = HomePosition(
                lat_deg=msg.lat,
                lon_deg=msg.lon,
                alt_amsl=msg.alt,
            )
            self.get_logger().warning(
                f"Home position set: lat={self.home_position.lat_deg:.7f} "
                f"lon={self.home_position.lon_deg:.7f} "
                f"alt={self.home_position.alt_amsl:.2f}m"
            )

    def vehicle_global_position_sub_callback(self, msg: VehicleGlobalPosition):
        self.vehicle_state.lat_deg = msg.lat
        self.vehicle_state.lon_deg = msg.lon
        self.vehicle_state.alt_amsl = msg.alt
        self.has_gps_fix = True

    def vehicle_local_position_sub_callback(self, msg: VehicleLocalPosition):
        self.vehicle_state.vx = msg.vx
        self.vehicle_state.vy = msg.vy
        self.vehicle_state.vz = msg.vz

    def vehicle_attitude_sub_callback(self, msg: VehicleAttitude):
        roll, pitch, yaw = self.fsm.controller.quaternion_to_euler(msg.q)
        self.vehicle_state.roll = math.degrees(roll)
        self.vehicle_state.pitch = math.degrees(pitch)
        self.vehicle_state.yaw = math.degrees(yaw)

    def vehicle_command_ack_sub_callback(self, msg: VehicleCommandAck):
        if msg.command != VehicleCommand.VEHICLE_CMD_DO_SET_MODE:
            return

        match msg.result:
            case VehicleCommandAck.VEHICLE_CMD_RESULT_ACCEPTED:
                if self.node_state == NodeState.AWAITING_TRANSITION_ACK:
                    self.get_logger().info("OFFBOARD mode accepted; starting mission.")
                    self.node_state = NodeState.EXECUTING_MISSION
                elif self.node_state == NodeState.AWAITING_LOITER_ACK:
                    self.get_logger().info("LOITER mode accepted; mission completed.")
                    self.node_state = NodeState.COMPLETED

            case VehicleCommandAck.VEHICLE_CMD_RESULT_TEMPORARILY_REJECTED:
                if self.node_state == NodeState.AWAITING_TRANSITION_ACK:
                    self.send_offboard_transition_signal()
                elif self.node_state == NodeState.AWAITING_LOITER_ACK:
                    self.send_loiter_command()

            case (
                VehicleCommandAck.VEHICLE_CMD_RESULT_DENIED
                | VehicleCommandAck.VEHICLE_CMD_RESULT_FAILED
                | VehicleCommandAck.VEHICLE_CMD_RESULT_UNSUPPORTED
            ):
                self.get_logger().error(
                    f"Mode command rejected: command={msg.command} result={msg.result}"
                )
                self.node_state = NodeState.ERROR

    def vehicle_acceleration_sub_callback(self, msg: VehicleAcceleration):
        ax, ay, az = msg.xyz[0], msg.xyz[1], msg.xyz[2]
        g_filtered, g_raw = self.fsm.controller.filter_g_load(ax, ay, az)
        self.vehicle_state.n = g_filtered
        self.vehicle_state.n_raw = g_raw

    def send_loiter_command(self):
        msg = VehicleCommand()
        msg.timestamp = self.get_clock().now().nanoseconds // 1000
        msg.command = VehicleCommand.VEHICLE_CMD_DO_SET_MODE
        # PX4 custom mode: AUTO (4) -> LOITER (3)
        msg.param1 = 1.0
        msg.param2 = 4.0
        msg.param3 = 3.0
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self.vehicle_command_publisher.publish(msg)

    def send_offboard_heartbeat(self, position: bool, velocity: bool, attitude: bool):
        try:
            msg = OffboardControlMode()
            msg.timestamp = self.get_clock().now().nanoseconds // 1000
            msg.position = position
            msg.velocity = velocity
            msg.acceleration = False
            msg.attitude = attitude
            msg.body_rate = False
            msg.thrust_and_torque = False
            msg.direct_actuator = False
            self.offboard_control_mode_publisher.publish(msg)
        except Exception as e:
            self.get_logger().error(f"Failed to send offboard heartbeat: {e}")

    def send_offboard_transition_signal(self):
        try:
            msg = VehicleCommand()
            msg.timestamp = self.get_clock().now().nanoseconds // 1000
            msg.command = VehicleCommand.VEHICLE_CMD_DO_SET_MODE
            # PX4 custom mode: OFFBOARD (6)
            msg.param1 = 1.0
            msg.param2 = 6.0
            msg.target_system = 1
            msg.target_component = 1
            msg.source_system = 1
            msg.source_component = 1
            msg.from_external = True
            self.vehicle_command_publisher.publish(msg)
            self.get_logger().info("OFFBOARD mode command sent.")
        except Exception as e:
            self.get_logger().error(f"Failed to send OFFBOARD command: {e}")

    def send_trajectory_pos_setpoint(
        self, x: float, y: float, z: float, yaw: float = 0.0
    ):
        try:
            msg = TrajectorySetpoint()
            msg.timestamp = self.get_clock().now().nanoseconds // 1000
            msg.position = [x, y, z]
            msg.velocity = [nan, nan, nan]
            msg.acceleration = [nan, nan, nan]
            msg.yaw = yaw
            msg.yawspeed = nan
            self.trajectory_setpoint_publisher.publish(msg)
        except Exception as e:
            self.get_logger().error(f"Failed to send position setpoint: {e}")

    def send_trajectory_vel_setpoint(
        self, v1: float, v2: float, v3: float, yaw: float = 0.0
    ):
        try:
            msg = TrajectorySetpoint()
            msg.timestamp = self.get_clock().now().nanoseconds // 1000
            msg.position = [nan, nan, nan]
            msg.velocity = [v1, v2, v3]
            msg.acceleration = [nan, nan, nan]
            msg.yaw = yaw
            msg.yawspeed = nan
            self.trajectory_setpoint_publisher.publish(msg)
        except Exception as e:
            self.get_logger().error(f"Failed to send velocity setpoint: {e}")

    def send_attitude_setpoint(
        self, roll: float, pitch: float, yaw: float, thrust: float = 0.0
    ):
        try:
            msg = VehicleAttitudeSetpoint()
            msg.timestamp = self.get_clock().now().nanoseconds // 1000
            q = self.fsm.controller.euler_to_quaternion(roll, pitch, yaw)
            msg.q_d = [float(q[0]), float(q[1]), float(q[2]), float(q[3])]
            msg.thrust_body = [float(thrust), 0.0, 0.0]
            self.attitude_setpoint_publisher.publish(msg)
        except Exception as e:
            self.get_logger().error(f"Failed to send attitude setpoint: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = DiveRecoveryNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node._log_rows:
            try:
                df = pd.DataFrame(node._log_rows)
                with pd.ExcelWriter(node._log_filename, engine="openpyxl") as writer:
                    df.to_excel(writer, sheet_name="All Phases", index=False)
                    for phase_name, group in df.groupby("phase"):
                        group.to_excel(writer, sheet_name=phase_name[:31], index=False)
                print(f"[LOG] Saved: {node._log_filename}")
            except Exception as e:
                print(f"[LOG] Save failed: {e}")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
