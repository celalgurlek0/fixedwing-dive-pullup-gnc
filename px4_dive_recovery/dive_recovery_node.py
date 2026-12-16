import rclpy
from rclpy.node import Node

from px4_msgs.msg import (
    VehicleCommand,
    VehicleCommandAck,
    VehicleGlobalPosition,
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleAttitudeSetpoint,
    VehicleAttitude,
    VehicleLocalPosition,
    VehicleAcceleration,
    HomePosition as Px4HomePosition
)
import time
import traceback
from rclpy.qos import QoSProfile, qos_profile_sensor_data

import pandas as pd
from datetime import datetime

from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy, QoSHistoryPolicy
from enum import Enum 
import math
from math import nan 

from typing import Optional

import numpy as np

from px4_dive_recovery.dive_controller import (
    DiveRecoveryController,
    DiveRecoveryConfig,
)

from px4_dive_recovery.schemas import (
    DivingPosition,
    HomePosition,
    VehicleState,
)


class NodeState(Enum): ### Aracın görevin hangi aşamasında olduğunu belirten Enum sınıf
    INIT = 0 ### Node oluşturuldu
    CHECKING_GPS = 1 ### Uçuş öncesi GPS ve Home kontrolü
    TRANSITION_TO_OFFBOARD = 2 ### Offboard moda geçiş komutu gönderiliyor
    AWAITING_TRANSITON_ACK = 3 ### Offboard moda geçiş komutunun kabul edilmesi bekleniyor
    FLYING_TO_DIVE_POSITION = 4 ### Kamikaze başlangıç noktasına gidiliyor
    DIVING = 5 ### Dalış başlatılıyor
    RECOVERY = 6 ### Kaçış başlatılıyor
    CLIMBING_TO_SAFE_ALT = 7 ### Güvenli irtifaya çıkılıyor
    PREPARE_LOITER = 8
    SENDING_LOITER_COMMAND = 9 ### Görev bitti loiter komutu gönderiliyor
    AWAITING_LOITER_ACK = 10 ### LOTER komutunun kabul edilmesi bekleniyor
    COMPLETED = 11
    ERROR = -1 ### Kritik Hata


class Kamikaze(Node):
    def __init__(self):

        super().__init__("dive_recovery_node")

        self.declare_parameter("target_lat", 0.0)
        self.declare_parameter("target_lon", 0.0)

        qos_profile_command_pub = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.VOLATILE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1
        )
        qos_profile_command_ack_sub = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10
        )

        # Publishers
        self.vehicle_command_publisher = self.create_publisher(
            VehicleCommand,
            "/fmu/in/vehicle_command",
            qos_profile_command_pub
        )
        self.offboard_control_mode_publisher = self.create_publisher(
            OffboardControlMode,
            "/fmu/in/offboard_control_mode",
            qos_profile_command_pub
        )
        self.trajectory_setpoint_publisher = self.create_publisher(
            TrajectorySetpoint,
            "/fmu/in/trajectory_setpoint",
            qos_profile_command_pub
        )
        self.attitude_setpoint_publisher = self.create_publisher(
            VehicleAttitudeSetpoint,
            "/fmu/in/vehicle_attitude_setpoint",
            qos_profile_command_pub
        )

        # Subscribers
        self.vehicle_gps_position_sub = self.create_subscription(
            VehicleGlobalPosition,
            '/fmu/out/vehicle_global_position',
            self.vehicle_global_position_sub_callback,
            qos_profile_sensor_data
        )
        self.home_position_sub = self.create_subscription(
            Px4HomePosition,
            '/fmu/out/home_position',
            self.home_position_sub_callback,
            qos_profile_sensor_data
        )
        self.vehicle_local_position_sub = self.create_subscription(
            VehicleLocalPosition,
            '/fmu/out/vehicle_local_position',
            self.vehicle_local_position_sub_callback,
            qos_profile_sensor_data
        )
        self.vehicle_command_ack_sub = self.create_subscription(
            VehicleCommandAck,
            "/fmu/out/vehicle_command_ack",
            self.vehicle_command_ack_sub_callback,
            qos_profile_command_ack_sub
        )
        self.vehicle_attitude_sub = self.create_subscription(
            VehicleAttitude,
            "/fmu/out/vehicle_attitude",
            self.vehicle_attitude_sub_callback,
            qos_profile_sensor_data
        )
        self.vehicle_acceleration_sub = self.create_subscription(
            VehicleAcceleration,
            "/fmu/out/vehicle_acceleration",
            self.vehicle_acceleration_sub_callback,
            qos_profile_sensor_data
        )

        param = self.get_parameter("target_lat").value
        if param is None:
            self.target_lat = 0.0
        else:
            self.target_lat = float(param)
        param = self.get_parameter("target_lon").value
        if param is None:
            self.target_lon = 0.0
        else:
            self.target_lon = float(param)

        self.has_gps_fix = False

        self.node_state = NodeState.INIT 
        self.home_position: Optional[HomePosition] = None
        self.diving_pos: Optional[DivingPosition] = None
        self.config = DiveRecoveryConfig()
        self.vehicle_state: Optional[VehicleState] = VehicleState()
        self.controller = DiveRecoveryController(self.config)

        self.diving_yaw = 0.0
        self.recovery_vx = 0.0 
        self.recovery_vy = 0.0 
        self.recovery_yaw_rad = 0.0 

        self.last_timer_time = self.get_clock().now()
        self.loiter_prep_counter = 0

        self.timer = self.create_timer(0.05, self.timer_callback)

        self._log_rows: list = []
        self._log_active_phases = {
            NodeState.DIVING,
            NodeState.RECOVERY,
            NodeState.CLIMBING_TO_SAFE_ALT,
        }
        self._log_filename = f"kamikaze_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"

    def timer_callback(self):
        try:

            current_time = self.get_clock().now()
            dt = (current_time - self.last_timer_time).nanoseconds / 1e9
            self.last_timer_time = current_time

            if dt <= 0.0 or dt > 0.5:
                dt = 0.05

            if self.node_state in self._log_active_phases and self.vehicle_state is not None:
                true_speed = math.sqrt(
                    self.vehicle_state.vx**2 +
                    self.vehicle_state.vy**2 +
                    self.vehicle_state.vz**2
                )
                self._log_rows.append({
                    "timestamp_s"   : self.get_clock().now().nanoseconds / 1e9,
                    "phase"         : self.node_state.name,
                    "alt_amsl_m"    : round(self.vehicle_state.alt_amsl, 2),
                    "true_speed_ms" : round(true_speed, 2),
                    "vx_ms"         : round(self.vehicle_state.vx, 2),
                    "vy_ms"         : round(self.vehicle_state.vy, 2),
                    "vz_ms"         : round(self.vehicle_state.vz, 2),
                    "roll_deg"      : round(self.vehicle_state.roll, 2),
                    "pitch_deg"     : round(self.vehicle_state.pitch, 2),
                    "yaw_deg"       : round(self.vehicle_state.yaw, 2),
                    "g_filtered"    : round(self.vehicle_state.n, 3),
                    "g_raw"         : round(self.vehicle_state.n_raw, 3),
                    "target_pitch_deg": round(self.controller.target_recovery_pitch, 2) if self.controller.target_recovery_pitch is not None else None,
                    "recovery_timer_s": round(self.controller.recovery_timer, 3),
                })

            """ STATE MACHINE """
            match(self.node_state):

                case NodeState.INIT:
                    self.get_logger().info("Node started, waiting GPS and Home data...")
                    self.node_state = NodeState.CHECKING_GPS

                case NodeState.CHECKING_GPS:
                    if self.home_position is not None and self.has_gps_fix:
                        self.diving_pos = self.controller.compute_diving_pos(
                            self.home_position,
                            self.vehicle_state,
                            self.target_lat,
                            self.target_lon
                        )
                        self.get_logger().warning("GPS and Home is ready, transition to OFFBOARD control mode...")
                        self.node_state = NodeState.TRANSITION_TO_OFFBOARD

                case NodeState.TRANSITION_TO_OFFBOARD:
                    self.send_offboard_hearthbeat(True, False, False)
                    if self.diving_pos is not None:
                        self.send_trajectory_pos_setpoint(
                            self.diving_pos.diving_pos_n,
                            self.diving_pos.diving_pos_e,
                            self.diving_pos.diving_pos_d
                        )
                    self.send_offboard_transition_signal()
                    self.node_state = NodeState.AWAITING_TRANSITON_ACK

                case NodeState.AWAITING_TRANSITON_ACK:
                    self.send_offboard_hearthbeat(True, False, False)
                    if self.diving_pos is not None:
                        self.send_trajectory_pos_setpoint(
                            self.diving_pos.diving_pos_n,
                            self.diving_pos.diving_pos_e,
                            self.diving_pos.diving_pos_d
                        )
                    ### waiting ack for state transition 
                case NodeState.FLYING_TO_DIVE_POSITION:
                    if self.diving_pos is not None:
                        self.send_offboard_hearthbeat(True, False, False)
                        self.send_trajectory_pos_setpoint(
                            self.diving_pos.diving_pos_n,
                            self.diving_pos.diving_pos_e,
                            self.diving_pos.diving_pos_d
                        )

                        self.get_logger().info(
                            f"------ Navigating to dive position----\n"
                            f"Lat: {self.vehicle_state.lat_deg:.7f} "
                            f"Lon: {self.vehicle_state.lon_deg :.7f} "
                            f"Alt: {self.vehicle_state.alt_amsl:.2f}m\n"
                        )

                        if self.controller.is_ready_to_dive(
                            self.home_position,
                            self.vehicle_state,
                            self.diving_pos.diving_pos_n,
                            self.diving_pos.diving_pos_e,
                            self.diving_pos.diving_pos_d):
                            self.node_state = NodeState.DIVING
                            self.diving_yaw = self.controller.compute_heading_to_target(
                                self.home_position,
                                self.vehicle_state,
                                self.target_lat, self.target_lon,
                                self.home_position.start_pos_alt_amsl
                            )
                            self.get_logger().warning("Dive point reached. Entering dive\n")

                case NodeState.DIVING:
                    self.send_offboard_hearthbeat(False, False, True)
                    self.send_attitude_setpoint(0.0, -math.radians(self.config.DIVING_DEG), self.diving_yaw, 0)

                    self.get_logger().info(
                        f"------DIVING-----\n"
                        f"velocity -> north: {self.vehicle_state.vx:.2f} m/s, "
                        f"east: {self.vehicle_state.vy:.2f} m/s, down: {self.vehicle_state.vz:.2f}\n"
                        f"attitude-> roll: {self.vehicle_state.roll:.2f}, pitch: {self.vehicle_state.pitch:.2f}\n"
                        f"altitude: {self.vehicle_state.alt_amsl:.2f}\n"
                    )

                    if self.controller.is_dive_min_alt_reached(self.home_position, self.vehicle_state):
                        self.recovery_vx = self.vehicle_state.vx
                        self.recovery_vy = self.vehicle_state.vy
                        self.controller.start_recovery(self.vehicle_state)
                        self.recovery_yaw_rad = self.controller.recovery_yaw_rad
                        self.node_state = NodeState.RECOVERY
                        self.get_logger().warning("Recovery point reached")

                case NodeState.RECOVERY:
                    """ ATTITUDE CONTROL """
                    self.send_offboard_hearthbeat(False, False, True)

                    out = self.controller.compute_recovery_step(self.vehicle_state, dt)

                    if out.is_stall_warning:
                        self.send_attitude_setpoint(
                            out.roll_rad, out.pitch_rad, out.yaw_rad, thrust=out.thrust
                        )
                        self.get_logger().warning(f"STALL detected! Velocity: {out.true_speed:.1f} m/s")
                    else:
                        self.send_attitude_setpoint(
                            out.roll_rad, out.pitch_rad, out.yaw_rad, thrust=out.thrust
                        )

                        self.get_logger().info(
                            f"\n----------RECOVERY-----------\n"
                            f"True Airspeed  : {out.true_speed:.1f} m/s\n"
                            f"Max Physical G : {out.max_physical_g:.2f} G (Speed-limited)\n"
                            f"Active Target G: {out.active_target_g:.2f} G (Commanded)\n"
                            f"Pitch-Up Rate  : {out.pitch_up_rate_deg:.1f} deg/s\n"
                            f"Current Pitch  : {self.vehicle_state.pitch:.1f} deg\n"
                            f"Target Pitch   : {out.target_pitch_deg:.1f} deg\n"
                            f"Altitude (AMSL): {self.vehicle_state.alt_amsl:.1f} m\n"
                            f"Measured Load G: {self.vehicle_state.n:.2f} G\n"
                            f"Raw Load G     : {self.vehicle_state.n_raw:.2f} G\n"
                            f"Recovery Time  : {out.recovery_timer:.1f} s\n"
                        )

                        if out.is_recovered:
                            self.node_state = NodeState.CLIMBING_TO_SAFE_ALT
                            self.get_logger().warning("Recovery done, climbing to safe altitude.")

                case NodeState.CLIMBING_TO_SAFE_ALT:
                    self.send_offboard_hearthbeat(False, False, True)

                    self.get_logger().info(
                        f"\n-----------CLIMB-------------\n"
                        f"Current Pitch  : {self.vehicle_state.pitch:.1f} deg\n"
                        f"Altitude (AMSL): {self.vehicle_state.alt_amsl:.1f} m\n"
                        f"Measured Load G: {self.vehicle_state.n:.2f} G\n"
                        f"Raw Load G     : {self.vehicle_state.n_raw:.2f} G\n"
                    )


                    self.send_attitude_setpoint(
                        roll=0.0,
                        pitch=math.radians(self.config.MAX_CLIMB_DEG),
                        yaw=self.recovery_yaw_rad,
                        thrust=0.75
                    )

                    if self.controller.is_safe_alt_reached(self.home_position, self.vehicle_state):
                        self.node_state = NodeState.PREPARE_LOITER

                case NodeState.PREPARE_LOITER:

                    self.send_offboard_hearthbeat(False, False, True)
                    self.send_attitude_setpoint(
                        roll=0.0,
                        pitch=math.radians(0.0),
                        yaw=self.recovery_yaw_rad,
                        thrust=0.75
                    )
                    self.loiter_prep_counter += 1

                    if self.loiter_prep_counter >= 20:
                        self.node_state = NodeState.SENDING_LOITER_COMMAND

                case NodeState.SENDING_LOITER_COMMAND:

                    self.send_offboard_hearthbeat(False, False, True)
                    self.send_attitude_setpoint(
                        roll=0.0,
                        pitch=math.radians(0.0),
                        yaw=self.recovery_yaw_rad,
                        thrust=0.75
                    )

                    self.send_loiter_command()
                    self.node_state = NodeState.AWAITING_LOITER_ACK

                case NodeState.AWAITING_LOITER_ACK:
                    self.send_offboard_hearthbeat(False, False, True)
                    self.send_attitude_setpoint(
                        roll=0.0,
                        pitch=math.radians(0.0),
                        yaw=self.recovery_yaw_rad,
                        thrust=0.75
                    )
                    # waiting ack for state transition 
                    pass
                case NodeState.COMPLETED:
                    self.get_logger().info("Mission complated.", once=True)

                case NodeState.ERROR:
                    pass

        except Exception as e:
            self.get_logger().error(f"Error in timer callback: {str(e)}\n{traceback.format_exc()}")

    def home_position_sub_callback(self, msg: Px4HomePosition):
        if not (msg.valid_hpos and msg.valid_alt):
            return

        if self.home_position is None:
            self.home_position = HomePosition()
            self.home_position.start_pos_lat_deg = msg.lat
            self.home_position.start_pos_lon_deg = msg.lon
            self.home_position.start_pos_alt_amsl = msg.alt

            self.get_logger().warning(
                f"--- HomePosition Saved ---\n"
                f"Lat: {self.home_position.start_pos_lat_deg:.7f}\n"
                f"Lon: {self.home_position.start_pos_lon_deg :.7f}\n"
                f"Alt: {self.home_position.start_pos_alt_amsl:.2f}m\n"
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

        roll, pitch, yaw = self.controller.quaternion_to_euler(msg.q)

        self.vehicle_state.roll = math.degrees(roll)
        self.vehicle_state.pitch = math.degrees(pitch)
        self.vehicle_state.yaw = math.degrees(yaw)

    def vehicle_command_ack_sub_callback(self, msg: VehicleCommandAck):

        ### Gönderdiğimiz komuta px4 içinde kabul edilip edilmediğini kontrol ediyoruz
        expected_cmds = (
            VehicleCommand.VEHICLE_CMD_DO_SET_MODE,
        )

        ### Harici komutları görmezden geliyoruz
        if msg.command not in expected_cmds:
            return

        match(msg.result):

            ### VEHICLE_CMD_RESULT_ACCEPTED = komut kabul edildi
            ### Durumu güncelliyoruz
            case VehicleCommandAck.VEHICLE_CMD_RESULT_ACCEPTED:
                if self.node_state == NodeState.AWAITING_TRANSITON_ACK:
                    self.get_logger().info("OFFBOARD'A GEÇİŞ KABUL EDİLDE -> Kamikaze konumuna yöneliniyor.")
                    self.node_state = NodeState.FLYING_TO_DIVE_POSITION
                elif self.node_state == NodeState.AWAITING_LOITER_ACK:
                    self.get_logger().info("LOİTER KABUL EDİLDİ. Görev tamamlandı.")
                    self.node_state = NodeState.COMPLETED

            ### VEHICLE_CMD_RESULT_TEMPORARILY_REJECTED = Sistem meşgul ya da şartlar henüz oluşmadı.
            ### Tekrar komut gönderiyoruz
            case VehicleCommandAck.VEHICLE_CMD_RESULT_TEMPORARILY_REJECTED:
                if self.node_state == NodeState.AWAITING_TRANSITON_ACK:
                    self.send_offboard_transition_signal()
                elif self.node_state == NodeState.AWAITING_LOITER_ACK:
                    self.send_loiter_command()

            ### VEHICLE_CMD_RESULT_DENIED = Komut geçersiz veya parametreler yanlış.
            case VehicleCommandAck.VEHICLE_CMD_RESULT_DENIED:
                self.get_logger().info(
                    f"DENIED: command={msg.command}, result={msg.result}"
                )
                self.node_state = NodeState.ERROR

            ### VEHICLE_CMD_RESULT_FAILED = yürütme başarısız
            case VehicleCommandAck.VEHICLE_CMD_RESULT_FAILED:
                self.get_logger().info(
                    f"FAILED: command={msg.command}, result={msg.result}"
                )
                self.node_state = NodeState.ERROR

            ### VEHICLE_CMD_RESULT_UNSUPPORTED = desteklenmeyen komut (bu duruma girmez herhalde ama yine de ekledim)
            case VehicleCommandAck.VEHICLE_CMD_RESULT_UNSUPPORTED:
                self.get_logger().info(
                    f"UNSUPPORTED: command={msg.command}, result={msg.result}"
                )
                self.node_state = NodeState.ERROR

    def vehicle_acceleration_sub_callback(self, msg: VehicleAcceleration):
        ax = msg.xyz[0]
        ay = msg.xyz[1]
        az = msg.xyz[2]

        g_filtered, g_raw = self.controller.filter_g_load(ax, ay, az)

        self.vehicle_state.n = g_filtered
        self.vehicle_state.n_raw = g_raw

    def send_loiter_command(self):
        msg = VehicleCommand()
        msg.timestamp = self.get_clock().now().nanoseconds // 1000
        msg.command = VehicleCommand.VEHICLE_CMD_DO_SET_MODE
        msg.param1 = 1.0   # MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
        msg.param2 = 4.0   # PX4_CUSTOM_MAIN_MODE enumu 4 numara
        msg.param3 = 3.0   # PX4_CUSTOM_SUB_MODE_AUTO enumu 3 numara
        msg.target_system = 1
        msg.target_component = 1
        msg.source_system = 1
        msg.source_component = 1
        msg.from_external = True
        self.vehicle_command_publisher.publish(msg)

    def send_offboard_hearthbeat(self, position: bool, velocity: bool, attitude: bool):
        try:
            msg = OffboardControlMode()
            msg.timestamp = self.get_clock().now().nanoseconds//1000

            msg.position = position
            msg.velocity = velocity
            msg.acceleration = False
            msg.attitude = attitude
            msg.body_rate = False

            msg.thrust_and_torque = False
            msg.direct_actuator = False

            self.offboard_control_mode_publisher.publish(msg)

        except Exception as e:
            self.get_logger().error(f"Error sending offboard hearthbeat: {str(e)}")

    def send_offboard_transition_signal(self):
        try:
            msg = VehicleCommand()
            msg.timestamp = self.get_clock().now().nanoseconds // 1000
            msg.command = VehicleCommand.VEHICLE_CMD_DO_SET_MODE
            msg.param1 = 1.0
            msg.param2 = 6.0
            msg.target_system = 1
            msg.target_component = 1
            msg.source_system = 1
            msg.source_component = 1
            msg.from_external = True

            self.vehicle_command_publisher.publish(msg)
            self.get_logger().info("OFFBOARD mode command gönderildi.")

        except Exception as e:
            self.get_logger().error(f"Error sending offboard transition signal: {str(e)}")

    def send_trajectory_pos_setpoint(self, x: float, y: float, z: float, yaw: float = 0.0):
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
            self.get_logger().error(f"Error sending offboard setpoint: {str(e)}")

    def send_trajectory_vel_setpoint(self, v1: float, v2: float, v3: float, yaw: float = 0.0):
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
            self.get_logger().error(f"Error sending offboard setpoint: {str(e)}")

    ### Radyan cinsinden alıyor paremetreleri
    def send_attitude_setpoint(self, roll, pitch, yaw, thrust: float = 0.0):
        try:
            msg = VehicleAttitudeSetpoint()
            msg.timestamp = self.get_clock().now().nanoseconds // 1000

            q = self.controller.euler_to_quaternion(roll, pitch, yaw)

            msg.q_d = [float(q[0]), float(q[1]), float(q[2]), float(q[3])]

            msg.thrust_body = [float(thrust), 0.0, 0.0]

            self.attitude_setpoint_publisher.publish(msg)
        except Exception as e:
            self.get_logger().error(f"Attitude setpoint gönderilirken hata: {str(e)}")


def main(args=None):
    rclpy.init(args=args)
    node = Kamikaze()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node._log_rows:
            try:
                df = pd.DataFrame(node._log_rows)
                with pd.ExcelWriter(node._log_filename, engine="openpyxl") as writer:
                    df.to_excel(writer, sheet_name="Tüm Fazlar", index=False)
                    for phase_name, group in df.groupby("phase"):
                        group.to_excel(writer, sheet_name=phase_name[:31], index=False)
                print(f"[LOG] Kaydedildi: {node._log_filename}")
            except Exception as e:
                print(f"[LOG] Kayıt hatası: {str(e)}")
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()