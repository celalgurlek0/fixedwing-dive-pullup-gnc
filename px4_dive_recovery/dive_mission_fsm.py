import math
from typing import Optional

from px4_dive_recovery.dive_controller import (
    DiveRecoveryConfig,
    DiveRecoveryController,
)
from px4_dive_recovery.schemas import (
    AttitudeSetpoint,
    ControlMode,
    DivingPosition,
    HomePosition,
    MissionPhase,
    MissionStepOutput,
    PositionSetpoint,
    VehicleState,
)


class DiveMissionFSM:
    """Saf Python dalış ve kurtarma görev durum makinesi (PX4 / ROS2 bağımsız)."""

    DEFAULT_LEVELING_TICKS = 20
    CLIMB_THRUST = 0.75
    LEVEL_THRUST = 0.75

    def __init__(
        self,
        config: Optional[DiveRecoveryConfig] = None,
        controller: Optional[DiveRecoveryController] = None,
        leveling_ticks: int = DEFAULT_LEVELING_TICKS,
    ):
        if controller is not None:
            self.controller = controller
            self.config = config if config is not None else controller.config
        else:
            self.config = config if config is not None else DiveRecoveryConfig()
            self.controller = DiveRecoveryController(self.config)

        self.leveling_ticks = leveling_ticks

        self.phase: MissionPhase = MissionPhase.IDLE
        self.home_position: Optional[HomePosition] = None
        self.diving_pos: Optional[DivingPosition] = None
        self.target_lat: float = 0.0
        self.target_lon: float = 0.0

        self.diving_yaw: float = 0.0
        self.recovery_yaw_rad: float = 0.0
        self.leveling_counter: int = 0

    @property
    def is_completed(self) -> bool:
        return self.phase == MissionPhase.COMPLETED

    @property
    def is_active(self) -> bool:
        return self.phase not in (MissionPhase.IDLE, MissionPhase.COMPLETED)

    def reset(self) -> None:
        self.phase = MissionPhase.IDLE
        self.home_position = None
        self.diving_pos = None
        self.target_lat = 0.0
        self.target_lon = 0.0

        self.diving_yaw = 0.0
        self.recovery_yaw_rad = 0.0
        self.leveling_counter = 0

        self.controller.recovery_yaw_rad = 0.0
        self.controller.recovery_timer = 0.0
        self.controller.target_recovery_pitch = None
        self.controller.smoothed_target_g = 1.0

    def start(
        self,
        home_position: HomePosition,
        vehicle_state: VehicleState,
        target_lat: float,
        target_lon: float,
    ) -> DivingPosition:
        """Görevi başlatır, dalış başlangıç noktasını hesaplar ve yaklaşma fazına geçer."""
        self.home_position = home_position
        self.target_lat = target_lat
        self.target_lon = target_lon

        self.diving_pos = self.controller.compute_diving_pos(
            home_position,
            vehicle_state,
            target_lat,
            target_lon,
        )

        self.diving_yaw = 0.0
        self.recovery_yaw_rad = 0.0
        self.leveling_counter = 0
        self.phase = MissionPhase.FLYING_TO_DIVE_POSITION

        return self.diving_pos

    def get_approach_setpoint(self) -> Optional[PositionSetpoint]:
        if self.diving_pos is None:
            return None
        return PositionSetpoint(
            north=self.diving_pos.diving_pos_n,
            east=self.diving_pos.diving_pos_e,
            down=self.diving_pos.diving_pos_d,
            yaw_rad=0.0,
        )

    def get_level_flight_setpoint(self) -> AttitudeSetpoint:
        return AttitudeSetpoint(
            roll_rad=0.0,
            pitch_rad=0.0,
            yaw_rad=self.recovery_yaw_rad,
            thrust=self.LEVEL_THRUST,
        )

    def step(self, vehicle_state: VehicleState, dt: float) -> MissionStepOutput:
        """Mevcut araç durumuna göre bir kontrol adımı çalıştırır ve setpoint üretir."""
        previous_phase = self.phase

        match self.phase:
            case MissionPhase.IDLE:
                return MissionStepOutput(
                    phase=self.phase,
                    previous_phase=previous_phase,
                    control_mode=ControlMode.NONE,
                )

            case MissionPhase.FLYING_TO_DIVE_POSITION:
                if self.diving_pos is None or self.home_position is None:
                    return MissionStepOutput(
                        phase=self.phase,
                        previous_phase=previous_phase,
                        control_mode=ControlMode.NONE,
                    )

                setpoint = self.get_approach_setpoint()

                if self.controller.is_ready_to_dive(
                    self.home_position,
                    vehicle_state,
                    self.diving_pos.diving_pos_n,
                    self.diving_pos.diving_pos_e,
                    self.diving_pos.diving_pos_d,
                ):
                    self.diving_yaw = self.controller.compute_heading_to_target(
                        self.home_position,
                        vehicle_state,
                        self.target_lat,
                        self.target_lon,
                        self.home_position.start_pos_alt_amsl,
                    )
                    self.phase = MissionPhase.DIVING

                return MissionStepOutput(
                    phase=self.phase,
                    previous_phase=previous_phase,
                    control_mode=ControlMode.POSITION,
                    position_setpoint=setpoint,
                )

            case MissionPhase.DIVING:
                setpoint = AttitudeSetpoint(
                    roll_rad=0.0,
                    pitch_rad=-math.radians(self.config.DIVING_DEG),
                    yaw_rad=self.diving_yaw,
                    thrust=0.0,
                )

                if self.home_position is not None and self.controller.is_dive_min_alt_reached(
                    self.home_position,
                    vehicle_state,
                ):
                    self.controller.start_recovery(vehicle_state)
                    self.recovery_yaw_rad = self.controller.recovery_yaw_rad
                    self.phase = MissionPhase.RECOVERY

                return MissionStepOutput(
                    phase=self.phase,
                    previous_phase=previous_phase,
                    control_mode=ControlMode.ATTITUDE,
                    attitude_setpoint=setpoint,
                )

            case MissionPhase.RECOVERY:
                out = self.controller.compute_recovery_step(vehicle_state, dt)
                setpoint = AttitudeSetpoint(
                    roll_rad=out.roll_rad,
                    pitch_rad=out.pitch_rad,
                    yaw_rad=out.yaw_rad,
                    thrust=out.thrust,
                )

                if not out.is_stall_warning and out.is_recovered:
                    self.phase = MissionPhase.CLIMBING_TO_SAFE_ALT

                return MissionStepOutput(
                    phase=self.phase,
                    previous_phase=previous_phase,
                    control_mode=ControlMode.ATTITUDE,
                    attitude_setpoint=setpoint,
                    recovery_output=out,
                )

            case MissionPhase.CLIMBING_TO_SAFE_ALT:
                setpoint = AttitudeSetpoint(
                    roll_rad=0.0,
                    pitch_rad=math.radians(self.config.MAX_CLIMB_DEG),
                    yaw_rad=self.recovery_yaw_rad,
                    thrust=self.CLIMB_THRUST,
                )

                if self.home_position is not None and self.controller.is_safe_alt_reached(
                    self.home_position,
                    vehicle_state,
                ):
                    self.phase = MissionPhase.LEVELING

                return MissionStepOutput(
                    phase=self.phase,
                    previous_phase=previous_phase,
                    control_mode=ControlMode.ATTITUDE,
                    attitude_setpoint=setpoint,
                )

            case MissionPhase.LEVELING:
                setpoint = self.get_level_flight_setpoint()
                self.leveling_counter += 1

                if self.leveling_counter >= self.leveling_ticks:
                    self.phase = MissionPhase.COMPLETED

                return MissionStepOutput(
                    phase=self.phase,
                    previous_phase=previous_phase,
                    control_mode=ControlMode.ATTITUDE,
                    attitude_setpoint=setpoint,
                )

            case MissionPhase.COMPLETED:
                return MissionStepOutput(
                    phase=self.phase,
                    previous_phase=previous_phase,
                    control_mode=ControlMode.ATTITUDE,
                    attitude_setpoint=self.get_level_flight_setpoint(),
                )
