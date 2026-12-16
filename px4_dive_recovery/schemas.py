from dataclasses import dataclass
from enum import Enum
from typing import Optional

### Kalkış noktasını kaydeden veri yapısı
@dataclass
class HomePosition:
    ### Klakış noktası
    start_pos_lat_deg: float = 0.0
    start_pos_lon_deg: float = 0.0
    start_pos_alt_amsl: float = 0.0


### Dalış başlangıç konumunu kaydeden veri yapısı
@dataclass
class DivingPosition:
    ### Dalış noktası
    diving_pos_n: float = 0.0
    diving_pos_e: float = 0.0
    diving_pos_d: float = 0.0


### Aracın mevcut özelliklerini tutan veri yapısı
@dataclass
class VehicleState:
    lat_deg: float = 0.0
    lon_deg: float = 0.0
    alt_amsl: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    n: float = 0.0
    n_raw: float = 0.0


@dataclass
class RecoveryStepOutput:
    roll_rad: float
    pitch_rad: float
    yaw_rad: float
    thrust: float
    is_stall_warning: bool
    is_recovered: bool
    true_speed: float
    max_physical_g: float = 0.0
    active_target_g: float = 0.0
    pitch_up_rate_deg: float = 0.0
    target_pitch_deg: float = 0.0
    recovery_timer: float = 0.0


class MissionPhase(Enum):
    IDLE = 0
    FLYING_TO_DIVE_POSITION = 1
    DIVING = 2
    RECOVERY = 3
    CLIMBING_TO_SAFE_ALT = 4
    LEVELING = 5
    COMPLETED = 6


class ControlMode(Enum):
    NONE = 0
    POSITION = 1
    ATTITUDE = 2


@dataclass
class PositionSetpoint:
    north: float = 0.0
    east: float = 0.0
    down: float = 0.0
    yaw_rad: float = 0.0


@dataclass
class AttitudeSetpoint:
    roll_rad: float = 0.0
    pitch_rad: float = 0.0
    yaw_rad: float = 0.0
    thrust: float = 0.0


@dataclass
class MissionStepOutput:
    phase: MissionPhase
    previous_phase: MissionPhase
    control_mode: ControlMode = ControlMode.NONE
    position_setpoint: Optional[PositionSetpoint] = None
    attitude_setpoint: Optional[AttitudeSetpoint] = None
    recovery_output: Optional[RecoveryStepOutput] = None

    @property
    def phase_changed(self) -> bool:
        return self.phase != self.previous_phase
