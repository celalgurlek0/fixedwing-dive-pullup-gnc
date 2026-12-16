from dataclasses import dataclass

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