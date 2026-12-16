from dataclasses import dataclass
import math

from typing import Optional
from typing import Tuple

from px4_dive_recovery.schemas import HomePosition, DivingPosition, VehicleState, RecoveryStepOutput
from px4_dive_recovery.g_load_estimator import GLoadEstimator, GRAVITY

@dataclass
class DiveRecoveryConfig:

    DIVING_START_ALT_AGL: float = 100.0
    DIVING_DEG: float = 50.0
    DIVING_HIGHT: float = 105.0
    DIVING_MIN_ALT_AGL: float = 50.0

    TARGET_RECOVERY_G: float = 3.2
    STALL_SPEED_MARGIN: float = 18 
    MAX_SAFE_PITCH_RATE_DEG: float = 35 
    MIN_SAFE_PITCH_RATE_DEG: float = 10 
    MAX_G_RATE: float = 2.5 

    MAX_CLIMB_DEG: float = 10 
    SAFE_FLY_ALT_AGL: float = 60 

class DiveRecoveryController:
    def __init__(self, config: Optional[DiveRecoveryConfig] = None):

        self.config = config if config is not None else DiveRecoveryConfig()

        self.recovery_yaw_rad = 0.0 
        self.recovery_timer = 0.0 
        self.target_recovery_pitch: Optional[float] = None
        self.smoothed_target_g = 1.0

        self.g_estimator = GLoadEstimator()

    def filter_g_load(self, ax: float, ay: float, az: float) -> Tuple[float, float]:

        g_raw = math.sqrt(ax**2 + ay**2 + az**2) / 9.80665

        g_filtered = self.g_estimator.filter(ax, ay, az)

        return g_filtered, g_raw

    def start_recovery(self, vehicle_state: VehicleState):
        self.recovery_yaw_rad = math.radians(vehicle_state.yaw)
        self.recovery_timer = 0.0
        self.target_recovery_pitch = None
        self.smoothed_target_g = 1.0

    def is_dive_min_alt_reached(self,
                                home_position: HomePosition,
                                vehicle_state: VehicleState) -> bool:
        div_min_alt_amsl = home_position.start_pos_alt_amsl + self.config.DIVING_MIN_ALT_AGL
        return vehicle_state.alt_amsl <= div_min_alt_amsl

    def is_safe_alt_reached(self,
                            home_position: HomePosition,
                            vehicle_state: VehicleState) -> bool:
        safe_fly_alt_amsl = home_position.start_pos_alt_amsl + self.config.SAFE_FLY_ALT_AGL
        return vehicle_state.alt_amsl >= safe_fly_alt_amsl

    def compute_recovery_step(self,
                              vehicle_state: VehicleState,
                              dt: float) -> RecoveryStepOutput:
    
        true_speed = math.sqrt(
            vehicle_state.vx**2 +
            vehicle_state.vy**2 +
            vehicle_state.vz**2
        )
        # for 0/0 error:
        if true_speed < 10.0: true_speed = 10.0

        if self.target_recovery_pitch is None:
            self.target_recovery_pitch = vehicle_state.pitch

        """ STALL SAFETY"""
        if true_speed < self.config.STALL_SPEED_MARGIN:
            #Prevent stall by capping pitch-up
            target_pitch_rad = math.radians(self.target_recovery_pitch)
            pitch_up_rate_deg = 0.0
            return RecoveryStepOutput(
                roll_rad=0.0,
                pitch_rad=target_pitch_rad,
                yaw_rad=self.recovery_yaw_rad,
                thrust=1.0,
                is_stall_warning=True,
                #logs
                is_recovered=False,
                true_speed=true_speed,
                pitch_up_rate_deg=pitch_up_rate_deg,
                target_pitch_deg=self.target_recovery_pitch,
                recovery_timer=self.recovery_timer,
            )

        """ PITCH RATE CALCULATION """
        max_safe_q_rad = math.radians(self.config.MAX_SAFE_PITCH_RATE_DEG)
        pitch_rad = math.radians(vehicle_state.pitch)

        ### dönüş hızını belirlerken üç ayrı kontrol yapıp en uygun oalnı seçeceğiz

        ### Mevcut hızıda maksimum dönüş hızını kullanaırsan ne kadar G yükü biner ?
        ### Bu fiziksel bir sınır bunu geçersek stall'a düşeriz
        ### Anderson Hocamın denklemi: n_max = (q * V / g) + cos(pitch)
        max_physical_g = (max_safe_q_rad * true_speed / GRAVITY) + math.cos(pitch_rad)

        ### G yükünü 0 dan 3.4 e çıkarmak kanatları kırabilir.
        ### Bu yüzden G yükünü saniyede ne kadar arttırabileceğimiz ile ilgili bir sınır kullanıyoruz
        ### Bu fiziksel bir sınır bunu geçersek aknatlar kırılabilir
        ### Bu sınırı kullanırsak ne kadar G yükü biner ?
        self.smoothed_target_g += self.config.MAX_G_RATE * dt

        ### G hesaplarımızdan küçük olanı seçiyoruz
        active_target_g = min(self.smoothed_target_g, max_physical_g)

        ### G hesabımızın hedeflediğimiz (güvenli) G'den yüksek olmadığından emin oluyoruz
        if active_target_g > self.config.TARGET_RECOVERY_G:
            active_target_g = self.config.TARGET_RECOVERY_G

        ### Bu döngüde hedeflediğimiz G kuvvetine ulaşmamız için gereken dönüş hızını hesaplıyoruz
        ### Anderson Hocamın denklemi: q = g(n - cos(pitch)) / V
        q_safe_rad = (active_target_g - math.cos(pitch_rad)) * GRAVITY / true_speed
        pitch_up_rate_deg = math.degrees(q_safe_rad)

        ### Eğer uçak hedef G ye ulaşmış ise dönüşü kesmek isteyecektir (Daha fazla G üretmemek için)
        ### Ama bizim kaçış anında burnu sürekli yukarı kaldırmamız gerekiyor ki düşmeyelim
        ### Bu yüzden G kontrolü düşük bir dönüş hızı hesaplasa bile biz onu baskılayıp burnu döndürüyoruz
        pitch_up_rate_deg = max(
            self.config.MIN_SAFE_PITCH_RATE_DEG,
            pitch_up_rate_deg
        )

        ### PX4'e pitch rate setpoint verdiğimde uçak titriyordu.
        ### Servolar kırılmasın diye ve temiz dönelim diye pitch rate -> pitch dönüşümü yapıyoruz

        ### Hedeflediğimiz dönüş hızı ile zamanı çarpıp yer değiştirmeyi buluyoruz
        ### Yer değiştirme burada atradığımız açı yani pitch değişimi
        ### Bunu hedef pitch'in üzerine ekliyoruz
        ### Yol = Hız x Zaman
        self.target_recovery_pitch += pitch_up_rate_deg * dt

        ### Hedef pitch tırmanma açımızı geçtiyse
        ### Açıyı kitliyoruz ve dengeli tırmanma yapıyoruz
        if self.target_recovery_pitch > self.config.MAX_CLIMB_DEG:
            self.target_recovery_pitch = self.config.MAX_CLIMB_DEG

        ### Radyana çeviriyoruz
        target_pitch_rad = math.radians(self.target_recovery_pitch)

        current_timer = self.recovery_timer
        self.recovery_timer += dt

        ### Durum geçişi kontrolü
        ### Eğer hedef pitch 0 dan büyükse (burun ufuktan yukarı kalkmışsa)
        ### Ve araç yükselmeye başladıysa (z ekseninde yukarı hızlanıyorsa)
        ### Kaçış başarılıdır. Tırmanma aşamasına geçiyoruz
        is_recovered = self.target_recovery_pitch >= 0.0 and vehicle_state.vz < -2.0

        return RecoveryStepOutput(
            roll_rad=0.0,
            pitch_rad=target_pitch_rad,
            yaw_rad=self.recovery_yaw_rad,
            thrust=0.85,
            is_stall_warning=False,
            is_recovered=is_recovered,
            #logs -----------
            true_speed=true_speed,
            max_physical_g=max_physical_g,
            active_target_g=active_target_g,
            pitch_up_rate_deg=pitch_up_rate_deg,
            target_pitch_deg=self.target_recovery_pitch,
            recovery_timer=current_timer,
        )

    def compute_diving_pos(self,
                           home_position: HomePosition,
                           vehicle_state: VehicleState,
                           target_lat: float,
                           target_lon: float) -> DivingPosition:

        R = 6378137.0

        # 1) Dalış mesafesi
        gamma = math.radians(self.config.DIVING_DEG)  
        distance = self.config.DIVING_HIGHT / math.tan(gamma)  

        # 2) Mevcut konum ve QR konumunu radyana çevir
        lat1 = math.radians(vehicle_state.lat_deg)
        lon1 = math.radians(vehicle_state.lon_deg)

        lat2 = math.radians(target_lat)
        lon2 = math.radians(target_lon)

        # 3) Uçaktan QR'a heading (bearing) hesapla
        dlon = lon2 - lon1

        x = math.sin(dlon) * math.cos(lat2)
        y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)

        theta = math.atan2(x, y)   # QR'a doğru heading (radyan)

        # 4) Dalış başlangıcı QR'ın arkasında olacağı için 180 derece ekle
        theta_back = theta + math.pi

        # 5) QR'dan distance kadar geri git (forward geodesic)
        delta = distance / R

        diving_lat = math.asin(
            math.sin(lat2) * math.cos(delta) +
            math.cos(lat2) * math.sin(delta) * math.cos(theta_back)
        )

        diving_lon = lon2 + math.atan2(
            math.sin(theta_back) * math.sin(delta) * math.cos(lat2),
            math.cos(delta) - math.sin(lat2) * math.sin(diving_lat)
        )

        # 6) Sonucu dereceye çevir
        diving_lat_deg = math.degrees(diving_lat)
        diving_lon_deg = math.degrees(diving_lon)
        diving_alt_amsl = home_position.start_pos_alt_amsl + self.config.DIVING_HIGHT

        [n, e, d] = self.global_to_local(home_position, diving_lat_deg, diving_lon_deg, diving_alt_amsl)

        return DivingPosition(
            diving_pos_n=n,
            diving_pos_e=e,
            diving_pos_d=d,
        )

    def global_to_local(self,
                        home_position: Optional[HomePosition],
                        lat_deg: float,
                        lon_deg: float,
                        alt_amsl: float) -> Tuple[float, float, float]:


        if home_position is None:
            raise RuntimeError("Home position not available!")

        R = 6378137.0  # Earth radius (WGS84)

        # Home reference (AMSL)
        home_lat_deg = home_position.start_pos_lat_deg
        home_lon_deg = home_position.start_pos_lon_deg
        home_alt_amsl = home_position.start_pos_alt_amsl

        # Degrees → radians
        lat = math.radians(lat_deg)
        lon = math.radians(lon_deg)
        home_lat = math.radians(home_lat_deg)
        home_lon = math.radians(home_lon_deg)

        # Differences
        dlat = lat - home_lat
        dlon = lon - home_lon

        # Equirectangular approximation (küçük mesafeler için çok iyi)
        north = dlat * R
        east = dlon * R * math.cos(home_lat)

        # PX4 NED → Down pozitif
        down = home_alt_amsl - alt_amsl

        return float(north), float(east), float(down)

    def euler_to_quaternion(self, roll, pitch, yaw) -> Tuple[float, float, float, float]:
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)
        cp = math.cos(pitch * 0.5)
        sp = math.sin(pitch * 0.5)
        cr = math.cos(roll * 0.5)
        sr = math.sin(roll * 0.5)

        qw = cr * cp * cy + sr * sp * sy
        qx = sr * cp * cy - cr * sp * sy
        qy = cr * sp * cy + sr * cp * sy
        qz = cr * cp * sy - sr * sp * cy

        return (qw, qx, qy, qz)

    def quaternion_to_euler(self, q):
        qw, qx, qy, qz = q

        # Roll
        sinr_cosp = 2 * (qw * qx + qy * qz)
        cosr_cosp = 1 - 2 * (qx * qx + qy * qy)
        roll = math.atan2(sinr_cosp, cosr_cosp)

        # Pitch
        sinp = 2 * (qw * qy - qz * qx)
        pitch = math.asin(max(-1.0, min(1.0, sinp)))

        # Yaw
        siny_cosp = 2 * (qw * qz + qx * qy)
        cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        return roll, pitch, yaw

    def is_ready_to_dive(self,
                         home_position: HomePosition,
                         vehicle_state: VehicleState,
                         target_n: float,
                         target_e: float,
                         target_d: float,
                         horizontal_tol: float = 8.0,
                         vertical_tol: float = 5.0) -> bool:

        current_n, current_e, current_d = self.global_to_local(
            home_position,
            vehicle_state.lat_deg,
            vehicle_state.lon_deg,
            vehicle_state.alt_amsl
        )

        dn = target_n - current_n
        de = target_e - current_e
        dd = target_d - current_d

        horizontal_dist_sq = dn*dn + de*de
        vertical_error = abs(dd)

        agl = vehicle_state.alt_amsl - home_position.start_pos_alt_amsl

        return (
            horizontal_dist_sq < horizontal_tol**2 and
            vertical_error < vertical_tol and
            agl >= self.config.DIVING_START_ALT_AGL
        )

    def compute_heading_to_target(self,
                              home_position: HomePosition,
                              vehicle_state: VehicleState,
                              qr_lat: float,
                              qr_lon: float,
                              qr_alt: float) -> float:

        # Mevcut konumu NED'e çevir
        current_n, current_e, _ = self.global_to_local(
            home_position,
            vehicle_state.lat_deg,
            vehicle_state.lon_deg,
            vehicle_state.alt_amsl
        )

        # QR konumunu NED'e çevir
        target_n, target_e, _ = self.global_to_local(
            home_position,
            qr_lat,
            qr_lon,
            qr_alt
        )

        dn = target_n - current_n
        de = target_e - current_e

        # NED sisteminde yaw:
        # 0 rad = North
        # +pi/2 = East
        yaw = math.atan2(de, dn)

        return yaw