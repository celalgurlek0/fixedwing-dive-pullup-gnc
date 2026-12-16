from dataclasses import dataclass
import math
from typing import Optional, Tuple

from px4_dive_recovery.g_load_estimator import GRAVITY, GLoadEstimator
from px4_dive_recovery.schemas import (
    DivingPosition,
    HomePosition,
    RecoveryStepOutput,
    VehicleState,
)


@dataclass
class DiveRecoveryConfig:
    DIVING_START_ALT_AGL: float = 100.0
    DIVING_DEG: float = 50.0
    DIVING_HEIGHT: float = 105.0
    DIVING_MIN_ALT_AGL: float = 50.0

    TARGET_RECOVERY_G: float = 3.2
    STALL_SPEED_MARGIN: float = 18.0
    MAX_SAFE_PITCH_RATE_DEG: float = 35.0
    MIN_SAFE_PITCH_RATE_DEG: float = 10.0
    MAX_G_RATE: float = 2.5

    MAX_CLIMB_DEG: float = 10.0
    SAFE_FLY_ALT_AGL: float = 60.0


class DiveRecoveryController:
    def __init__(self, config: Optional[DiveRecoveryConfig] = None):
        self.config = config if config is not None else DiveRecoveryConfig()

        self.recovery_yaw_rad = 0.0
        self.recovery_timer = 0.0
        self.target_recovery_pitch: Optional[float] = None
        self.smoothed_target_g = 1.0

        self.g_estimator = GLoadEstimator()

    def filter_g_load(self, ax: float, ay: float, az: float) -> Tuple[float, float]:
        g_raw = math.sqrt(ax**2 + ay**2 + az**2) / GRAVITY
        g_filtered = self.g_estimator.filter(ax, ay, az)
        return g_filtered, g_raw

    def start_recovery(self, vehicle_state: VehicleState) -> None:
        self.recovery_yaw_rad = math.radians(vehicle_state.yaw)
        self.recovery_timer = 0.0
        self.target_recovery_pitch = None
        self.smoothed_target_g = 1.0

    def is_dive_min_alt_reached(
        self,
        home_position: HomePosition,
        vehicle_state: VehicleState,
    ) -> bool:
        dive_min_alt_amsl = home_position.alt_amsl + self.config.DIVING_MIN_ALT_AGL
        return vehicle_state.alt_amsl <= dive_min_alt_amsl

    def is_safe_alt_reached(
        self,
        home_position: HomePosition,
        vehicle_state: VehicleState,
    ) -> bool:
        safe_fly_alt_amsl = home_position.alt_amsl + self.config.SAFE_FLY_ALT_AGL
        return vehicle_state.alt_amsl >= safe_fly_alt_amsl

    def compute_recovery_step(
        self,
        vehicle_state: VehicleState,
        dt: float,
    ) -> RecoveryStepOutput:
        true_speed = math.sqrt(
            vehicle_state.vx**2 + vehicle_state.vy**2 + vehicle_state.vz**2
        )
        # Guard against division by zero at low airspeed
        if true_speed < 10.0:
            true_speed = 10.0

        if self.target_recovery_pitch is None:
            self.target_recovery_pitch = vehicle_state.pitch

        if true_speed < self.config.STALL_SPEED_MARGIN:
            # Stall protection: hold pitch and apply full throttle
            target_pitch_rad = math.radians(self.target_recovery_pitch)
            return RecoveryStepOutput(
                roll_rad=0.0,
                pitch_rad=target_pitch_rad,
                yaw_rad=self.recovery_yaw_rad,
                thrust=1.0,
                is_stall_warning=True,
                is_recovered=False,
                true_speed=true_speed,
                pitch_up_rate_deg=0.0,
                target_pitch_deg=self.target_recovery_pitch,
                recovery_timer=self.recovery_timer,
            )

        max_safe_q_rad = math.radians(self.config.MAX_SAFE_PITCH_RATE_DEG)
        pitch_rad = math.radians(vehicle_state.pitch)

        # Speed-limited load factor: n_max = (q_max * V / g) + cos(pitch)
        max_physical_g = (max_safe_q_rad * true_speed / GRAVITY) + math.cos(pitch_rad)

        # Ramp target G gradually to protect airframe structure
        self.smoothed_target_g += self.config.MAX_G_RATE * dt
        active_target_g = min(
            self.smoothed_target_g,
            max_physical_g,
            self.config.TARGET_RECOVERY_G,
        )

        # Pull-up pitch rate for active target G: q = g * (n - cos(pitch)) / V
        q_safe_rad = (active_target_g - math.cos(pitch_rad)) * GRAVITY / true_speed
        pitch_up_rate_deg = max(
            self.config.MIN_SAFE_PITCH_RATE_DEG,
            math.degrees(q_safe_rad),
        )

        # Integrate pitch rate into attitude setpoint to avoid pitch-rate oscillation
        self.target_recovery_pitch += pitch_up_rate_deg * dt
        if self.target_recovery_pitch > self.config.MAX_CLIMB_DEG:
            self.target_recovery_pitch = self.config.MAX_CLIMB_DEG

        target_pitch_rad = math.radians(self.target_recovery_pitch)
        current_timer = self.recovery_timer
        self.recovery_timer += dt

        # Recovered once nose is above horizon and aircraft is climbing (NED vz < 0)
        is_recovered = self.target_recovery_pitch >= 0.0 and vehicle_state.vz < -2.0

        return RecoveryStepOutput(
            roll_rad=0.0,
            pitch_rad=target_pitch_rad,
            yaw_rad=self.recovery_yaw_rad,
            thrust=0.85,
            is_stall_warning=False,
            is_recovered=is_recovered,
            true_speed=true_speed,
            max_physical_g=max_physical_g,
            active_target_g=active_target_g,
            pitch_up_rate_deg=pitch_up_rate_deg,
            target_pitch_deg=self.target_recovery_pitch,
            recovery_timer=current_timer,
        )

    def compute_diving_pos(
        self,
        home_position: HomePosition,
        vehicle_state: VehicleState,
        target_lat: float,
        target_lon: float,
    ) -> DivingPosition:
        earth_radius_m = 6378137.0

        gamma = math.radians(self.config.DIVING_DEG)
        distance = self.config.DIVING_HEIGHT / math.tan(gamma)

        lat1 = math.radians(vehicle_state.lat_deg)
        lon1 = math.radians(vehicle_state.lon_deg)
        lat2 = math.radians(target_lat)
        lon2 = math.radians(target_lon)

        dlon = lon2 - lon1
        x = math.sin(dlon) * math.cos(lat2)
        y = (
            math.cos(lat1) * math.sin(lat2)
            - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
        )
        bearing = math.atan2(x, y)

        # Project dive entry point behind target along the incoming bearing
        theta_back = bearing + math.pi
        delta = distance / earth_radius_m

        diving_lat = math.asin(
            math.sin(lat2) * math.cos(delta)
            + math.cos(lat2) * math.sin(delta) * math.cos(theta_back)
        )
        diving_lon = lon2 + math.atan2(
            math.sin(theta_back) * math.sin(delta) * math.cos(lat2),
            math.cos(delta) - math.sin(lat2) * math.sin(diving_lat),
        )

        diving_lat_deg = math.degrees(diving_lat)
        diving_lon_deg = math.degrees(diving_lon)
        diving_alt_amsl = home_position.alt_amsl + self.config.DIVING_HEIGHT

        north, east, down = self.global_to_local(
            home_position,
            diving_lat_deg,
            diving_lon_deg,
            diving_alt_amsl,
        )

        return DivingPosition(north=north, east=east, down=down)

    def global_to_local(
        self,
        home_position: Optional[HomePosition],
        lat_deg: float,
        lon_deg: float,
        alt_amsl: float,
    ) -> Tuple[float, float, float]:
        if home_position is None:
            raise RuntimeError("Home position not available!")

        earth_radius_m = 6378137.0

        lat = math.radians(lat_deg)
        lon = math.radians(lon_deg)
        home_lat = math.radians(home_position.lat_deg)
        home_lon = math.radians(home_position.lon_deg)

        # Equirectangular projection to local NED (Down positive)
        north = (lat - home_lat) * earth_radius_m
        east = (lon - home_lon) * earth_radius_m * math.cos(home_lat)
        down = home_position.alt_amsl - alt_amsl

        return float(north), float(east), float(down)

    def euler_to_quaternion(
        self,
        roll: float,
        pitch: float,
        yaw: float,
    ) -> Tuple[float, float, float, float]:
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

    def quaternion_to_euler(self, q) -> Tuple[float, float, float]:
        qw, qx, qy, qz = q

        sinr_cosp = 2 * (qw * qx + qy * qz)
        cosr_cosp = 1 - 2 * (qx * qx + qy * qy)
        roll = math.atan2(sinr_cosp, cosr_cosp)

        sinp = 2 * (qw * qy - qz * qx)
        pitch = math.asin(max(-1.0, min(1.0, sinp)))

        siny_cosp = 2 * (qw * qz + qx * qy)
        cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
        yaw = math.atan2(siny_cosp, cosy_cosp)

        return roll, pitch, yaw

    def is_ready_to_dive(
        self,
        home_position: HomePosition,
        vehicle_state: VehicleState,
        target_n: float,
        target_e: float,
        target_d: float,
        horizontal_tol: float = 8.0,
        vertical_tol: float = 5.0,
    ) -> bool:
        current_n, current_e, current_d = self.global_to_local(
            home_position,
            vehicle_state.lat_deg,
            vehicle_state.lon_deg,
            vehicle_state.alt_amsl,
        )

        dn = target_n - current_n
        de = target_e - current_e
        dd = target_d - current_d

        horizontal_dist_sq = dn * dn + de * de
        vertical_error = abs(dd)
        agl = vehicle_state.alt_amsl - home_position.alt_amsl

        return (
            horizontal_dist_sq < horizontal_tol**2
            and vertical_error < vertical_tol
            and agl >= self.config.DIVING_START_ALT_AGL
        )

    def compute_heading_to_target(
        self,
        home_position: HomePosition,
        vehicle_state: VehicleState,
        target_lat: float,
        target_lon: float,
        target_alt: float,
    ) -> float:
        current_n, current_e, _ = self.global_to_local(
            home_position,
            vehicle_state.lat_deg,
            vehicle_state.lon_deg,
            vehicle_state.alt_amsl,
        )
        target_n, target_e, _ = self.global_to_local(
            home_position,
            target_lat,
            target_lon,
            target_alt,
        )

        # NED yaw: 0 = North, +pi/2 = East
        return math.atan2(target_e - current_e, target_n - current_n)
