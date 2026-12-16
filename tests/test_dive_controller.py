import math

import pytest

from px4_dive_recovery.dive_controller import (
    DiveRecoveryConfig,
    DiveRecoveryController,
)
from px4_dive_recovery.g_load_estimator import GRAVITY
from px4_dive_recovery.schemas import HomePosition, VehicleState


@pytest.fixture
def home() -> HomePosition:
    return HomePosition(lat_deg=41.0, lon_deg=29.0, alt_amsl=100.0)


@pytest.fixture
def controller() -> DiveRecoveryController:
    return DiveRecoveryController(DiveRecoveryConfig())


def test_global_to_local_origin_and_signs(
    controller: DiveRecoveryController,
    home: HomePosition,
) -> None:
    n, e, d = controller.global_to_local(home, home.lat_deg, home.lon_deg, home.alt_amsl)
    assert (n, e, d) == (0.0, 0.0, 0.0)

    n, e, d = controller.global_to_local(
        home,
        home.lat_deg + 0.001,
        home.lon_deg + 0.001,
        home.alt_amsl + 50.0,
    )
    assert n > 0.0
    assert e > 0.0
    assert d == pytest.approx(-50.0)


def test_global_to_local_raises_without_home(
    controller: DiveRecoveryController,
) -> None:
    with pytest.raises(RuntimeError):
        controller.global_to_local(None, 41.0, 29.0, 100.0)


@pytest.mark.parametrize(
    ("roll", "pitch", "yaw"),
    [
        (0.0, 0.0, 0.0),
        (0.3, -0.5, 1.2),
        (-0.4, 0.8, -2.1),
    ],
)
def test_euler_quaternion_roundtrip(
    controller: DiveRecoveryController,
    roll: float,
    pitch: float,
    yaw: float,
) -> None:
    q = controller.euler_to_quaternion(roll, pitch, yaw)
    norm = math.sqrt(sum(c * c for c in q))
    assert norm == pytest.approx(1.0, abs=1e-9)

    r_out, p_out, y_out = controller.quaternion_to_euler(q)
    assert r_out == pytest.approx(roll, abs=1e-9)
    assert p_out == pytest.approx(pitch, abs=1e-9)
    assert y_out == pytest.approx(yaw, abs=1e-9)


def test_compute_diving_pos_geometry(
    controller: DiveRecoveryController,
    home: HomePosition,
) -> None:
    state = VehicleState(lat_deg=home.lat_deg, lon_deg=home.lon_deg, alt_amsl=205.0)
    target_lat = home.lat_deg + 0.003
    target_lon = home.lon_deg

    diving_pos = controller.compute_diving_pos(home, state, target_lat, target_lon)
    target_n, target_e, _ = controller.global_to_local(
        home, target_lat, target_lon, home.alt_amsl
    )

    expected_dist = controller.config.DIVING_HEIGHT / math.tan(
        math.radians(controller.config.DIVING_DEG)
    )
    horiz_dist = math.hypot(target_n - diving_pos.north, target_e - diving_pos.east)

    assert diving_pos.down == pytest.approx(-controller.config.DIVING_HEIGHT, abs=1e-6)
    assert diving_pos.north < target_n
    assert horiz_dist == pytest.approx(expected_dist, rel=1e-3)


def test_compute_heading_to_target_cardinal_directions(
    controller: DiveRecoveryController,
    home: HomePosition,
) -> None:
    state = VehicleState(lat_deg=home.lat_deg, lon_deg=home.lon_deg, alt_amsl=200.0)

    yaw_north = controller.compute_heading_to_target(
        home, state, home.lat_deg + 0.001, home.lon_deg, home.alt_amsl
    )
    yaw_east = controller.compute_heading_to_target(
        home, state, home.lat_deg, home.lon_deg + 0.001, home.alt_amsl
    )
    yaw_west = controller.compute_heading_to_target(
        home, state, home.lat_deg, home.lon_deg - 0.001, home.alt_amsl
    )

    assert yaw_north == pytest.approx(0.0, abs=1e-6)
    assert yaw_east == pytest.approx(math.pi / 2, abs=1e-6)
    assert yaw_west == pytest.approx(-math.pi / 2, abs=1e-6)


def test_is_ready_to_dive_tolerances(
    controller: DiveRecoveryController,
    home: HomePosition,
) -> None:
    state = VehicleState(lat_deg=home.lat_deg, lon_deg=home.lon_deg, alt_amsl=205.0)
    assert controller.is_ready_to_dive(
        home, state, target_n=0.0, target_e=0.0, target_d=-105.0
    )

    # Outside horizontal tolerance
    assert not controller.is_ready_to_dive(
        home, state, target_n=10.0, target_e=0.0, target_d=-105.0
    )

    # Outside vertical tolerance
    assert not controller.is_ready_to_dive(
        home, state, target_n=0.0, target_e=0.0, target_d=-115.0
    )

    # Below minimum dive start AGL
    low_state = VehicleState(lat_deg=home.lat_deg, lon_deg=home.lon_deg, alt_amsl=190.0)
    assert not controller.is_ready_to_dive(
        home, low_state, target_n=0.0, target_e=0.0, target_d=-90.0
    )


def test_altitude_thresholds(
    controller: DiveRecoveryController,
    home: HomePosition,
) -> None:
    min_alt = home.alt_amsl + controller.config.DIVING_MIN_ALT_AGL
    assert not controller.is_dive_min_alt_reached(home, VehicleState(alt_amsl=min_alt + 0.1))
    assert controller.is_dive_min_alt_reached(home, VehicleState(alt_amsl=min_alt))

    safe_alt = home.alt_amsl + controller.config.SAFE_FLY_ALT_AGL
    assert not controller.is_safe_alt_reached(home, VehicleState(alt_amsl=safe_alt - 0.1))
    assert controller.is_safe_alt_reached(home, VehicleState(alt_amsl=safe_alt))


def test_recovery_stall_protection_and_zero_speed_guard(
    controller: DiveRecoveryController,
) -> None:
    state = VehicleState(vx=0.0, vy=0.0, vz=0.0, pitch=-30.0, yaw=45.0)
    controller.start_recovery(state)

    out = controller.compute_recovery_step(state, dt=0.05)

    assert out.is_stall_warning
    assert not out.is_recovered
    assert out.true_speed == pytest.approx(10.0)
    assert out.thrust == pytest.approx(1.0)
    assert out.pitch_rad == pytest.approx(math.radians(-30.0))
    assert out.yaw_rad == pytest.approx(math.radians(45.0))
    assert controller.recovery_timer == pytest.approx(0.0)


def test_recovery_g_ramping_cap_and_min_pitch_rate(
    controller: DiveRecoveryController,
) -> None:
    state = VehicleState(vx=35.0, vy=0.0, vz=20.0, pitch=-45.0, yaw=10.0)
    controller.start_recovery(state)

    dt = 0.05
    out1 = controller.compute_recovery_step(state, dt=dt)

    assert not out1.is_stall_warning
    assert not out1.is_recovered
    assert out1.thrust == pytest.approx(0.85)
    assert out1.active_target_g == pytest.approx(1.0 + controller.config.MAX_G_RATE * dt)
    assert out1.pitch_up_rate_deg >= controller.config.MIN_SAFE_PITCH_RATE_DEG
    assert out1.target_pitch_deg > -45.0

    # After sufficient time, commanded G must not exceed TARGET_RECOVERY_G
    out = out1
    for _ in range(40):
        out = controller.compute_recovery_step(state, dt=dt)
    assert out.active_target_g <= controller.config.TARGET_RECOVERY_G
    assert out.target_pitch_deg <= controller.config.MAX_CLIMB_DEG


def test_recovery_completes_only_when_nose_up_and_climbing(
    controller: DiveRecoveryController,
) -> None:
    state = VehicleState(vx=30.0, vy=0.0, vz=-1.0, pitch=2.0, yaw=0.0)
    controller.start_recovery(state)

    # Nose up, but climb rate not yet exceeding -2.0 m/s (NED)
    out = controller.compute_recovery_step(state, dt=0.05)
    assert not out.is_recovered

    # Climbing faster than 2.0 m/s upward (vz < -2.0)
    state.vz = -2.5
    out = controller.compute_recovery_step(state, dt=0.05)
    assert out.is_recovered


def test_filter_g_load_returns_filtered_and_raw(
    controller: DiveRecoveryController,
) -> None:
    g_filtered, g_raw = controller.filter_g_load(0.0, 0.0, -2.0 * GRAVITY)
    assert g_raw == pytest.approx(2.0, abs=1e-9)
    assert 1.0 < g_filtered < 2.0
