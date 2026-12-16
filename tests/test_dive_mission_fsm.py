import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

from px4_dive_recovery.dive_controller import (
    DiveRecoveryConfig,
    DiveRecoveryController,
)
from px4_dive_recovery.dive_mission_fsm import DiveMissionFSM
from px4_dive_recovery.schemas import (
    ControlMode,
    HomePosition,
    MissionPhase,
    VehicleState,
)


def _move_to_ned(
    home: HomePosition,
    state: VehicleState,
    n: float,
    e: float,
    d: float,
) -> None:
    earth_radius_m = 6378137.0
    state.lat_deg = home.lat_deg + math.degrees(n / earth_radius_m)
    state.lon_deg = home.lon_deg + math.degrees(
        e / (earth_radius_m * math.cos(math.radians(home.lat_deg)))
    )
    state.alt_amsl = home.alt_amsl - d


def test_pure_python_import_without_ros_or_px4() -> None:
    repo_root = str(Path(__file__).resolve().parents[1])
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}:{existing}" if existing else repo_root

    code = (
        "import sys; "
        "sys.modules['rclpy'] = None; "
        "sys.modules['px4_msgs'] = None; "
        "from px4_dive_recovery.dive_controller import DiveRecoveryConfig; "
        "from px4_dive_recovery.dive_mission_fsm import DiveMissionFSM; "
        "fsm = DiveMissionFSM(DiveRecoveryConfig()); "
        "assert fsm.phase.name == 'IDLE'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_idle_state_produces_no_control_command() -> None:
    fsm = DiveMissionFSM()
    assert fsm.phase == MissionPhase.IDLE
    assert not fsm.is_active
    assert not fsm.is_completed
    assert fsm.get_approach_setpoint() is None

    out = fsm.step(VehicleState(), dt=0.05)
    assert out.phase == MissionPhase.IDLE
    assert out.previous_phase == MissionPhase.IDLE
    assert not out.phase_changed
    assert out.control_mode == ControlMode.NONE
    assert out.position_setpoint is None
    assert out.attitude_setpoint is None


def test_full_mission_phase_transitions() -> None:
    cfg = DiveRecoveryConfig()
    fsm = DiveMissionFSM(cfg)
    home = HomePosition(lat_deg=41.0, lon_deg=29.0, alt_amsl=100.0)
    target_lat, target_lon = 41.003, 29.0
    state = VehicleState(lat_deg=41.0, lon_deg=29.0, alt_amsl=205.0, vx=30.0, yaw=0.0)

    diving_pos = fsm.start(home, state, target_lat, target_lon)
    assert fsm.phase == MissionPhase.FLYING_TO_DIVE_POSITION
    assert fsm.is_active

    # Far from dive entry point -> remains in approach
    out = fsm.step(state, dt=0.05)
    assert out.phase == MissionPhase.FLYING_TO_DIVE_POSITION
    assert not out.phase_changed
    assert out.control_mode == ControlMode.POSITION
    assert out.position_setpoint is not None
    assert out.position_setpoint.north == pytest.approx(diving_pos.north)
    assert out.position_setpoint.east == pytest.approx(diving_pos.east)
    assert out.position_setpoint.down == pytest.approx(diving_pos.down)

    # Reach dive entry point -> transitions to DIVING, emitting final approach setpoint on this tick
    _move_to_ned(home, state, diving_pos.north, diving_pos.east, diving_pos.down)
    out = fsm.step(state, dt=0.05)
    assert out.previous_phase == MissionPhase.FLYING_TO_DIVE_POSITION
    assert out.phase == MissionPhase.DIVING
    assert out.phase_changed
    assert out.control_mode == ControlMode.POSITION
    assert fsm.diving_yaw == pytest.approx(0.0, abs=1e-2)

    # Diving above minimum altitude -> holds dive pitch and zero thrust
    state.alt_amsl = home.alt_amsl + cfg.DIVING_MIN_ALT_AGL + 15.0
    state.pitch = -cfg.DIVING_DEG
    state.vx, state.vz = 30.0, 25.0
    out = fsm.step(state, dt=0.05)
    assert out.phase == MissionPhase.DIVING
    assert not out.phase_changed
    assert out.control_mode == ControlMode.ATTITUDE
    assert out.attitude_setpoint is not None
    assert out.attitude_setpoint.roll_rad == pytest.approx(0.0)
    assert out.attitude_setpoint.pitch_rad == pytest.approx(-math.radians(cfg.DIVING_DEG))
    assert out.attitude_setpoint.thrust == pytest.approx(0.0)

    # Reach minimum dive altitude -> transitions to RECOVERY and latches yaw
    state.alt_amsl = home.alt_amsl + cfg.DIVING_MIN_ALT_AGL
    state.yaw = 20.0
    out = fsm.step(state, dt=0.05)
    assert out.previous_phase == MissionPhase.DIVING
    assert out.phase == MissionPhase.RECOVERY
    assert out.phase_changed
    assert fsm.recovery_yaw_rad == pytest.approx(math.radians(20.0))

    # Recovery pull-up -> transitions to CLIMBING_TO_SAFE_ALT once nose up & climbing
    state.vx, state.vy, state.vz = 35.0, 0.0, 10.0
    state.pitch = -35.0
    out = fsm.step(state, dt=0.05)
    assert out.phase == MissionPhase.RECOVERY
    assert out.recovery_output is not None
    assert not out.recovery_output.is_stall_warning

    fsm.controller.target_recovery_pitch = 2.0
    state.pitch = 2.0
    state.vz = -3.0
    out = fsm.step(state, dt=0.05)
    assert out.previous_phase == MissionPhase.RECOVERY
    assert out.phase == MissionPhase.CLIMBING_TO_SAFE_ALT
    assert out.phase_changed

    # Climbing below safe altitude
    state.alt_amsl = home.alt_amsl + cfg.SAFE_FLY_ALT_AGL - 5.0
    out = fsm.step(state, dt=0.05)
    assert out.phase == MissionPhase.CLIMBING_TO_SAFE_ALT
    assert out.attitude_setpoint is not None
    assert out.attitude_setpoint.pitch_rad == pytest.approx(math.radians(cfg.MAX_CLIMB_DEG))
    assert out.attitude_setpoint.thrust == pytest.approx(DiveMissionFSM.CLIMB_THRUST)

    # Reach safe altitude -> transitions to LEVELING
    state.alt_amsl = home.alt_amsl + cfg.SAFE_FLY_ALT_AGL
    out = fsm.step(state, dt=0.05)
    assert out.previous_phase == MissionPhase.CLIMBING_TO_SAFE_ALT
    assert out.phase == MissionPhase.LEVELING
    assert out.phase_changed

    # Leveling holds level attitude for exactly DEFAULT_LEVELING_TICKS steps
    for _ in range(DiveMissionFSM.DEFAULT_LEVELING_TICKS - 1):
        out = fsm.step(state, dt=0.05)
        assert out.phase == MissionPhase.LEVELING
        assert out.attitude_setpoint is not None
        assert out.attitude_setpoint.pitch_rad == pytest.approx(0.0)
        assert out.attitude_setpoint.thrust == pytest.approx(DiveMissionFSM.LEVEL_THRUST)

    out = fsm.step(state, dt=0.05)
    assert out.previous_phase == MissionPhase.LEVELING
    assert out.phase == MissionPhase.COMPLETED
    assert out.phase_changed
    assert fsm.is_completed
    assert not fsm.is_active

    # Stepping after completion continues returning level-flight hold setpoint
    out = fsm.step(state, dt=0.05)
    assert out.phase == MissionPhase.COMPLETED
    assert out.control_mode == ControlMode.ATTITUDE
    assert out.attitude_setpoint is not None
    assert out.attitude_setpoint.pitch_rad == pytest.approx(0.0)
    assert out.attitude_setpoint.thrust == pytest.approx(DiveMissionFSM.LEVEL_THRUST)


def test_recovery_stall_prevents_transition() -> None:
    fsm = DiveMissionFSM()
    home = HomePosition(lat_deg=41.0, lon_deg=29.0, alt_amsl=100.0)
    state = VehicleState(
        lat_deg=41.0, lon_deg=29.0, alt_amsl=150.0, vx=10.0, vz=-5.0, pitch=5.0
    )
    fsm.start(home, state, 41.002, 29.0)
    fsm.phase = MissionPhase.RECOVERY
    fsm.controller.start_recovery(state)

    out = fsm.step(state, dt=0.05)
    assert out.recovery_output is not None
    assert out.recovery_output.is_stall_warning
    assert out.phase == MissionPhase.RECOVERY
    assert out.attitude_setpoint is not None
    assert out.attitude_setpoint.thrust == pytest.approx(1.0)


def test_reset_and_custom_controller_injection() -> None:
    cfg = DiveRecoveryConfig(DIVING_DEG=45.0)
    controller = DiveRecoveryController(cfg)
    fsm = DiveMissionFSM(controller=controller, leveling_ticks=5)

    assert fsm.controller is controller
    assert fsm.config is cfg

    home = HomePosition(lat_deg=41.0, lon_deg=29.0, alt_amsl=100.0)
    state = VehicleState(lat_deg=41.0, lon_deg=29.0, alt_amsl=205.0, vx=30.0)
    fsm.start(home, state, 41.002, 29.0)
    fsm.leveling_counter = 3
    controller.recovery_timer = 1.5
    controller.target_recovery_pitch = -10.0

    fsm.reset()
    assert fsm.phase == MissionPhase.IDLE
    assert fsm.diving_pos is None
    assert fsm.home_position is None
    assert fsm.leveling_counter == 0
    assert controller.recovery_timer == 0.0
    assert controller.target_recovery_pitch is None
    assert controller.smoothed_target_g == 1.0
