# Fixed-Wing Dive & Pull-Up Recovery GNC

[![CI](https://github.com/celalgurlek0/fixedwing-dive-pullup-gnc/actions/workflows/ci.yml/badge.svg)](https://github.com/celalgurlek0/fixedwing-dive-pullup-gnc/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![ROS 2](https://img.shields.io/badge/ROS%202-Humble%20%7C%20Jazzy-22314E.svg)](https://docs.ros.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Autopilot-agnostic **Guidance, Navigation, and Control (GNC)** stack for fixed-wing UAV autonomous dive entry and G-limited pull-up recovery, paired with a thin ROS 2 / PX4 offboard adapter node.

The flight control algorithms and mission state machine live in a **pure Python core** with zero `rclpy` or `px4_msgs` dependencies, so the algorithm can be integrated directly into PX4, ArduPilot, custom flight stacks, or offline simulators.

---

## Architecture

```mermaid
flowchart LR
    subgraph PurePython["Pure Python GNC Core (No ROS 2 / PX4 Dependency)"]
        G[GLoadEstimator] --> C[DiveRecoveryController]
        S[schemas.py] --> C
        S --> F[DiveMissionFSM]
        C --> F
    end

    subgraph Adapter["ROS 2 / PX4 Adapter"]
        N[DiveRecoveryNode]
    end

    PX4[(PX4 FMU Topics)] -- Telemetry --> N
    N -- "VehicleState, dt" --> F
    F -- "MissionStepOutput (Position / Attitude)" --> N
    N -- "Offboard Setpoints & Mode Commands" --> PX4
```

### Mission State Machine

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> FLYING_TO_DIVE_POSITION : start()
    FLYING_TO_DIVE_POSITION --> DIVING : entry point & AGL reached
    DIVING --> RECOVERY : alt_amsl <= home + DIVING_MIN_ALT_AGL
    RECOVERY --> CLIMBING_TO_SAFE_ALT : pitch_cmd >= 0 and vz < -2.0 m/s
    CLIMBING_TO_SAFE_ALT --> LEVELING : alt_amsl >= home + SAFE_FLY_ALT_AGL
    LEVELING --> COMPLETED : 20 stabilization ticks (1.0 s @ 20 Hz)
    COMPLETED --> [*]
```

In the ROS 2 adapter (`DiveRecoveryNode`), PX4-specific lifecycle states (`CHECKING_GPS`, `TRANSITION_TO_OFFBOARD`, `AWAITING_TRANSITION_ACK`, `SENDING_LOITER_COMMAND`, `AWAITING_LOITER_ACK`) wrap `DiveMissionFSM` without leaking autopilot protocol details into the guidance logic.

---

## Pull-Up Control Law & Safety Guards

During `RECOVERY`, the pull-up maneuver enforces structural load-factor limits, stall protection, and smooth attitude transitions:

1. **Speed-Limited Load Factor** — caps achievable load factor from maximum safe pitch rate $q_{\max}$ at current airspeed $V$:
   $$n_{\max} = \frac{q_{\max}\, V}{g} + \cos\theta$$

2. **G-Rate Ramping** — ramps commanded load factor gradually at $\dot{n}_{\text{ramp}} = \text{MAX\_G\_RATE}$ to avoid abrupt wing loading:
   $$n_{\text{cmd}} = \min\!\big(n_{\text{ramp}}(t),\; n_{\max},\; n_{\text{target}}\big)$$

3. **Pitch-Rate Command & Floor** — converts target load factor to pull-up pitch rate while guaranteeing a minimum pull-up authority $q_{\min}$:
   $$q_{\text{cmd}} = \max\!\left(q_{\min},\; \frac{g\,(n_{\text{cmd}} - \cos\theta)}{V}\right)$$

4. **Attitude Setpoint Integration** — integrates $q_{\text{cmd}}$ into a pitch attitude command clamped at `MAX_CLIMB_DEG`, avoiding pitch-rate oscillation on fixed-wing servos:
   $$\theta_{\text{cmd}}(t + \Delta t) = \min\!\big(\theta_{\text{cmd}}(t) + q_{\text{cmd}}\,\Delta t,\; \theta_{\text{climb,max}}\big)$$

5. **Stall Protection** — if $V < \text{STALL\_SPEED\_MARGIN}$, pitch-up integration pauses and full throttle (`thrust = 1.0`) is commanded until airspeed recovers.

6. **G-Load Filtering** — `GLoadEstimator` applies a first-order low-pass filter ($\alpha = 0.15$) to 3-axis accelerometer magnitude for clean telemetry and diagnostics.

---

## Repository Structure

```text
.
├── .github/workflows/ci.yml
├── px4_dive_recovery/
│   ├── __init__.py               # Pure-Python public exports
│   ├── schemas.py                # State, phase, and setpoint dataclasses
│   ├── g_load_estimator.py       # First-order LPF load-factor estimator
│   ├── dive_controller.py        # Dive geometry, NED transforms, pull-up control law
│   ├── dive_mission_fsm.py       # Autopilot-agnostic mission state machine
│   └── dive_recovery_node.py     # ROS 2 / PX4 offboard wrapper node
├── tests/
│   ├── test_g_load_estimator.py
│   ├── test_dive_controller.py
│   └── test_dive_mission_fsm.py
├── package.xml
├── setup.py
└── LICENSE
```

---

## Usage

### 1. Standalone Pure Python (No ROS 2 / PX4 Required)

```python
from px4_dive_recovery.dive_controller import DiveRecoveryConfig
from px4_dive_recovery.dive_mission_fsm import DiveMissionFSM
from px4_dive_recovery.schemas import ControlMode, HomePosition, VehicleState

config = DiveRecoveryConfig()
fsm = DiveMissionFSM(config)

home = HomePosition(lat_deg=41.0000, lon_deg=29.0000, alt_amsl=100.0)
vehicle = VehicleState(lat_deg=41.0000, lon_deg=29.0000, alt_amsl=205.0, vx=25.0)

fsm.start(home, vehicle, target_lat=41.0025, target_lon=29.0000)

# Inside your flight control loop (e.g. 20 Hz, dt = 0.05 s):
output = fsm.step(vehicle, dt=0.05)

if output.control_mode == ControlMode.POSITION and output.position_setpoint is not None:
    sp = output.position_setpoint  # NED: sp.north, sp.east, sp.down, sp.yaw_rad
elif output.control_mode == ControlMode.ATTITUDE and output.attitude_setpoint is not None:
    sp = output.attitude_setpoint  # sp.roll_rad, sp.pitch_rad, sp.yaw_rad, sp.thrust

if fsm.is_completed:
    # Hand control back to autopilot Loiter / RTL / Cruise mode
    pass
```

### 2. ROS 2 + PX4

Build inside your ROS 2 workspace (requires `rclpy`, `px4_msgs`, `pandas`, `openpyxl`):

```bash
colcon build --packages-select px4_dive_recovery
source install/setup.bash

ros2 run px4_dive_recovery dive_recovery_node \
  --ros-args -p target_lat:=41.0025 -p target_lon:=29.0000
```

On shutdown (`Ctrl+C`), flight telemetry recorded during `DIVING`, `RECOVERY`, and `CLIMBING_TO_SAFE_ALT` is automatically exported to `dive_recovery_log_<YYYYMMDD_HHMMSS>.xlsx` with combined and per-phase sheets.

---

## PX4 Topic Interface

| Direction | Topic | Message Type |
| :--- | :--- | :--- |
| Subscribe | `/fmu/out/home_position` | `px4_msgs/msg/HomePosition` |
| Subscribe | `/fmu/out/vehicle_global_position` | `px4_msgs/msg/VehicleGlobalPosition` |
| Subscribe | `/fmu/out/vehicle_local_position` | `px4_msgs/msg/VehicleLocalPosition` |
| Subscribe | `/fmu/out/vehicle_attitude` | `px4_msgs/msg/VehicleAttitude` |
| Subscribe | `/fmu/out/vehicle_acceleration` | `px4_msgs/msg/VehicleAcceleration` |
| Subscribe | `/fmu/out/vehicle_command_ack` | `px4_msgs/msg/VehicleCommandAck` |
| Publish | `/fmu/in/offboard_control_mode` | `px4_msgs/msg/OffboardControlMode` |
| Publish | `/fmu/in/trajectory_setpoint` | `px4_msgs/msg/TrajectorySetpoint` |
| Publish | `/fmu/in/vehicle_attitude_setpoint` | `px4_msgs/msg/VehicleAttitudeSetpoint` |
| Publish | `/fmu/in/vehicle_command` | `px4_msgs/msg/VehicleCommand` |

---

## Configuration (`DiveRecoveryConfig`)

| Parameter | Default | Unit | Description |
| :--- | :---: | :---: | :--- |
| `DIVING_START_ALT_AGL` | `100.0` | m | Minimum AGL required before entering dive |
| `DIVING_DEG` | `50.0` | deg | Dive pitch angle magnitude (commanded negative) |
| `DIVING_HEIGHT` | `105.0` | m | Target entry height AGL used for dive-point geometry |
| `DIVING_MIN_ALT_AGL` | `50.0` | m | Minimum AGL threshold that triggers pull-up recovery |
| `TARGET_RECOVERY_G` | `3.2` | G | Maximum commanded recovery load factor |
| `STALL_SPEED_MARGIN` | `18.0` | m/s | Airspeed threshold below which stall protection engages |
| `MAX_SAFE_PITCH_RATE_DEG` | `35.0` | deg/s | Maximum pitch-up rate used for speed-limited G cap |
| `MIN_SAFE_PITCH_RATE_DEG` | `10.0` | deg/s | Minimum pitch-up rate floor during recovery |
| `MAX_G_RATE` | `2.5` | G/s | Maximum load-factor ramp rate |
| `MAX_CLIMB_DEG` | `10.0` | deg | Maximum climb pitch angle during pull-up & climb |
| `SAFE_FLY_ALT_AGL` | `60.0` | m | Safe AGL threshold to finish climb and level off |

---

## Running Tests

Unit tests cover the pure Python GNC core without requiring ROS 2 or PX4:

```bash
PYTHONPATH=. pytest -v tests/
```

---

## License

Released under the [MIT License](LICENSE).
