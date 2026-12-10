# SO-101 Physical Hardware & LeRobot Lab Manual

[← Back to Course Home](index.md) · [SO-101 Guide](so101-guide.md) · [Module 15: PPO & SAC / HIL-SERL](modules/15-trust-region-ppo.md) · [Module 16: Imitation & DAgger](modules/16-imitation-irl.md)

This lab manual bridges our course theory and `SO101SimEnv` directly to **physical execution** on a real **Hugging Face LeRobot SO-101** (`so101_leader` + `so101_follower`) using Feetech STS3215 smart serial bus servos.

> **Voltage Safety Check Before Powering On:** Verify your power bricks before plugging in any barrel jack. The **`so101_follower`** arm uses **12V DC ($\ge 3\text{ A}$)** servos for manipulation torque, whereas **`so101_leader`** typically uses **7.4V** (or matched 5V/7.4V) low-resistance servos. Plugging 12V into a 7.4V leader bus will permanently damage the servos.

---

## Lab 1 — USB Serial Port Discovery & Calibration

### 1.1 Identify Serial Ports & Motor IDs (1–6)

Connect both USB-to-Serial BusLinker adapters (CH340 / CP2102) to your Linux/macOS/Windows machine and discover their ports:

```bash
# Unplug one USB cable at a time when prompted to map leader vs follower ports
lerobot-find-port
```

Typical device paths:
- Linux: `/dev/ttyACM0` (follower), `/dev/ttyACM1` (leader)
- macOS: `/dev/tty.usbmodem...`
- Windows: `COM3`, `COM4`

Verify that all 6 Feetech STS3215 servos are daisy-chained in exact LeRobot order:

| Motor ID | Joint Name | Role | Safe Operating Range (rad) |
| :---: | :--- | :--- | :---: |
| `1` | `shoulder_pan` | Base yaw | $[-1.92, +1.92]$ |
| `2` | `shoulder_lift` | Shoulder pitch | $[-1.75, +1.75]$ |
| `3` | `elbow_flex` | Elbow pitch | $[-1.69, +1.69]$ |
| `4` | `wrist_flex` | Wrist pitch | $[-1.66, +1.66]$ |
| `5` | `wrist_roll` | Wrist roll | $[-2.74, +2.74]$ |
| `6` | `gripper` | Moving jaw | $[0.00, +1.75]$ |

### 1.2 Calibrate `so101_follower` (12V) & `so101_leader` (7.4V)

Calibration records each 12-bit magnetic encoder's home center and full range of motion so leader joint angles map 1-to-1 onto follower joint angles:

```bash
# 1. Calibrate the 12V follower arm (move through full range when prompted)
lerobot-calibrate \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=my_so101_follower

# 2. Calibrate the 7.4V leader arm
lerobot-calibrate \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM1 \
  --teleop.id=my_so101_leader
```

Test live Leader-Follower teleoperation at $20\text{–}30\text{ Hz}$ before recording any dataset:

```bash
lerobot-teleoperate \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=my_so101_follower \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM1 \
  --teleop.id=my_so101_leader
```

---

## Lab 2 — Recording 20 Pick-and-Place Demos & Training ACT / BC (Module 16)

In [Module 16](modules/16-imitation-irl.md), we saw that Behavior Cloning (BC) suffers from $O(T^2\epsilon)$ distribution shift unless demonstrations cover slight recovery variations, and **ACT** (Action Chunking Transformer) mitigates compounding errors by predicting $k$-step action chunks.

```mermaid
flowchart LR
    L["so101_leader (7.4V)"] -->|"20 Hz Joint Targets"| F["so101_follower (12V)"]
    F -->|"q_t, Camera RGB"| REC["Parquet + MP4 Dataset (20 episodes)"]
    REC -->|"lerobot-train"| ACT["ACT / BC Policy Checkpoint"]
    ACT -->|"lerobot-record --policy.path"| F
```

### 2.1 Record 20 Tabletop Demonstrations

Attach a top-down or wrist USB camera (`index_or_path: 0`, `640x480` at `30 fps`) and record 20 clean pick-and-place episodes into Parquet + MP4 format:

```bash
lerobot-record \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=my_so101_follower \
  --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30} }" \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM1 \
  --teleop.id=my_so101_leader \
  --display_data=true \
  --dataset.repo_id=${HF_USER}/so101_pick_place_20 \
  --dataset.num_episodes=20 \
  --dataset.single_task="Pick up the cube and place it in the green bin"
```

> **Tip for Reducing Distribution Shift:** Vary the initial cube placement slightly across all 20 episodes and include 2–3 "recovery" demos where you intentionally approach slightly off-center and re-align before closing `gripper`.

### 2.2 Train an ACT (Action Chunking Transformer) Imitation Baseline

```bash
lerobot-train \
  --dataset.repo_id=${HF_USER}/so101_pick_place_20 \
  --policy.type=act \
  --output_dir=outputs/train/so101_act_pick \
  --job_name=so101_act_pick \
  --policy.device=cuda \
  --wandb.enable=true
```

---

## Lab 3 — `gym_hil` & Real-World HIL-SERL Configuration (Module 15)

In [Module 15](modules/15-trust-region-ppo.md), **Soft Actor-Critic (SAC)** powers Hugging Face's **HIL-SERL** (Human-in-the-Loop Sample-Efficient RL) stack:
- **Offline + Online Replay Buffers**: Warm-started with the 20 demonstrations from Lab 2.
- **Visual Reward Classifier**: Trained on success/failure frames to emit sparse $+1 / 0$ rewards without fragile hand-crafted heuristics.
- **Human Interventions**: Using a gamepad or `so101_leader` to override bad actions in real time, keeping the arm safe while feeding high-value corrective transitions into the SAC learner.

### 3.1 Simulation Dry-Run (`gym_hil` Config)

Always validate your config in MuJoCo (`gym_hil`) before enabling real 12V servo motion. Save as `configs/so101_hil_sim.json`:

```json
{
  "env": {
    "type": "gym_manipulator",
    "name": "gym_hil",
    "task": "PandaPickCubeGamepad-v0",
    "fps": 20,
    "processor": {
      "control_mode": "gamepad",
      "gripper": {
        "use_gripper": true,
        "gripper_penalty": -0.02
      },
      "reset": {
        "control_time_s": 15.0
      }
    }
  },
  "dataset": {
    "repo_id": "local/so101_sim_hil",
    "task": "pick_cube",
    "num_episodes_to_record": 10,
    "push_to_hub": false
  },
  "mode": "record"
}
```

### 3.2 Real-World SO-101 HIL-SERL Config (`configs/so101_hil_real.json`)

For physical execution on `so101_follower`, clamp per-step deltas, enforce joint bounds, and configure the distributed **Actor / Learner** SAC loop:

```json
{
  "env": {
    "type": "so101_follower",
    "port": "/dev/ttyACM0",
    "id": "my_so101_follower",
    "fps": 20,
    "safety": {
      "max_joint_delta_rad": 0.05,
      "min_ee_z_m": 0.015,
      "joint_limits_rad": {
        "shoulder_pan": [-1.92, 1.92],
        "shoulder_lift": [-1.75, 1.75],
        "elbow_flex": [-1.69, 1.69],
        "wrist_flex": [-1.66, 1.66],
        "wrist_roll": [-2.74, 2.74],
        "gripper": [0.00, 1.75]
      }
    },
    "reward_classifier": {
      "checkpoint": "outputs/train/so101_reward_cls",
      "success_threshold": 0.85
    },
    "intervention": {
      "device": "so101_leader",
      "port": "/dev/ttyACM1",
      "override_button": "space_or_trigger"
    }
  },
  "policy": {
    "type": "sac",
    "discount": 0.99,
    "actor_lr": 3e-4,
    "critic_lr": 3e-4,
    "temperature_init": 0.2,
    "target_entropy": -6.0,
    "utd_ratio": 4,
    "offline_online_mix": 0.5
  }
}
```

Launch the distributed HIL-SERL learner and actor processes in separate terminals:

```bash
# Terminal 1: Async SAC Learner (updates twin critics + actor from replay)
python -m lerobot.rl.learner --config_path configs/so101_hil_real.json

# Terminal 2: Real-time 20 Hz SO-101 Actor + Human Intervention listener
python -m lerobot.rl.actor --config_path configs/so101_hil_real.json
```

---

## Lab 4 — Feetech STS3215 Thermal/Load Monitor & Safe Recovery

During long off-policy RL runs (especially repetitive grasping), Feetech STS3215 servos can heat up or stall if `gripper` squeezes a rigid object continuously. Run this watchdog alongside your actor loop to enforce thermal ($< 60^\circ\text{C}$), load ($< 800 / 1000$), and voltage ($10.5\text{–}13.2\text{ V}$) safety limits.

```python
"""Feetech STS3215 Thermal, Load & Voltage Watchdog for SO-101 RL."""

from __future__ import annotations
import time

JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]

MAX_TEMP_C = 60.0       # Pause RL episodes above 60 C
MAX_LOAD_RAW = 800      # 80% of 1000 full-scale stall load
MIN_VOLT_V = 10.5       # Brownout warning threshold for 12V bus


def check_sts3215_telemetry(telemetry: dict[str, dict[str, float]]) -> tuple[bool, list[str]]:
    """Return (is_safe, alerts) from per-joint STS3215 register readings."""
    alerts: list[str] = []
    for joint in JOINT_NAMES:
        t = telemetry.get(joint, {})
        temp = t.get("temperature_c", 0.0)
        load = abs(t.get("present_load", 0.0))
        volt = t.get("present_voltage_v", 12.0)

        if temp >= MAX_TEMP_C:
            alerts.append(f"THERMAL_LIMIT: {joint} at {temp:.1f} C (>= {MAX_TEMP_C} C)")
        if load >= MAX_LOAD_RAW:
            alerts.append(f"OVERLOAD: {joint} load={load:.0f}/1000 (>= {MAX_LOAD_RAW})")
        if volt < MIN_VOLT_V:
            alerts.append(f"UNDERVOLTAGE: {joint} bus={volt:.2f} V (< {MIN_VOLT_V} V)")
    return (len(alerts) == 0), alerts


def emergency_disable_torque(bus) -> None:
    """Safely disable torque on all 6 SO-101 motors (Torque_Enable = 0)."""
    for joint in JOINT_NAMES:
        bus.write("Torque_Enable", 0, joint)
    print("[WATCHDOG] Torque disabled on all 6 STS3215 servos.")


if __name__ == "__main__":
    # Example offline telemetry check (replace with live lerobot FeetechMotorsBus polling)
    sample_telemetry = {
        "shoulder_pan": {"temperature_c": 38.0, "present_load": 140, "present_voltage_v": 12.1},
        "shoulder_lift": {"temperature_c": 44.0, "present_load": 320, "present_voltage_v": 12.0},
        "elbow_flex": {"temperature_c": 41.0, "present_load": 260, "present_voltage_v": 12.0},
        "wrist_flex": {"temperature_c": 36.0, "present_load": 110, "present_voltage_v": 12.1},
        "wrist_roll": {"temperature_c": 34.0, "present_load": 60, "present_voltage_v": 12.1},
        "gripper": {"temperature_c": 61.5, "present_load": 840, "present_voltage_v": 11.9},
    }
    safe, msgs = check_sts3215_telemetry(sample_telemetry)
    print("Safe:", safe)
    for m in msgs:
        print(" ->", m)
```

### Safe Recovery Checklist After a Fault or E-Stop

1. **Cut 12V follower power** (or trigger `Torque_Enable = 0`) and support the forearm with your hand before releasing brake friction so the gripper does not drop onto the table.
2. **Cool down**: If any STS3215 exceeds $60^\circ\text{C}$, leave torque off for 5–10 minutes until temperature drops below $45^\circ\text{C}$.
3. **Clear mechanical binds**: Re-seat the `gripper` jaw or check `shoulder_lift` / `elbow_flex` cable slack.
4. **Re-home slowly**: Move the arm manually to its neutral pose `[0.0, 0.35, 0.75, 0.45, 0.0, 1.20]` rad, re-enable torque, and run a 2-second `lerobot-teleoperate` sanity check before resuming SAC/HIL-SERL training.

---

[← Back to Course Home](index.md) · [SO-101 Guide](so101-guide.md) · [Module 15: PPO & SAC](modules/15-trust-region-ppo.md) · [Module 16: Imitation & DAgger](modules/16-imitation-irl.md)
