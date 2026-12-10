# Hugging Face SO-101 (SO-ARM101) Hardware & Simulation Reference

[← Back to Course Home](index.md) · [Next: Module 01 — Bandits & Regret →](modules/01-bandits-regret.md)

Every theoretical concept, equation, and algorithm in this course is grounded in **reinforcement learning tasks on the Hugging Face LeRobot SO-101 (SO-ARM101) robotic arm**. This reference defines the exact joint names, coordinate frames, hardware limits, LeRobot software interfaces, and a self-contained pure-NumPy simulator (`SO101SimEnv`) used consistently across all 17 modules.

---

## 1. Hardware Specifications

Developed by **The Robot Studio** in collaboration with **Hugging Face**, the SO-101 is an open-source, 3D-printable 6-DOF manipulator engineered natively for the **LeRobot** ecosystem (imitation learning, teleoperation, and Human-in-the-Loop RL).

| Specification | Value | RL Relevance |
| :--- | :--- | :--- |
| **Degrees of Freedom (DOF)** | 6 (5 arm joints + 1 jaw gripper) | Continuous 6-D action/state space $\mathcal{A} \subseteq \mathbb{R}^6$, $\mathcal{S} \subseteq \mathbb{R}^{12+}$ |
| **Max Reach** | $\approx 500\text{ mm}$ ($0.50\text{ m}$) | Defines workspace boundary $\mathcal{W} \subset \mathbb{R}^3$ |
| **Nominal Payload** | $\approx 500\text{ g}$ (pose-dependent) | Constrains graspable objects & torque rewards |
| **Arm Mass** | $\approx 800\text{ g}$ (PLA/PETG) | Low inertia; fast dynamics, sensitive to payload shifts |
| **Actuators** | Feetech STS3215 smart serial bus servos | 12-bit magnetic absolute encoders ($4096$ ticks / $2\pi\text{ rad}$) |
| **Follower Bus** | 12V DC ($\ge 3\text{ A}$), up to $30\text{ kg}\cdot\text{cm}$ stall torque | Executes learned RL policies physically |
| **Leader Bus** | 7.4V (low-resistance manual guidance) | Captures human teleoperation demos (`so101_leader`) |
| **PC Interface** | USB-to-Serial (CH340 / CP2102 BusLinker) | Real-time telemetry: position, velocity, load, voltage, temp |
| **Control Rate** | $10\text{–}30\text{ Hz}$ typical (`fps: 10` to `30`) | Discrete decision step $\Delta t \in [0.033\text{ s}, 0.10\text{ s}]$ |

---

## 2. Exact LeRobot Joint Convention (Motor IDs 1–6)

Across LeRobot configuration files (`so101_follower`, `so101_leader`), URDFs, and all code examples in this course, joints are indexed in exact base-to-tip order:

| Index | LeRobot Joint Name | Motor ID | Motion Axis | Typical Safe Operating Range (rad) | Physical Role |
| :---: | :--- | :---: | :--- | :---: | :--- |
| `0` | `shoulder_pan` | 1 | Base Yaw ($z$-axis) | $[-1.92, +1.92]$ ($\pm 110^\circ$) | Sweeps arm left/right across tabletop |
| `1` | `shoulder_lift` | 2 | Shoulder Pitch | $[-1.75, +1.75]$ ($\pm 100^\circ$) | Raises/lowers upper link |
| `2` | `elbow_flex` | 3 | Elbow Pitch | $[-1.69, +1.69]$ ($\pm 97^\circ$) | Folds/extends forearm link |
| `3` | `wrist_flex` | 4 | Wrist Pitch | $[-1.66, +1.66]$ ($\pm 95^\circ$) | Tilts end-effector relative to table |
| `4` | `wrist_roll` | 5 | Wrist Roll | $[-2.74, +2.74]$ ($\pm 157^\circ$) | Aligns gripper jaw orientation |
| `5` | `gripper` | 6 | Jaw Open/Close | $[0.00, +1.75]$ ($0^\circ\text{–}100^\circ$) | Grasps / releases objects |

```mermaid
flowchart LR
    Base["Base Mount"] --> J1["1: shoulder_pan (Yaw)"]
    J1 --> J2["2: shoulder_lift (Pitch)"]
    J2 --> J3["3: elbow_flex (Pitch)"]
    J3 --> J4["4: wrist_flex (Pitch)"]
    J4 --> J5["5: wrist_roll (Roll)"]
    J5 --> J6["6: gripper (Jaw)"]
```

### Standard State & Action Notation Used in All Modules

- **Joint positions**: $q_t = [q_0, q_1, q_2, q_3, q_4, q_5]^\top \in \mathbb{R}^6$ (`shoulder_pan` through `gripper`, in radians).
- **Joint velocities**: $\dot{q}_t \in \mathbb{R}^6$ (rad/s).
- **End-effector pose**: $p_{\text{ee}} = (x, y, z) \in \mathbb{R}^3$ (meters from base center, with $z = 0$ at tabletop height).
- **Action vector**: either joint-space position deltas $\Delta q_t \in [-0.08, 0.08]^6$ (common for RL safety) or target joint angles $q^{\text{cmd}}_t$, or Cartesian IK deltas $(\Delta x, \Delta y, \Delta z, g_{\text{cmd}})$.
- **Telemetry observations**: servo load $\tau_{\text{load}} \in [0, 1000]$ (normalized), bus voltage $V_{\text{bus}}$, and servo temperature $T_{\text{servo}}$ ($^\circ\text{C}$).

---

## 3. Software Stack: LeRobot, `gym_hil`, & HIL-SERL

Hugging Face's `lerobot` library unifies data collection, simulation, imitation learning (ACT, Diffusion Policy, SmolVLA), and sample-efficient real-world RL (**HIL-SERL**, built on distributed Soft Actor-Critic + human interventions).

```bash
# 1. Install LeRobot with HIL-SERL reinforcement learning extras
git clone https://github.com/huggingface/lerobot.git
cd lerobot
pip install -e ".[hilserl]"

# 2. Install Hugging Face MuJoCo Human-in-the-Loop simulation environments
git clone https://github.com/HuggingFace/gym-hil.git
cd gym-hil
pip install -e .
```

### Conceptual LeRobot Teleoperation & RL Flow

```mermaid
flowchart TD
    L["so101_leader (7.4V Human Arm)"] -->|"Demonstrations / Interventions"| D["Parquet + Video Dataset / Replay Buffer"]
    F["so101_follower (12V Robot Arm)"] -->|"Joints q, Load, Camera RGB"| D
    S["MuJoCo / gym_hil Sim"] -->|"Pre-training & Sim-to-Real"| P["RL Policy (PPO / SAC / HIL-SERL)"]
    D -->|"Offline Demos + Online Transitions"| P
    P -->|"Clamped Joint Deltas"| F
```

---

## 4. Self-Contained Course Simulator (`SO101SimEnv`)

To ensure you can run **every algorithm in Modules 01–17 on any laptop**—even before wiring physical Feetech servos or compiling MuJoCo—below is a lightweight, pure-NumPy 6-DOF SO-101 kinematic reach-and-grasp environment. Save it as `so101_sim.py` or paste it directly into a Python script/notebook.

```python
import numpy as np

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

# Approximate link lengths (meters) matching ~500 mm total reach
LINK_LENGTHS = {
    "base_height": 0.115,
    "upper_arm": 0.116,
    "forearm": 0.135,
    "wrist_to_tip": 0.134,
}

JOINT_LOW = np.array([-1.92, -1.75, -1.69, -1.66, -2.74, 0.00], dtype=np.float64)
JOINT_HIGH = np.array([1.92, 1.75, 1.69, 1.66, 2.74, 1.75], dtype=np.float64)


def so101_forward_kinematics(q: np.ndarray) -> np.ndarray:
    """Compute approximate 3D end-effector position (x, y, z) in meters from joint angles q (6,)."""
    pan, lift, elbow, wrist_f, _, _ = q
    l1 = LINK_LENGTHS["upper_arm"]
    l2 = LINK_LENGTHS["forearm"]
    l3 = LINK_LENGTHS["wrist_to_tip"]
    z0 = LINK_LENGTHS["base_height"]

    theta1 = lift
    theta2 = lift + elbow
    theta3 = lift + elbow + wrist_f

    r = l1 * np.sin(theta1) + l2 * np.sin(theta2) + l3 * np.sin(theta3)
    z = z0 + l1 * np.cos(theta1) + l2 * np.cos(theta2) + l3 * np.cos(theta3)

    x = r * np.cos(pan)
    y = r * np.sin(pan)
    return np.array([x, y, z], dtype=np.float64)


class SO101SimEnv:
    """Lightweight Gymnasium-style SO-101 Tabletop Reach & Grasp environment."""

    def __init__(self, max_steps: int = 80, step_scale: float = 0.06, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.step_scale = step_scale
        self.q = np.zeros(6, dtype=np.float64)
        self.q_dot = np.zeros(6, dtype=np.float64)
        self.target = np.array([0.24, 0.05, 0.04], dtype=np.float64)
        self.steps = 0

    def reset(self, target: np.ndarray | None = None):
        self.q = np.array([0.0, 0.35, 0.75, 0.45, 0.0, 1.20], dtype=np.float64)
        self.q_dot = np.zeros(6, dtype=np.float64)
        if target is None:
            r = self.rng.uniform(0.18, 0.34)
            ang = self.rng.uniform(-0.7, 0.7)
            self.target = np.array([r * np.cos(ang), r * np.sin(ang), 0.03], dtype=np.float64)
        else:
            self.target = np.array(target, dtype=np.float64)
        self.steps = 0
        return self._obs(), {"ee_pos": so101_forward_kinematics(self.q), "target": self.target.copy()}

    def _obs(self) -> np.ndarray:
        ee = so101_forward_kinematics(self.q)
        return np.concatenate([self.q, self.q_dot, ee, self.target - ee])  # 18-D state

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        prev_q = self.q.copy()
        next_q = np.clip(self.q + self.step_scale * action, JOINT_LOW, JOINT_HIGH)

        # Enforce tabletop safety floor (z >= 0.015 m)
        ee_try = so101_forward_kinematics(next_q)
        table_collision = ee_try[2] < 0.015
        if table_collision:
            next_q[1:4] = prev_q[1:4]  # block downward pitch joints

        self.q_dot = (next_q - prev_q) / 0.05  # assuming 20 Hz control loop
        self.q = next_q
        self.steps += 1

        ee = so101_forward_kinematics(self.q)
        dist = float(np.linalg.norm(ee - self.target))
        ctrl_cost = 0.02 * float(np.sum(action ** 2))
        collision_pen = 1.0 if table_collision else 0.0
        reward = -dist - ctrl_cost - collision_pen

        reached = dist < 0.025
        if reached:
            reward += 5.0

        terminated = reached
        truncated = self.steps >= self.max_steps
        info = {"ee_pos": ee, "dist": dist, "table_collision": table_collision}
        return self._obs(), reward, terminated, truncated, info
```

---

## 5. Hardware Safety Rules for Real SO-101 RL Training

When transferring any policy from `SO101SimEnv` or `gym_hil` onto a physical `so101_follower`:

1. **Always clamp action deltas**: Limit per-step joint increments to $|\Delta q_i| \le 0.05\text{ rad}$ ($\approx 2.9^\circ$) at $20\text{ Hz}$ so random exploration never slams links into the desk.
2. **Enforce workspace & table Z-floor**: Reject IK or joint targets where forward kinematics places the gripper tip below $z = 0.015\text{ m}$ or beyond $r = 0.46\text{ m}$.
3. **Monitor Feetech STS3215 thermal & load telemetry**: Pause episodes automatically if any servo reports temperature $> 60^\circ\text{C}$ or sustained load $> 80\%$ of stall torque.
4. **Keep a hardware E-stop / 12V kill switch within reach**: During early on-policy exploration or off-policy replay bootstrapping, keep a physical switch on the 12V follower power rail.

---

[← Back to Course Home](index.md) · [Next: Module 01 — Bandits & Regret →](modules/01-bandits-regret.md)
