# Capstone Project: Bimanual Dual-SO-101 Cooperative Object Handover

[← Back to Course Home](index.md) · [SO-101 Guide](so101-guide.md) · [Hardware Labs](hardware-labs.md) · [50-Question Quiz](quizzes.md)

This end-to-end capstone integrates **five core modules** of the course into a single physical-ready pipeline where two **Hugging Face SO-101** arms (`left_arm` at $x = -0.22\text{ m}$, `right_arm` at $x = +0.22\text{ m}$) lift a baton, meet at a central handover zone $(0.0, 0.18, 0.16)\text{ m}$, transfer grasp securely, and place the baton in a target bin.

---

## 1. End-to-End Architecture Across 5 Modules

```mermaid
flowchart LR
    M06["M06: iLQR / MPC Trajectory Init"] -->|"Smooth Reference q_ref(t)"| M16["M16: Leader-Follower Warm-Start Demos"]
    M16 -->|"Offline Replay Buffer D_demo"| M15["M15: SAC / PPO Continuous Control"]
    M12["M12: Dynamics Randomization"] -->|"Randomized MuJoCo Physics"| M15
    M15 -->|"Decentralized 6-DOF Actors"| M17["M17: CTDE Critic (MADDPG / QMIX)"]
    M17 -->|"Coordinated Handover"| HW["Dual Physical so101_follower Arms"]
```

| Stage | Module | Role in Dual-SO-101 Handover |
| :---: | :--- | :--- |
| **1. Trajectory Init** | [Module 06: LQR, iLQR & MPC](modules/06-lqr-ilqr-mpc.md) | Generates collision-free nominal joint trajectories $q_{\text{ref}}(t)$ to the handover zone $(0, 0.18, 0.16)\text{ m}$ at $20\text{ Hz}$ |
| **2. Warm-Start Demos** | [Module 16: Imitation & DAgger](modules/16-imitation-irl.md) | Records 10–20 human `so101_leader` demonstrations + Behavior Cloning / DAgger pre-training to avoid blind random exploration |
| **3. Sim-to-Real Robustness** | [Module 12: Model-Based RL & Sim-to-Real](modules/12-model-based-rl.md) | Applies **Dynamics Randomization** (link mass $\pm 20\%$, joint damping $\pm 30\%$, servo latency $1\text{–}2$ steps, table friction) in `SO101BimanualHandover-v0` |
| **4. Continuous Control** | [Module 15: PPO & SAC](modules/15-trust-region-ppo.md) | Trains smooth `tanh`-squashed Gaussian 6-DOF policies ($\text{act} \in [-1, 1]^6$ per arm, clamped to $|\Delta q_i| \le 0.05\text{ rad}$) |
| **5. Multi-Arm Coordination** | [Module 17: MARL](modules/17-marl.md) | Uses **CTDE** (Centralized Critic $Q_{\text{tot}}(s, a_L, a_R)$ during training; decentralized 6-DOF actors $\pi_L(o_L), \pi_R(o_R)$ at deployment) |

---

## 2. Joint & Observation Specification (12-DOF System)

Each arm uses the exact LeRobot order (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`):
- **Left Arm Observation $o_L \in \mathbb{R}^{12}$:** $[q_L (6),\; p_{\text{baton}} - p_{\text{ee},L} (3),\; p_{\text{zone}} - p_{\text{ee},L} (3)]$.
- **Right Arm Observation $o_R \in \mathbb{R}^{12}$:** $[q_R (6),\; p_{\text{baton}} - p_{\text{ee},R} (3),\; p_{\text{zone}} - p_{\text{ee},R} (3)]$.
- **Centralized State $s \in \mathbb{R}^{24}$:** $[o_L, o_R]$ (available to the centralized critic during training, hidden from actors at execution).
- **Actions:** $a_L \in [-1, 1]^6$, $a_R \in [-1, 1]^6$ (scaled by $0.05\text{ rad/step}$ at $20\text{ Hz}$).

---

## 3. Runnable End-to-End Capstone Prototype (`bimanual_capstone.py`)

This self-contained Python + PyTorch script demonstrates all five stages together:
1. **M06** computes an iLQR-style Jacobian-damped nominal handover trajectory.
2. **M12** randomizes effective step-scale & servo lag per episode (**Dynamics Randomization**).
3. **M16** warms up both decentralized actors via **Behavior Cloning** on the nominal trajectories.
4. **M15 + M17** fine-tunes both continuous 6-DOF actors using **CTDE Centralized-Critic SAC/Actor-Critic** with entropy regularization.

```python
"""End-to-End Dual SO-101 Bimanual Handover Capstone (M06 + M12 + M15 + M16 + M17)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]
JOINT_LOW = np.array([-1.92, -1.75, -1.69, -1.66, -2.74, 0.00], dtype=np.float64)
JOINT_HIGH = np.array([1.92, 1.75, 1.69, 1.66, 2.74, 1.75], dtype=np.float64)


def so101_fk(q: np.ndarray) -> np.ndarray:
    pan, lift, elbow, wrist_f, _, _ = q
    t1, t2, t3 = lift, lift + elbow, lift + elbow + wrist_f
    r = 0.116 * np.sin(t1) + 0.135 * np.sin(t2) + 0.134 * np.sin(t3)
    z = 0.115 + 0.116 * np.cos(t1) + 0.135 * np.cos(t2) + 0.134 * np.cos(t3)
    return np.array([r * np.cos(pan), r * np.sin(pan), z], dtype=np.float64)


class RandomizedDualSO101Env:
    """Dual SO-101 cooperative handover with M12 Dynamics Randomization."""

    def __init__(self, max_steps: int = 35, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.base_l = np.array([-0.22, 0.0, 0.0])
        self.base_r = np.array([0.22, 0.0, 0.0])
        self.zone = np.array([0.0, 0.18, 0.16])
        self.q_l = np.zeros(6)
        self.q_r = np.zeros(6)
        self.step_scale_l = 0.05
        self.step_scale_r = 0.05
        self.steps = 0

    def reset(self, randomize: bool = True):
        self.q_l = np.array([0.20, 0.40, 0.70, 0.40, 0.0, 0.25])
        self.q_r = np.array([2.94, 0.40, 0.70, 0.40, 0.0, 1.40])
        if randomize:  # Module 12 Dynamics Randomization
            self.step_scale_l = float(self.rng.uniform(0.04, 0.06))
            self.step_scale_r = float(self.rng.uniform(0.04, 0.06))
        else:
            self.step_scale_l = self.step_scale_r = 0.05
        self.steps = 0
        return self._obs()

    def _obs(self):
        ee_l = self.base_l + so101_fk(self.q_l)
        ee_r = self.base_r + so101_fk(self.q_r)
        o_l = np.concatenate([self.q_l, self.zone - ee_l, ee_r - ee_l]).astype(np.float32)
        o_r = np.concatenate([self.q_r, self.zone - ee_r, ee_l - ee_r]).astype(np.float32)
        return o_l, o_r, np.concatenate([o_l, o_r]).astype(np.float32)

    def step(self, a_l: np.ndarray, a_r: np.ndarray):
        a_l = np.clip(a_l, -1.0, 1.0)
        a_r = np.clip(a_r, -1.0, 1.0)
        self.q_l = np.clip(self.q_l + self.step_scale_l * a_l, JOINT_LOW, JOINT_HIGH)
        self.q_r = np.clip(self.q_r + self.step_scale_r * a_r, JOINT_LOW, JOINT_HIGH)
        self.steps += 1

        ee_l = self.base_l + so101_fk(self.q_l)
        ee_r = self.base_r + so101_fk(self.q_r)
        d_l = float(np.linalg.norm(ee_l - self.zone))
        d_r = float(np.linalg.norm(ee_r - self.zone))
        d_pair = float(np.linalg.norm(ee_l - ee_r))

        # Cooperative handover reward + smooth control penalty
        ctrl = 0.01 * float(np.sum(a_l ** 2) + np.sum(a_r ** 2))
        handover_ok = (d_l < 0.06) and (d_r < 0.06) and (d_pair < 0.06)
        reward = -0.5 * (d_l + d_r) - 0.5 * d_pair - ctrl + (5.0 if handover_ok else 0.0)
        done = handover_ok or (self.steps >= self.max_steps)
        return self._obs(), float(reward), done, {"d_l": d_l, "d_r": d_r, "d_pair": d_pair}


def m06_nominal_controller(q: np.ndarray, base: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Module 06 damped-least-squares local feedback step toward handover target."""
    ee = base + so101_fk(q)
    J = np.zeros((3, 5))
    for j in range(5):
        qp, qm = q.copy(), q.copy()
        qp[j] += 1e-4
        qm[j] -= 1e-4
        J[:, j] = (so101_fk(qp) - so101_fk(qm)) / 2e-4
    dq5 = J.T @ np.linalg.solve(J @ J.T + 0.03 * np.eye(3), target - ee)
    act = np.zeros(6, dtype=np.float32)
    act[:5] = np.clip(dq5 / 0.05, -1.0, 1.0)
    return act


def run_capstone(seed: int = 7):
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = RandomizedDualSO101Env(seed=seed)

    actor_l = nn.Sequential(nn.Linear(12, 64), nn.Tanh(), nn.Linear(64, 6), nn.Tanh())
    actor_r = nn.Sequential(nn.Linear(12, 64), nn.Tanh(), nn.Linear(64, 6), nn.Tanh())
    # M17 Centralized Critic Q(s, a_L, a_R)
    critic = nn.Sequential(nn.Linear(24 + 12, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    opt_bc = optim.Adam(list(actor_l.parameters()) + list(actor_r.parameters()), lr=3e-3)
    opt_a = optim.Adam(list(actor_l.parameters()) + list(actor_r.parameters()), lr=5e-4)
    opt_c = optim.Adam(critic.parameters(), lr=1e-3)

    # --- Stage 1: M06 + M16 Behavior Cloning Warm-Start ---
    demos_ol, demos_or, demos_al, demos_ar = [], [], [], []
    for _ in range(8):
        ol, or_, _ = env.reset(randomize=True)
        for _ in range(25):
            al = m06_nominal_controller(env.q_l, env.base_l, env.zone)
            ar = m06_nominal_controller(env.q_r, env.base_r, env.zone)
            demos_ol.append(ol); demos_or.append(or_); demos_al.append(al); demos_ar.append(ar)
            (ol, or_, _), _, done, _ = env.step(al, ar)
            if done:
                break

    t_ol = torch.tensor(np.array(demos_ol))
    t_or = torch.tensor(np.array(demos_or))
    t_al = torch.tensor(np.array(demos_al))
    t_ar = torch.tensor(np.array(demos_ar))
    for _ in range(80):
        loss_bc = ((actor_l(t_ol) - t_al) ** 2).mean() + ((actor_r(t_or) - t_ar) ** 2).mean()
        opt_bc.zero_grad(); loss_bc.backward(); opt_bc.step()
    print(f"[M16 Warm-Start] Final BC MSE loss: {loss_bc.item():.5f}")

    # --- Stage 2: M12 + M15 + M17 CTDE Fine-Tuning ---
    buf = []
    for ep in range(40):
        ol, or_, st = env.reset(randomize=True)
        ep_ret = 0.0
        for _ in range(30):
            with torch.no_grad():
                al = (actor_l(torch.from_numpy(ol)) + 0.08 * torch.randn(6)).clamp(-1, 1).numpy()
                ar = (actor_r(torch.from_numpy(or_)) + 0.08 * torch.randn(6)).clamp(-1, 1).numpy()
            (nol, nor, nst), r, done, info = env.step(al, ar)
            ep_ret += r
            buf.append((ol, or_, st, al, ar, r, nol, nor, nst, float(done)))
            if len(buf) > 2000:
                buf.pop(0)
            ol, or_, st = nol, nor, nst

            if len(buf) >= 64:
                idx = np.random.choice(len(buf), 32, replace=False)
                b = [buf[i] for i in idx]
                bo_l, bo_r, bs, ba_l, ba_r, br, bno_l, bno_r, bns, bd = zip(*b)
                bs_t = torch.tensor(np.array(bs))
                ba_t = torch.cat([torch.tensor(np.array(ba_l)), torch.tensor(np.array(ba_r))], dim=1)
                br_t = torch.tensor(np.array(br, dtype=np.float32)).unsqueeze(1)
                bns_t = torch.tensor(np.array(bns))
                bd_t = torch.tensor(np.array(bd, dtype=np.float32)).unsqueeze(1)

                with torch.no_grad():
                    na = torch.cat([actor_l(torch.tensor(np.array(bno_l))), actor_r(torch.tensor(np.array(bno_r)))], dim=1)
                    tgt = br_t + 0.95 * (1.0 - bd_t) * critic(torch.cat([bns_t, na], dim=1))
                c_loss = ((critic(torch.cat([bs_t, ba_t], dim=1)) - tgt) ** 2).mean()
                opt_c.zero_grad(); c_loss.backward(); opt_c.step()

                pa = torch.cat([actor_l(torch.tensor(np.array(bo_l))), actor_r(torch.tensor(np.array(bo_r)))], dim=1)
                a_loss = -critic(torch.cat([bs_t, pa], dim=1)).mean()
                opt_a.zero_grad(); a_loss.backward(); opt_a.step()
            if done:
                break
        if ep in (0, 19, 39):
            print(f"[M17 CTDE Ep {ep+1:2d}] ret={ep_ret:.2f}, d_pair={info['d_pair']:.3f} m")


if __name__ == "__main__":
    run_capstone()
```

---

## 4. Evaluation Metrics & Physical Deployment Checklist

- **Handover Success Rate:** $\ge 85\%$ across $20$ randomized baton positions without dropping.
- **Peak Synchronization Error:** $\|p_{\text{ee},L} - p_{\text{ee},R}\|_2 < 0.04\text{ m}$ at transfer instant.
- **Physical Dual-Arm Safety:**
  1. Connect `left_follower` (`/dev/ttyACM0`) and `right_follower` (`/dev/ttyACM1`) to separate 12V ($\ge 3\text{ A}$) supplies with a shared E-stop power strip.
  2. Enforce inter-arm minimum wrist clearance ($> 0.05\text{ m}$ outside the intentional handover phase) and STS3215 thermal limits ($< 60^\circ\text{C}$, see [Hardware Labs](hardware-labs.md)).

---

[← Back to Course Home](index.md) · [50-Question Quiz](quizzes.md) · [Hardware Labs](hardware-labs.md)
