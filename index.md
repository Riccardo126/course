# Reinforcement Learning with the Hugging Face SO-101 Robotic Arm

> **A complete, 17-module interactive RL course** covering every mathematical concept, theorem, and algorithm from the **RL 2026–27** lecture series (`L01`–`L17`), reimagined around real-world manipulation tasks on the **Hugging Face LeRobot SO-101** 6-DOF robotic arm.

---

## Quick Navigation

| Resource | Purpose | Link |
| :--- | :--- | :--- |
| **Hardware & Sim Reference** | SO-101 6-DOF specs, joint names, LeRobot CLI, & runnable `SO101SimEnv` | [Open SO-101 Guide](so101-guide.md) |
| **Start Learning (Module 01)** | Begin with Multi-Armed Bandits, Hoeffding Bounds & UCB | [Module 01: Bandits & Regret](modules/01-bandits-regret.md) |
| **Interactive Widget (M01)** | UCB1 vs Thompson Sampling grasp-force explorer with an animated SO-101 arm | [Open Visualizer](visuals/m01-ucb-vs-thompson.html ':ignore') |
| **Interactive Widget (M01)** | UCB1 vs Thompson Sampling grasp-force explorer with an animated SO-101 arm | [Open Visualizer](visuals/m01-ucb-vs-thompson.html) |
| **Proofs & Derivations Companion** | Step-by-step proofs for the 8 core theorems across M01–M16 | [Open Proofs Companion](proofs-companion.md) |
| **Extra Numerical Problems** | 34 worked numerical problems (2 per module) with SO-101 units | [Open Workbook](extra-numerical-problems.md) |
| **Physical Hardware Labs** | Calibration, 20-demo ACT/BC, `gym_hil` / HIL-SERL & STS3215 watchdog | [Open Hardware Labs](hardware-labs.md) |
| **50-Question Self-Assessment** | Multiple-choice & calculation quiz spanning Modules 01–17 | [Open Quizzes](quizzes.md) |
| **Bimanual Handover Capstone** | End-to-end dual SO-101 project (M06 + M12 + M15 + M16 + M17) | [Open Capstone](capstone-bimanual.md) |
| **Offloading & Reset Prompts** | Copy-paste prompts for **Claude**, **GPT**, and **5-hour token limit resets** | [Open Prompt Pack](prompts-and-offloading.md) |
| **Website Hosting Guide** | Preview locally or host free on GitHub Pages / Netlify / Vercel / MkDocs | [Open Hosting README](README.md) |

---

## Course Architecture & Dependency Map

```mermaid
flowchart LR
    U1["Unit 1: Bandits & Exploration (M01-M02)"] --> U2["Unit 2: MDPs, DP & Optimal Control (M03-M06)"]
    U2 --> U3["Unit 3: Model-Free TD, Traces & Deep Q (M07-M11)"]
    U3 --> U4["Unit 4: World Models & Policy Gradients (M12-M15)"]
    U4 --> U5["Unit 5: Imitation, RLHF & Multi-Arm RL (M16-M17)"]
    HW["SO-101 Hardware & Sim Guide"] -.-> U1
    HW -.-> U2
    HW -.-> U3
    HW -.-> U4
    HW -.-> U5
```

---

## Full 17-Module Curriculum

### Unit 1 — Exploration & Bandits (`L01`–`L02`)

| Module | Source PDF | Core RL Topics Covered | Signature SO-101 Task |
| :--- | :--- | :--- | :--- |
| [01. Bandits & Regret](modules/01-bandits-regret.md) | `L01_bandits_regret.pdf` | Exploration vs Exploitation, Regret, Greedy, Explore-and-Commit, Hoeffding's Inequality, Optimism in the Face of Uncertainty (OFU), UCB1 | Choosing optimal `gripper` closing force & approach preset across $K$ discrete grasp primitives |
| [02. Contextual & Bayesian Bandits](modules/02-contextual-bayesian-bandits.md) | `L02_contextual_bayesian_bandits.pdf` | Contextual Bandits, Policy & Regret, Contextual ETC, $\epsilon$-Greedy, Bayes' Theorem, Gaussian Bayesian Bandits, Bayesian UCB, Thompson Sampling | Selecting grasp orientation (`wrist_roll`) & preset conditioned on camera object context (cube, cylinder, cable) |

### Unit 2 — Exact Planning & Continuous Control (`L03`–`L06`)

| Module | Source PDF | Core RL Topics Covered | Signature SO-101 Task |
| :--- | :--- | :--- | :--- |
| [03. Markov Decision Processes](modules/03-mdps.md) | `L03_mdps.pdf` | Markov Assumption, MDP Tuple, Trajectory & State Visitation Probabilities, Infinite-Horizon Discounted Returns, $V^\pi$, $Q^\pi$, Bellman Expectation & Optimality Theorems | Formalizing SO-101 tabletop reach-and-pick as a deterministic & stochastic MDP with joint safety penalties |
| [04. Value Iteration](modules/04-value-iteration.md) | `L04_value_iteration.pdf` | Exact Policy Evaluation, Fixed-Point Iteration, Contraction Operators, Iterative Policy Evaluation, Bellman Optimality Operator $\mathcal{B}$, Value Iteration & $\epsilon$-Optimality Bounds | Solving discretized `(shoulder_pan, shoulder_lift, elbow_flex)` obstacle-avoidance reaching |
| [05. Policy Iteration & Linear Programming](modules/05-policy-iteration.md) | `L05_policy_iteration.pdf` | Policy Iteration, Monotonic Improvement, Advantage Function, Performance Difference Lemma (PDL), Primal & Dual Linear Programming | Comparing Policy Iteration vs LP planning on a quantized SO-101 bin-sorting state graph |
| [06. LQR, iLQR & MPC](modules/06-lqr-ilqr-mpc.md) | `L06_lqr_ilqr_mpc.pdf` | Finite-Horizon MDPs, Curse of Dimensionality, Linear Systems & Quadratic Cost, Riccati Backup, LQR Extensions (LTV, Affine, Stochastic, Control-Rate Penalty), Iterative LQR (iLQR), Receding Horizon MPC | Smooth continuous-time trajectory tracking & non-linear torque/velocity control across all 5 arm joints |

### Unit 3 — Model-Free Value Learning & Deep RL (`L07`–`L11`)

| Module | Source PDF | Core RL Topics Covered | Signature SO-101 Task |
| :--- | :--- | :--- | :--- |
| [07. Approximate Policy Iteration](modules/07-approximate-policy-iteration.md) | `L07_approximate_policy_iteration.pdf` | State Visitation Distribution, Approximate Policy Iteration (API), Least-Squares Evaluation, Regression & Distribution Mismatch, Policy Oscillation, Mixture Data Generation | Fitting joint-space value predictors without blowing up under shifting SO-101 reach trajectories |
| [08. Q-Learning & SARSA](modules/08-q-learning-sarsa.md) | `L08_q-learning-sarsa.pdf` | Monte Carlo Updates, Temporal Difference TD(0), Bias-Variance Trade-off, $\epsilon$-Greedy Improvement, On-Policy SARSA vs Off-Policy Q-Learning, Convergence & Step-Size Effects | Safe vs risky tabletop pathing around a fragile coffee mug (cliff-walking on the SO-101 workspace) |
| [09. $n$-Step Bootstrapping & Traces](modules/09-n-step-bootstrapping.md) | `L09_n-step-bootstrapping.pdf` | $n$-Step Returns & $n$-Step SARSA, $\lambda$-Returns, Forward vs Backward View Equivalence, Eligibility Traces $\text{TD}(\lambda)$ & $\text{SARSA}(\lambda)$, Going Wide vs Deep, $n$-Step Expected SARSA, $Q(\sigma)$ | Rapid temporal credit assignment along multi-stage pick-lift-place sequences |
| [10. Linear Value Function Approximation](modules/10-linear-vfa.md) | `L10_linear_vfa.md` | Limits of Tabular RL, Feature Combinations, Tile Coding, Coarse Coding, Radial Basis Functions (RBFs), Gradient Descent VFA, Forward/Backward Linear Updates, LSTD / Batch Least Squares, Experience Replay | Approximating continuous $(q, \dot{q})$ value surfaces for smooth SO-101 target reaching |
| [11. Off-Policy Learning & Deep Q-Networks](modules/11-off-policy-dqn.md) | `L11_off-policy-dqn.pdf` | Importance Sampling (MC & TD), Replay Buffers & Decorrelation, CNNs on Pixels, DQN, Maximization Bias & Double DQN (DDQN), Prioritized Experience Replay (PER), Curiosity, Thompson / Bootstrapped DQN, RND, NGU | Learning discrete joint-delta control from wrist-camera pixels & exploring sparse-reward drawer opening |

### Unit 4 — Model-Based RL & Policy Gradients (`L12`–`L15`)

| Module | Source PDF | Core RL Topics Covered | Signature SO-101 Task |
| :--- | :--- | :--- | :--- |
| [12. Model-Based RL & Sim-to-Real](modules/12-model-based-rl.md) | `L12_model-based-rl.pdf` | World Models, Simulation Lemma, Model Fitting, Dyna-Q, Rollout Planning, MCTS, AlphaGo / AlphaGo Zero / MuZero, Pixel World Models (PlaNet, Dreamer), Sim-to-Real, Progressive Nets, Dynamics Randomization | Training an SO-101 dynamics world model in imagination & bridging MuJoCo-to-hardware via Dynamics Randomization |
| [13. Policy Search & Policy Gradient Theorem](modules/13-policy-search.md) | `L13_policy_search.pdf` | Pitfalls of Value-Derived Policies, Parameterized Policies, Finite Differences, Differentiable Policy Classes, Score Function / Likelihood Ratio Trick, Policy Gradient Theorem (Finite & Infinite Horizon) | Directly optimizing continuous Gaussian joint policies $\pi_\theta(a \mid q)$ without argmax over $\mathbb{R}^6$ |
| [14. REINFORCE & Actor-Critic](modules/14-reinforce-actor-critic.md) | `L14_reinforce-actor-critic.pdf` | REINFORCE (Monte Carlo PG), Baselines & Variance Reduction, Value Baseline, Advantage Function, MC vs TD Critic, Advantage Actor-Critic (A2C), Eligibility Traces in PG | Stabilizing 6-DOF SO-101 reaching gradients with learned state-value critics |
| [15. Trust Regions, PPO & Max-Entropy RL](modules/15-trust-region-ppo.md) | `L15_trust-region-ppo.md` | Conservative Policy Iteration (CPI), KL-Divergence, Trust-Region Formulation, Natural Policy Gradient, TRPO Line Search, PPO Clipped Surrogate, GAE, DDPG, TD3, Maximum-Entropy RL & Soft Actor-Critic (SAC) | Continuous 6-DOF manipulation with PPO & SAC (the exact backbone of Hugging Face **HIL-SERL** on SO-101) |

### Unit 5 — Imitation, Human Alignment & Multi-Arm RL (`L16`–`L17`)

| Module | Source PDF | Core RL Topics Covered | Signature SO-101 Task |
| :--- | :--- | :--- | :--- |
| [16. Imitation Learning, IRL & Human Alignment](modules/16-imitation-irl.md) | `L16_imitation_irl.pdf` | Behavior Cloning (BC) & Distribution Shift, DAgger, Offline RL, Inverse RL & MaxEnt IRL, Preference Learning, RLHF, DPO, RLVR & GRPO, Reward Hacking, TAMER & COACH | Leader-Follower teleoperation cloning (`so101_leader` → `so101_follower`), DAgger interventions & preference alignment |
| [17. Multi-Agent Reinforcement Learning](modules/17-marl.md) | `L17_marl.pdf` | MARL Non-Stationarity & Settings, Fingerprints, MADDPG, COMA, VDN, QMIX, LOLA, Evolutionary Population Curriculum (EPC), Malthusian RL, Emergent Skills & Hide-and-Seek | Bimanual dual-SO-101 cooperative handover & shared-workspace assembly |

---

## Personalized Study Tracks

Choose the track that matches your current goal and hardware setup:

- **Track A — Physical SO-101 Builder (Practical Fast-Track)**:
  `SO-101 Guide` → `M01–M02` (grasp tuning) → `M06` (MPC/IK smoothing) → `M12` (Sim-to-Real) → `M15` (SAC / HIL-SERL) → `M16` (Leader-Follower BC & DAgger) → `M17` (Bimanual dual-arm).
- **Track B — Complete Theory & Exam Mastery**:
  Go sequentially `M01` → `M17`, completing every derivation, numerical hand-walkthrough, and collapsible exercise before moving on.
- **Track C — Deep RL & Sim-to-Real Engineer**:
  `SO-101 Guide` → `M03–M05` → `M08–M11` (TD, traces, DQN/DDQN/PER/RND) → `M12` (Dreamer & Dynamics Randomization) → `M13–M15` (PG, Actor-Critic, PPO, TD3, SAC).

---

## Learning Progress Tracker

- [ ] Read [SO-101 Hardware & Sim Guide](so101-guide.md) and test `SO101SimEnv`
- [ ] Unit 1: [M01](modules/01-bandits-regret.md) · [M02](modules/02-contextual-bayesian-bandits.md)
- [ ] Unit 2: [M03](modules/03-mdps.md) · [M04](modules/04-value-iteration.md) · [M05](modules/05-policy-iteration.md) · [M06](modules/06-lqr-ilqr-mpc.md)
- [ ] Unit 3: [M07](modules/07-approximate-policy-iteration.md) · [M08](modules/08-q-learning-sarsa.md) · [M09](modules/09-n-step-bootstrapping.md) · [M10](modules/10-linear-vfa.md) · [M11](modules/11-off-policy-dqn.md)
- [ ] Unit 4: [M12](modules/12-model-based-rl.md) · [M13](modules/13-policy-search.md) · [M14](modules/14-reinforce-actor-critic.md) · [M15](modules/15-trust-region-ppo.md)
- [ ] Unit 5: [M16](modules/16-imitation-irl.md) · [M17](modules/17-marl.md)

---

[Start with the SO-101 Hardware & Sim Guide →](so101-guide.md)
