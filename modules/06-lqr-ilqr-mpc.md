[Course Home](../index.md) · [SO-101 Guide](../so101-guide.md) · [← Previous: Module 05](05-policy-iteration.md) · [Next: Module 07 →](07-approximate-policy-iteration.md)

# Module 06: LQR, iLQR & Model Predictive Control (MPC)

> **Source Lecture:** `L06_lqr_ilqr_mpc.pdf` · **Signature SO-101 Task:** Smooth continuous trajectory tracking & non-linear control across SO-101 joints

> **Interactive Lab:** [Launch Notebook (06_lqr_ilqr_mpc.ipynb)](../notebooks/06_lqr_ilqr_mpc.ipynb ':ignore')

---

## Learning Objectives

By the end of this module, you will be able to:
1. Contrast **finite-horizon MDPs** ($H < \infty$, time-indexed policies $\pi_h$) with infinite-horizon planning and explain why grid discretization fails on 6-DOF robots due to **Bellman's curse of dimensionality**.
2. Derive the **Linear Quadratic Regulator (LQR)** backward **Riccati recursion** ($K_h^*, P_h$) from a quadratic $Q$-function and extend it to **LTV**, **affine**, **stochastic**, and **control-rate ($\Delta u$) penalized** systems.
3. Linearize **non-linear robot kinematics and dynamics** around fixed points and nominal trajectories to formulate **Iterative LQR (iLQR)** with backtracking line search and PSD regularization.
4. Combine **iLQR** with **Receding Horizon Control (MPC)** to reject real-world disturbances, actuator mismatch, and payload shifts on the SO-101 arm.
5. Implement and test self-contained NumPy and **PyTorch autograd iLQR-MPC controllers** for smooth SO-101 tabletop reaching and trajectory tracking.

---

## 1. Why This Matters on the Hugging Face SO-101 Arm

In Modules 03–05, Value Iteration and Policy Iteration solved discrete MDPs by enumerating every state-action pair. On a real **Hugging Face LeRobot SO-101** manipulator (`so101_follower`), every control step commands six continuous joint angles:

$$q_t = [\text{shoulder\_pan}, \text{shoulder\_lift}, \text{elbow\_flex}, \text{wrist\_flex}, \text{wrist\_roll}, \text{gripper}]^\top \in \mathbb{R}^6$$

driven by **Feetech STS3215** smart serial servos at $10\text{–}30\text{ Hz}$ (`fps: 20`). Even if we ignore `gripper` and track only the 5 arm joints plus their velocities $(q, \dot{q}) \in \mathbb{R}^{10}$, discretizing each dimension into just $20$ bins produces $20^{10} \approx 1.02 \times 10^{13}$ states—utterly impossible to store or sweep.

At the same time, physical SO-101 hardware rewards **smooth, minimal-effort motion**:
- **Trajectory tracking after teleoperation (`so101_leader`):** Human demonstrations produce smooth paths, yet raw open-loop replay drifts under gravity droop or tabletop contact.
- **Action smoothing in `gym_hil` / HIL-SERL:** Learned RL policies often emit jittery joint deltas $\Delta q_t$; penalizing control magnitude and control-rate changes $\Delta u_t$ protects the PLA/PETG links and STS3215 gearboxes while keeping end-effector motion crisp.

**LQR, iLQR, and MPC** solve continuous optimal control directly in $\mathbb{R}^d \times \mathbb{R}^k$ without discretizing the workspace.

---

## 2. Core Theory & Mathematics

### 2.1 Finite-Horizon MDPs & Optimal Control

In Modules 04–05, Dynamic Programming (DP) solved discounted infinite-horizon MDPs because Bellman equations satisfy the two DP prerequisites (**optimal substructure** and **overlapping subproblems**), and Policy Iteration terminates in at most $|\mathcal{A}|^{|\mathcal{S}|}$ monotonic improvement steps. Unlike infinite-horizon planning, physical robot tasks naturally terminate after a fixed horizon $H \ge 0$ (e.g., $H = 40$ steps $= 2.0\text{ s}$ at $20\text{ Hz}$). A **finite-horizon MDP** is the tuple $(\mathcal{S}, \mathcal{A}, R, T, H, \mu_0)$ with initial state $s_0 \sim \mu_0$, trajectory $(s_0, a_0, s_1, a_1, \dots, s_{H-1}, a_{H-1}, s_H)$, **no discount factor** ($\gamma = 1$, since finite sums remain bounded), and **time-indexed policies** $\pi = (\pi_0, \pi_1, \dots, \pi_{H-1})$. Crucially, the optimal action at state $s$ depends on how many steps $H - h$ remain—for instance, taking larger motions or exploratory steps early when $h \approx 0$ and stabilizing tightly near $h \approx H - 1$.

The time-indexed value and action-value functions satisfy the **finite-horizon Bellman recursion** backward from $h = H-1$ down to $0$:

$$V_h^\pi(s) = \mathbb{E}_\pi\!\left[\sum_{\tau=h}^{H-1} R(s_\tau, a_\tau) + R_H(s_H) \;\middle|\; s_h = s\right], \qquad Q_h^\pi(s, a) = R(s, a) + \mathbb{E}_{s' \sim P(\cdot \mid s, a)}\!\left[V_{h+1}^\pi(s')\right]$$

**Why Finite-Horizon DP Is Easier Than Infinite-Horizon DP:** No fixed-point contraction or iterative convergence loop is needed. Starting from the terminal base case $V_H^*(s) = R_H(s)$, one exact backward sweep solves the problem:
1. At $h = H - 1$: $Q_{H-1}^*(s, a) = R(s, a) + \mathbb{E}_{s' \sim P(\cdot \mid s, a)}[V_H^*(s')]$, giving $\pi_{H-1}^*(s) = \arg\max_a Q_{H-1}^*(s, a)$ and $V_{H-1}^*(s) = \max_a Q_{H-1}^*(s, a)$.
2. By backward induction for $h = H - 2, \dots, 0$: $Q_h^*(s, a) = R(s, a) + \mathbb{E}_{s' \sim P(\cdot \mid s, a)}[V_{h+1}^*(s')]$, yielding $\pi_h^*(s)$ and $V_h^*(s)$ in exactly $H$ steps.

In **continuous optimal control** (such as balancing a Cartpole with $x \in \mathbb{R}^4$—cart position/velocity and pole angle/angular velocity—under scalar force $u \in \mathbb{R}$, or controlling a 6-DOF SO-101 arm), we switch to control notation: state $x_t \in \mathbb{R}^d$, control $u_t \in \mathbb{R}^k$, non-linear dynamics $x_{t+1} = f(x_t, u_t)$, and **costs** $c_h(x_h, u_h)$ (which we *minimize* rather than maximize):

$$\min_{\pi_0, \dots, \pi_{H-1}} \; \mathbb{E}_\pi\!\left[c_H(x_H) + \sum_{h=0}^{H-1} c_h(x_h, u_h)\right], \quad u_h = \pi_h(x_h), \; x_0 \sim \mu_0$$

### 2.2 Discretization & Bellman's Curse of Dimensionality

Can we solve continuous optimal control as a finite-horizon discrete MDP? Approach 1 is **grid discretization**: placing a uniform grid of spacing $\epsilon$ over every state and control coordinate produces:

$$|\mathcal{S}_{\text{grid}}| \cdot |\mathcal{A}_{\text{grid}}| = \left(\frac{1}{\epsilon}\right)^d \cdot \left(\frac{1}{\epsilon}\right)^k = \left(\frac{1}{\epsilon}\right)^{d+k}$$

grid points—**Bellman's curse of dimensionality** (Bellman, 1957). In practice, discretization is computationally feasible only up to $5\text{–}6$ state dimensions. For a $12\text{-D}$ SO-101 state $(q, \dot{q})$ and $6\text{-D}$ action, discretization is intractable—motivating Approach 2: solving optimal control **directly in continuous space**, beginning with linear-quadratic systems.

### 2.3 Linear Systems, Quadratic Cost, and the Inductive Riccati Proof

Following Kalman (1960), assume **linear dynamics** ($F_x \in \mathbb{R}^{d \times d}, F_u \in \mathbb{R}^{d \times k}$, equivalently written $A x_t + B u_t$) and a **quadratic cost** (also denoted $g(x_t, u_t)$) with symmetric positive-definite matrices $C_x \succ 0$ ($Q$) and $C_u \succ 0$ ($R$) pulling the system toward the origin $(0, 0)$:

$$x_{t+1} = F_x x_t + F_u u_t, \qquad c(x_t, u_t) = x_t^\top C_x x_t + u_t^\top C_u u_t$$

Note that because $C_x \succ 0$ and $C_u \succ 0$, any non-zero state incurs strictly positive cost even under zero control. Renaming the optimal value function $V_h^*$ to the **cost-to-go** $J_h^*$, the terminal step $H$ has no control and gives the base case $J_H^*(x_H) = c_H(x_H) = x_H^\top P_H x_H$, where $P_H = C_{x,\text{final}} \succeq 0$ (typically $C_x$ or $0$).

**Theorem (Inductive Proof of the Discrete-Time Riccati Recursion).** *Suppose $C_x = C_x^\top \succeq 0$, $C_u = C_u^\top \succ 0$, and $P_H = P_H^\top \succeq 0$. Then for every $h \in \{0, \dots, H\}$, the optimal cost-to-go is purely quadratic $J_h^*(x) = x^\top P_h x$ with $P_h = P_h^\top \succeq 0$, and the optimal policy is linear state feedback $u_t^* = \pi_h^*(x_t) = K_h^* x_t$.*

*Proof (by backward induction on $h$):* The base case $h = H$ holds by definition of $P_H$. Assume at step $h+1$ that $J_{h+1}^*(x) = x^\top P_{h+1} x$ with $P_{h+1} = P_{h+1}^\top \succeq 0$. Substituting the deterministic transition into the Bellman optimality backup yields a quadratic $Q$-function:

$$Q_h^*(x_t, u_t) = x_t^\top C_x x_t + u_t^\top C_u u_t + (F_x x_t + F_u u_t)^\top P_{h+1} (F_x x_t + F_u u_t)$$

Checking the second derivative with respect to $u_t$:

$$\nabla_{u_t}^2 Q_h^*(x_t, u_t) = 2\left(C_u + F_u^\top P_{h+1} F_u\right) \succ 0$$

because $C_u \succ 0$ and $F_u^\top P_{h+1} F_u \succeq 0$. Hence $Q_h^*$ is strictly convex in $u_t$ and $(C_u + F_u^\top P_{h+1} F_u)$ is guaranteed to be invertible. Setting $\nabla_{u_t} Q_h^*(x_t, u_t) = 0$:

$$2 C_u u_t + 2 F_u^\top P_{h+1} (F_x x_t + F_u u_t) = 0 \implies u_t^* = \pi_h^*(x_t) = K_h^* x_t$$

where the **optimal linear feedback gain matrix** is:

$$K_h^* = -\left(C_u + F_u^\top P_{h+1} F_u\right)^{-1} F_u^\top P_{h+1} F_x$$

Substituting $u_t^* = K_h^* x_t$ back into $J_h^*(x_t) = \min_{u_t} Q_h^*(x_t, u_t) = Q_h^*(x_t, K_h^* x_t)$ and factoring out $x_t$ gives:

$$J_h^*(x_t) = x_t^\top \Big[\underbrace{C_x + (K_h^*)^\top C_u K_h^* + (F_x + F_u K_h^*)^\top P_{h+1} (F_x + F_u K_h^*)}_{P_h}\Big] x_t = x_t^\top P_h x_t$$

Since each term in $P_h$ is symmetric and positive semidefinite ($v^\top P_h v \ge 0$ for all $v \in \mathbb{R}^d$), $P_h = P_h^\top \succeq 0$ holds, closing the induction. Equivalently, expanding $(F_x + F_u K_h^*)$ recovers the classical algebraic **discrete-time Riccati equation**:

$$P_h = C_x + F_x^\top P_{h+1} F_x - F_x^\top P_{h+1} F_u \left(C_u + F_u^\top P_{h+1} F_u\right)^{-1} F_u^\top P_{h+1} F_x$$

In numerical code, the closed-loop ("Joseph") form above is preferred because it preserves symmetry and positive semidefiniteness against floating-point roundoff. $\square$

### 2.4 The LQR Algorithm & Its Four Key Extensions

The **LQR algorithm** executes closed-form Value Iteration in continuous space:
1. Initialize $P_H = C_{x,\text{final}}$ (or $0$).
2. **Backward pass** for $h = H-1, H-2, \dots, 0$: compute $K_h^*$ and $P_h$ via the Riccati equations above.
3. **Forward rollout** from $x_0$: apply $u_t = K_t^* x_t$ and $x_{t+1} = F_x x_t + F_u u_t$.

Four extensions turn LQR into a general robotics workhorse:

| Extension | Model / Cost Change | How LQR Adapts |
| :--- | :--- | :--- |
| **Linear Time-Varying (LTV)** | $x_{t+1} = F_{x,t} x_t + F_{u,t} u_t$, costs $C_{x,t}, C_{u,t}$ (or $Q_t, R_t$) | Run the backward Riccati loop for $h = H - i$ ($i = 1, \dots, H$) with time-indexed $(F_{x,h}, F_{u,h}, C_{x,h}, C_{u,h})$ |
| **Affine Systems** | $x_{t+1} = F_x x_t + F_u u_t + c$ (e.g., gravity offset) | Augment state $\tilde{x}_t = \begin{bmatrix} x_t \\ 1 \end{bmatrix}$, $\tilde{F}_x = \begin{bmatrix} F_x & c \\ 0 & 1 \end{bmatrix}$, $\tilde{F}_u = \begin{bmatrix} F_u \\ 0 \end{bmatrix}$, $\tilde{C}_x = \begin{bmatrix} C_x & 0 \\ 0 & 0 \end{bmatrix}$ |
| **Stochastic LQR** | $x_{t+1} = F_x x_t + F_u u_t + w_t$, $w_t \sim \mathcal{N}(0, \Sigma_w)$ | **Certainty equivalence:** $K_h^*$ is unchanged; cost-to-go gains a variance offset $J_h^*(x_t) = x_t^\top P_h x_t + p_h$ |
| **Penalizing $\Delta u_t$** | Add $(u_t - u_{t-1})^\top C_{\Delta u} (u_t - u_{t-1})$ | Augment state $\tilde{x}_t = \begin{bmatrix} x_t \\ u_{t-1} \end{bmatrix}$ so $\Delta u_t = u_t - u_{t-1}$ is linear in $(\tilde{x}_t, u_t)$, suppressing servo chatter |

**Key Mathematical Details & Edge Cases:**
- **Affine LQR Edge Case ($\tilde{C}_x \succeq 0$):** Although $\tilde{C}_x = \operatorname{diag}(C_x, 0)$ has a zero eigenvalue on the constant coordinate $1$, strict positive definiteness of $C_u \succ 0$ still guarantees $C_u + \tilde{F}_u^\top \tilde{P}_{h+1} \tilde{F}_u \succ 0$. Partitioning $\tilde{K}_h^* = [K_{x,h}^*,\; k_h^*]$ yields an **affine controller** $u_t^* = K_{x,t}^* x_t + k_t^*$.
- **Proof of Certainty Equivalence (Stochastic LQR):** Assuming $J_{h+1}^*(x') = (x')^\top P_{h+1} x' + p_{h+1}$ ($p_H = 0$) and additive zero-mean noise $\mathbb{E}[w_t] = 0$, $\mathbb{E}[w_t w_t^\top] = \Sigma_w$ (e.g., $\Sigma_w = \sigma^2 I$):
  $$\mathbb{E}_{w_t}\!\left[J_{h+1}^*(F_x x_t + F_u u_t + w_t)\right] = (F_x x_t + F_u u_t)^\top P_{h+1} (F_x x_t + F_u u_t) + \underbrace{\operatorname{tr}(P_{h+1}\Sigma_w) + p_{h+1}}_{p_h}$$
  because the cross-term $2(F_x x_t + F_u u_t)^\top P_{h+1}\mathbb{E}[w_t] = 0$. Since $p_h$ is independent of $u_t$, $\nabla_{u_t} Q_h^*(x_t, u_t)$ and $K_h^*$ are **identical** to the deterministic solution! (*Edge case:* Certainty equivalence fails if noise is **multiplicative**, i.e., $\Sigma_w$ depends on $x_t$ or $u_t$, because $\operatorname{tr}(P_{h+1} \Sigma_w(x_t, u_t))$ then enters $\nabla_{u_t} Q_h^*$.)
- **$\Delta u_t$ Augmentation & Cross-Terms:** With $\tilde{x}_t = [x_t^\top, u_{t-1}^\top]^\top$, $\tilde{F}_x = \begin{bmatrix} F_x & 0 \\ 0 & 0 \end{bmatrix}$, and $\tilde{F}_u = \begin{bmatrix} F_u \\ I_k \end{bmatrix}$, expanding $(u_t - u_{t-1})^\top C_{\Delta u} (u_t - u_{t-1})$ yields $\tilde{C}_x = \operatorname{diag}(C_x, C_{\Delta u})$, $\tilde{C}_u = C_u + C_{\Delta u}$, and a bilinear cross-term $u_t^\top M \tilde{x}_t$ where $M = [0,\; -2 C_{\Delta u}]$. Setting $\nabla_{u_t} Q_h^* = 0$ then gives:
  $$\tilde{K}_h^* = -\left(\tilde{C}_u + \tilde{F}_u^\top \tilde{P}_{h+1} \tilde{F}_u\right)^{-1} \left(\frac{1}{2} M + \tilde{F}_u^\top \tilde{P}_{h+1} \tilde{F}_x\right)$$

### 2.5 Non-Linear Systems, Trajectory Following, and iLQR

Real manipulators like the SO-101 have **non-linear** forward kinematics and dynamics $x_{t+1} = f(x_t, u_t)$ and non-quadratic costs $g(x_t, u_t)$.
- **Fixed-Point Stabilization:** Given an equilibrium $(x^*, u^*)$ satisfying $x^* = f(x^*, u^*)$, define deviations $z_t = x_t - x^*$ and $v_t = u_t - u^*$. First-order Taylor expansion gives $z_{t+1} \approx F_x z_t + F_u v_t$ with Jacobians $F_x = \nabla_x f(x^*, u^*)$, $F_u = \nabla_u f(x^*, u^*)$, yielding affine feedback $u_t = u^* + K_t^*(x_t - x^*)$.
- **Second-Order Cost Expansion:** Expanding a general smooth cost $g(x_t, u_t)$ to 2nd order around a nominal pair $(\bar{x}_t, \bar{u}_t)$ yields linear terms and a cross-coupling matrix $M$:
  $$g(x_t, u_t) \approx \delta x_t^\top C_x \delta x_t + \delta u_t^\top C_u \delta u_t + \delta u_t^\top M \delta x_t + \delta x_t^\top q + \delta u_t^\top r + c$$
  where $q = l_x = \nabla_x g$, $r = l_u = \nabla_u g$, $C_x = \frac{1}{2} l_{xx} = \frac{1}{2}\nabla_{xx}^2 g$, $C_u = \frac{1}{2} l_{uu} = \frac{1}{2}\nabla_{uu}^2 g$, and $M = l_{ux} = \nabla_{ux}^2 g$ (which can also be absorbed into standard homogeneous LQR via $\tilde{x}_t = [\delta x_t^\top, 1]^\top$).
- **Trajectory Following:** Given a dynamically feasible nominal trajectory $(x_0^*, \dots, x_H^*)$ with $x_{t+1}^* = f(x_t^*, u_t^*)$, linearizing around $(x_t^*, u_t^*)$ at each $t$ converts non-linear tracking directly into an **LTV-LQR** problem with time-varying Jacobians $(F_{x,t}, F_{u,t})$ and feedback $u_t = u_t^* + K_t^*(x_t - x_t^*)$.

**Iterative LQR (iLQR)** (Li & Todorov, 2004) solves the general non-linear optimal control problem when no feasible trajectory is known upfront (unlike full **Differential Dynamic Programming (DDP)** of Jacobson & Mayne, 1970, iLQR omits the 2nd-order dynamics tensors $f_{xx}, f_{xu}, f_{uu}$ for speed and stability):
1. **Initialize** a control sequence $\{u_t^{(0)}\}_{t=0}^{H-1}$ (or policy $\pi^{(0)}$) and roll out $\{x_t^{(0)}\}$ through the true non-linear $f$.
2. **LQ Approximation:** At iteration $i$, linearize $f$ to 1st order ($F_{x,t}, F_{u,t}$) and expand $g$ to 2nd order ($l_x, l_u, l_{xx}, l_{uu}, l_{ux}$) around $\{x_t^{(i)}, u_t^{(i)}\}$.
3. **Backward Pass:** Starting from $V_x = l_x(x_H^{(i)})$, $V_{xx} = l_{xx}(x_H^{(i)})$, propagate the generalized LTV-Riccati backup for $t = H - 1, \dots, 0$:
   $$Q_x = l_x + F_x^\top V_x, \quad Q_u = l_u + F_u^\top V_x, \quad Q_{xx} = l_{xx} + F_x^\top V_{xx} F_x, \quad Q_{uu} = l_{uu} + F_u^\top V_{xx} F_u, \quad Q_{ux} = l_{ux} + F_u^\top V_{xx} F_x$$
   yielding feedforward offsets $k_t = -Q_{uu}^{-1} Q_u$, feedback gains $K_t = -Q_{uu}^{-1} Q_{ux}$, and updated value derivatives $V_x = Q_x + K_t^\top Q_{uu} k_t + K_t^\top Q_u + Q_{ux}^\top k_t$, $V_{xx} = Q_{xx} + K_t^\top Q_{uu} K_t + K_t^\top Q_{ux} + Q_{ux}^\top K_t$.
4. **Forward Pass & Convergence:** Roll out $u_t = u_t^{(i)} + \alpha k_t + K_t (x_t - x_t^{(i)})$ through the true non-linear $f$ and iterate until the trajectory cost converges.

**Practical iLQR Tricks for Convergence:**
- **Trust-Region / Damped Cost:** Naive iLQR can fail to converge if the LQ-optimal update jumps far from the linearization trajectory where the 1st-order Taylor expansion breaks down. Optimizing $(1 - \beta)\, g(x_t, u_t) + \beta \|u_t - u_t^{(i)}\|^2$ (or adding Levenberg-Marquardt damping $\lambda I$ to $Q_{uu}$) guarantees convergence whenever $g$ is bounded and $\beta \to 1$, because the quadratic proximity penalty dominates and keeps trajectories inside the accurate linearization neighborhood.
- **Initialization, Line Search & Simulated Annealing:** Because iLQR is a local second-order method, good initialization (e.g., from a teleoperation demonstration) avoids poor local optima. Backtracking line search over $\alpha \in \{1.0, 0.5, 0.25, \dots\}$ ensures strict monotonic cost decrease; when compute budgets allow offline exploration across multimodal obstacles, **simulated annealing** can escape poor local minima.
- **Positive-Definite Regularization:** Non-convex stage costs can produce indefinite Hessians $l_{xx}, l_{uu}$ (causing $Q_{uu} \not\succ 0$ or a non-decreasing backward pass). Add proximity regularization $\mu I$ (until $C_x, C_u \succ 0$), clamp eigenvalues, or use **Gauss-Newton Hessians** $J^\top J \succeq 0$ for nonlinear least-squares residuals.

### 2.6 Receding Horizon Control: Model Predictive Control (MPC)

Even after iLQR converges, executing its plan **open-loop** fails on hardware when inaccurate dynamics, unmodeled friction, cable drag, or stochastic disturbances push $x_t$ off the planned path. Replanning over the full remaining horizon $t \to H$ at every timestep is ideal in principle but often too slow for a $20\text{–}30\text{ Hz}$ loop. **Receding-Horizon MPC** with an iLQR solver (Tassa, Erez & Todorov, 2012) solves this practically by:
1. Measuring the current state $x_t$ from the robot encoders.
2. Running iLQR over a **short receding horizon** $h_{\text{mpc}} \ll H$ paired with a **terminal cost-to-go approximation** $J(t + h_{\text{mpc}})$.
3. Executing **only the first control $u_t^*$**, then shifting the window and warm-starting from the previous plan at $t + 1$.

```mermaid
flowchart LR
    S["Measure SO-101 State x_t (q, q_dot)"] --> LIN["Linearize f & Expand g Around Nominal Path (1st/2nd Order)"]
    LIN --> BWD["Backward LTV-Riccati Pass (Compute k_t, K_t over h_mpc)"]
    BWD --> FWD["Forward Pass + Line Search (Update u_t..u_{t+h-1})"]
    FWD -->|"Warm-Start Next Iter / Apply u_t*"| ACT["Send Clamped Command u_t* to STS3215 Servos"]
    ACT -->|"Next 20 Hz Tick (Real Disturbance w_t)"| S
```

---

## 3. Worked SO-101 Examples

### Example 1 — SO-101 Problem Formulation

Consider smoothing a reach-to-grasp motion on `so101_follower` toward a tabletop object at $p_{\text{target}} = (0.24, 0.08, 0.04)\text{ m}$ over $H = 20$ steps at $\Delta t = 0.05\text{ s}$ ($20\text{ Hz}$):
- **State $x_t \in \mathbb{R}^{6}$ (or $\mathbb{R}^{12}$ with velocities):** Joint positions $q_t = [\text{shoulder\_pan}, \text{shoulder\_lift}, \text{elbow\_flex}, \text{wrist\_flex}, \text{wrist\_roll}, \text{gripper}]^\top$ in radians within `JOINT_LOW` / `JOINT_HIGH`.
- **Control $u_t \in [-1, 1]^6$:** Normalized joint-position increments producing $q_{t+1} = \operatorname{clip}(q_t + 0.06\, u_t, q_{\min}, q_{\max})$.
- **Non-linear Stage Cost $g(q_t, u_t)$:**
  $$g(q_t, u_t) = w_{\text{ee}} \|\operatorname{FK}(q_t) - p_{\text{target}}\|_2^2 + w_u \|u_t\|_2^2 + w_z \max\!\big(0,\, 0.02 - z_{\text{ee}}(q_t)\big)^2$$
  where $\operatorname{FK}(q_t)$ is the SO-101 forward kinematics map and the third term softly enforces the tabletop safety clearance ($z_{\text{ee}} \ge 0.02\text{ m}$).

---

### Example 2 — Step-by-Step Numerical Walkthrough

Suppose `shoulder_lift` ($q_1$) and `elbow_flex` ($q_2$) are already linearized around a target hover pose so the tracking error is $x_t = [\Delta q_1, \Delta q_2]^\top$ rad, with horizon $H = 2$, $F_x = I_2$, $F_u = 0.5 I_2$, and quadratic costs:

$$C_x = P_2 = \begin{bmatrix} 4 & 0 \\ 0 & 2 \end{bmatrix}, \qquad C_u = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$$

**Backward Riccati Pass:**
- **Step $h = 1$:** Compute $C_u + F_u^\top P_2 F_u = \operatorname{diag}(1 + 0.25(4),\, 1 + 0.25(2)) = \operatorname{diag}(2,\, 1.5)$. Then:
  $$K_1^* = -\operatorname{diag}(2,\, 1.5)^{-1} (0.5 I_2)\operatorname{diag}(4, 2) = \begin{bmatrix} -1.0000 & 0 \\ 0 & -0.6667 \end{bmatrix}$$
  $$P_1 = C_x + (K_1^*)^\top C_u K_1^* + (I + 0.5 K_1^*)^\top P_2 (I + 0.5 K_1^*) = \begin{bmatrix} 6.0000 & 0 \\ 0 & 3.3333 \end{bmatrix}$$
- **Step $h = 0$:** Now $C_u + F_u^\top P_1 F_u = \operatorname{diag}(1 + 0.25(6),\, 1 + 0.25(3.3333)) = \operatorname{diag}(2.5,\, 1.8333)$, giving:
  $$K_0^* = -\operatorname{diag}(2.5,\, 1.8333)^{-1} \operatorname{diag}(3.0,\, 1.6667) = \begin{bmatrix} -1.2000 & 0 \\ 0 & -0.9091 \end{bmatrix}, \qquad P_0 = \begin{bmatrix} 6.4000 & 0 \\ 0 & 3.8182 \end{bmatrix}$$

**Forward Rollout from $x_0 = [0.40,\; -0.30]^\top\text{ rad}$:**
1. $u_0 = K_0^* x_0 = [-0.4800,\; +0.2727]^\top \implies x_1 = x_0 + 0.5 u_0 = [0.1600,\; -0.1636]^\top\text{ rad}$.
2. $u_1 = K_1^* x_1 = [-0.1600,\; +0.1091]^\top \implies x_2 = x_1 + 0.5 u_1 = [0.0800,\; -0.1091]^\top\text{ rad}$.
3. **Exact Cost-to-Go Check:** $J_0^*(x_0) = x_0^\top P_0 x_0 = 6.4(0.16) + 3.8182(0.09) = 1.3676$, matching $c(x_0, u_0) + c(x_1, u_1) + x_2^\top P_2 x_2 = 1.3676$ to four decimals! Notice $|K_{0,ii}^*| > |K_{1,ii}^*|$: with 2 steps left, LQR acts more aggressively early to shrink future state cost.

---

### Example 3 — Runnable Python Implementation (iLQR vs. MPC on SO-101)

This self-contained NumPy script uses the exact `SO101SimEnv` joint names, limits, and forward kinematics from the [SO-101 Guide](../so101-guide.md) to compare **open-loop iLQR** against **receding-horizon MPC** under a $15\%$ actuator gain mismatch and stochastic joint noise.

```python
import numpy as np

JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]
LINK_LENGTHS = {
    "base_height": 0.115, "upper_arm": 0.116,
    "forearm": 0.135, "wrist_to_tip": 0.134,
}
JOINT_LOW = np.array([-1.92, -1.75, -1.69, -1.66, -2.74, 0.00])
JOINT_HIGH = np.array([1.92, 1.75, 1.69, 1.66, 2.74, 1.75])


def so101_fk(q: np.ndarray) -> np.ndarray:
    pan, lift, elbow, wrist_f, _, _ = q
    l1, l2, l3 = LINK_LENGTHS["upper_arm"], LINK_LENGTHS["forearm"], LINK_LENGTHS["wrist_to_tip"]
    t1, t2, t3 = lift, lift + elbow, lift + elbow + wrist_f
    r = l1 * np.sin(t1) + l2 * np.sin(t2) + l3 * np.sin(t3)
    z = LINK_LENGTHS["base_height"] + l1 * np.cos(t1) + l2 * np.cos(t2) + l3 * np.cos(t3)
    return np.array([r * np.cos(pan), r * np.sin(pan), z])


def ee_jacobian(q: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    J = np.zeros((3, 6))
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = eps
        J[:, i] = (so101_fk(q + dq) - so101_fk(q - dq)) / (2.0 * eps)
    return J


def stage_cost(q: np.ndarray, u: np.ndarray, target: np.ndarray,
               w_ee: float = 40.0, w_u: float = 0.05, w_z: float = 200.0) -> float:
    ee = so101_fk(q)
    err = ee - target
    z_pen = max(0.0, 0.02 - ee[2]) ** 2
    return w_ee * float(err @ err) + w_u * float(u @ u) + w_z * z_pen


def cost_derivatives(q: np.ndarray, u: np.ndarray, target: np.ndarray,
                     w_ee: float = 40.0, w_u: float = 0.05, w_z: float = 200.0):
    ee = so101_fk(q)
    err = ee - target
    J = ee_jacobian(q)
    l_x = 2.0 * w_ee * (J.T @ err)
    l_xx = 2.0 * w_ee * (J.T @ J) + 1e-4 * np.eye(6)  # Gauss-Newton PSD Hessian
    if ee[2] < 0.02:
        jz = J[2]
        l_x += -2.0 * w_z * (0.02 - ee[2]) * jz
        l_xx += 2.0 * w_z * np.outer(jz, jz)
    return l_x, l_xx, 2.0 * w_u * u, 2.0 * w_u * np.eye(6)


def rollout(q0: np.ndarray, u_seq: np.ndarray, step_scale: float = 0.06) -> np.ndarray:
    H = len(u_seq)
    q_seq = np.zeros((H + 1, 6))
    q_seq[0] = q0.copy()
    for t in range(H):
        u_clip = np.clip(u_seq[t], -1.0, 1.0)
        q_seq[t + 1] = np.clip(q_seq[t] + step_scale * u_clip, JOINT_LOW, JOINT_HIGH)
    return q_seq


def ilqr_solve(q0: np.ndarray, u_init: np.ndarray, target: np.ndarray,
               step_scale: float = 0.06, n_iters: int = 25):
    H = len(u_init)
    u_seq = u_init.copy()
    q_seq = rollout(q0, u_seq, step_scale)
    Fx, Fu, reg = np.eye(6), step_scale * np.eye(6), 1e-3

    for _ in range(n_iters):
        V_x, V_xx, _, _ = cost_derivatives(q_seq[-1], np.zeros(6), target, w_ee=120.0, w_u=0.0)
        k_seq, K_seq = np.zeros((H, 6)), np.zeros((H, 6, 6))

        for t in range(H - 1, -1, -1):
            l_x, l_xx, l_u, l_uu = cost_derivatives(q_seq[t], u_seq[t], target)
            Q_x = l_x + Fx.T @ V_x
            Q_u = l_u + Fu.T @ V_x
            Q_xx = l_xx + Fx.T @ V_xx @ Fx
            Q_uu = l_uu + Fu.T @ V_xx @ Fu + reg * np.eye(6)
            Q_ux = Fu.T @ V_xx @ Fx

            k_seq[t] = -np.linalg.solve(Q_uu, Q_u)
            K_seq[t] = -np.linalg.solve(Q_uu, Q_ux)
            V_x = Q_x + K_seq[t].T @ Q_uu @ k_seq[t] + K_seq[t].T @ Q_u + Q_ux.T @ k_seq[t]
            V_xx = Q_xx + K_seq[t].T @ Q_uu @ K_seq[t] + K_seq[t].T @ Q_ux + Q_ux.T @ K_seq[t]
            V_xx = 0.5 * (V_xx + V_xx.T)

        cur_cost = sum(stage_cost(q_seq[t], u_seq[t], target) for t in range(H)) + \
                   stage_cost(q_seq[-1], np.zeros(6), target, w_ee=120.0, w_u=0.0)
        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.1, 0.05):
            q_new, u_new = np.zeros((H + 1, 6)), np.zeros((H, 6))
            q_new[0] = q0.copy()
            for t in range(H):
                u_new[t] = np.clip(u_seq[t] + alpha * k_seq[t] + K_seq[t] @ (q_new[t] - q_seq[t]), -1.0, 1.0)
                q_new[t + 1] = np.clip(q_new[t] + step_scale * u_new[t], JOINT_LOW, JOINT_HIGH)
            new_cost = sum(stage_cost(q_new[t], u_new[t], target) for t in range(H)) + \
                       stage_cost(q_new[-1], np.zeros(6), target, w_ee=120.0, w_u=0.0)
            if new_cost < cur_cost:
                q_seq, u_seq, reg, accepted = q_new, u_new, max(1e-5, reg * 0.5), True
                break
        if not accepted:
            reg *= 5.0
            if reg > 1e3:
                break
    return q_seq, u_seq


if __name__ == "__main__":
    q_init = np.array([0.0, 0.35, 0.75, 0.45, 0.0, 1.20])
    target = np.array([0.24, 0.08, 0.04])

    # 1. Open-loop iLQR under 15% actuator under-actuation + sensor/process noise
    q_ol, (_, u_ol) = q_init.copy(), ilqr_solve(q_init, np.zeros((20, 6)), target)
    rng = np.random.default_rng(7)
    for t in range(20):
        q_ol = np.clip(q_ol + 0.06 * 0.85 * u_ol[t] + rng.normal(0, 0.004, 6), JOINT_LOW, JOINT_HIGH)

    # 2. Receding-horizon iLQR-MPC (h_mpc = 10) under the same mismatch
    q_mpc, u_warm = q_init.copy(), np.zeros((10, 6))
    rng = np.random.default_rng(7)
    for _ in range(20):
        _, u_plan = ilqr_solve(q_mpc, u_warm, target, n_iters=10)
        q_mpc = np.clip(q_mpc + 0.06 * 0.85 * u_plan[0] + rng.normal(0, 0.004, 6), JOINT_LOW, JOINT_HIGH)
        u_warm = np.vstack([u_plan[1:], np.zeros((1, 6))])

    print(f"Open-loop iLQR final EE error: {np.linalg.norm(so101_fk(q_ol) - target):.4f} m")
    print(f"Receding-horizon MPC EE error:  {np.linalg.norm(so101_fk(q_mpc) - target):.4f} m")
    for name, val in zip(JOINT_NAMES, q_mpc):
        print(f"  {name:14s}: {val:+.3f} rad")
```

Running this script produces:
```text
Open-loop iLQR final EE error: 0.0468 m
Receding-horizon MPC EE error:  0.0032 m
```
Open-loop iLQR misses the `SO101SimEnv` $0.025\text{ m}$ grasp zone ($4.68\text{ cm}$ off), whereas receding-horizon MPC closes the loop every $50\text{ ms}$ and converges to **$3.2\text{ mm}$** accuracy.

---

### Example 4 — Algorithm Comparison & Real-World LeRobot Case

How do **LQR**, **iLQR**, and **MPC** compare when bridging `gym_hil` / MuJoCo to a physical `so101_follower`?

| Criterion | Single-Shot LQR | Offline iLQR | Receding-Horizon iLQR-MPC |
| :--- | :--- | :--- | :--- |
| **Dynamics & Cost** | Linear + pure quadratic | Non-linear + smooth non-quadratic | Non-linear + online state feedback |
| **Multi-DOF Coupling** | Valid only near one pose $q^*$ | Accurate along full curved arc | Re-linearizes around actual $q_t$ |
| **Disturbance Rejection** | Local feedback $K_t^*$ only | Fails if drift leaves trust region | **High:** rejects gravity droop & slip |
| **Compute per $20\text{ Hz}$ Tick** | $< 0.05\text{ ms}$ (matrix multiply) | $0\text{ ms}$ online (precomputed) | $1\text{–}4\text{ ms}$ (warm-started) |

**LeRobot Bridge:** During **HIL-SERL** or **ACT/Diffusion Policy** deployment on `so101_follower`, a neural policy outputs raw target joint waypoints $q^{\text{policy}}_{t:t+h}$. Wrapping those waypoints in a short-horizon **$\Delta u$-penalized LTV-MPC** filter tracks the learned intent while guaranteeing smooth STS3215 velocity profiles and strict $z \ge 0.015\text{ m}$ table clearance.

---

### Example 5 — Affine & Stochastic LQR Under Gravity Droop (`shoulder_lift`, 20 Hz, 12V STS3215)

Suppose `shoulder_lift` ($q_1$) holds a $500\text{ g}$ payload at $q_1^* = 0.785\text{ rad}$ ($45^\circ$) at $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$) over $H = 2$ steps. Gravity induces a constant sag of $c = -0.02\text{ rad}$ per tick, and 12-bit STS3215 encoder/gear backlash adds zero-mean noise $w_t \sim \mathcal{N}(0, \sigma^2)$ with $\sigma = 0.005\text{ rad}$ ($\sigma^2 = 2.5 \times 10^{-5}\text{ rad}^2$):

$$x_{t+1} = x_t + 0.5\, u_t - 0.02 + w_t, \qquad c(x_t, u_t) = 4 x_t^2 + u_t^2, \qquad P_2 = 4$$

where $x_t = q_{1,t} - q_1^*$ (rad) and $u_t \in [-1, 1]$ maps linearly to 12V STS3215 motor effort ($1.0\text{ unit} \leftrightarrow 300/1000$ normalized servo load). Using state augmentation $\tilde{x}_t = [x_t,\; 1]^\top$:

$$\tilde{F}_x = \begin{bmatrix} 1 & -0.02 \\ 0 & 1 \end{bmatrix}, \quad \tilde{F}_u = \begin{bmatrix} 0.5 \\ 0 \end{bmatrix}, \quad \tilde{C}_x = \tilde{P}_2 = \begin{bmatrix} 4 & 0 \\ 0 & 0 \end{bmatrix}, \quad C_u = 1$$

**Backward Pass (Certainty-Equivalent Gains & Noise Variance Accumulator):**
- **Step $h = 1$:** $p_1 = p_2 + \operatorname{tr}(P_2 \sigma^2) = 0 + 4(2.5 \times 10^{-5}) = 0.0001$. Meanwhile:
  $$S_1 = C_u + \tilde{F}_u^\top \tilde{P}_2 \tilde{F}_u = 1 + 0.25(4) = 2.0, \qquad \tilde{F}_u^\top \tilde{P}_2 \tilde{F}_x = [2.0,\; -0.04]$$
  $$\tilde{K}_1^* = -2.0^{-1}[2.0,\; -0.04] = [-1.0,\; +0.02], \qquad \tilde{P}_1 = \begin{bmatrix} 6.0 & -0.04 \\ -0.04 & 0.0008 \end{bmatrix}$$
- **Step $h = 0$:** $p_0 = p_1 + P_{1,11}\sigma^2 = 0.0001 + 6.0(2.5 \times 10^{-5}) = 0.00025$. Then:
  $$S_0 = 1 + 0.25(6.0) = 2.5, \qquad \tilde{F}_u^\top \tilde{P}_1 \tilde{F}_x = [0.5,\; 0]\begin{bmatrix} 6.0 & -0.04 \\ -0.04 & 0.0008 \end{bmatrix}\begin{bmatrix} 1 & -0.02 \\ 0 & 1 \end{bmatrix} = [3.0,\; -0.08]$$
  $$\tilde{K}_0^* = -2.5^{-1}[3.0,\; -0.08] = [-1.2,\; +0.032], \qquad \tilde{P}_0 = \begin{bmatrix} 6.4 & -0.064 \\ -0.064 & 0.00224 \end{bmatrix}$$

**Mean Forward Rollout from $x_0 = +0.10\text{ rad}$ ($\tilde{x}_0 = [0.10,\; 1]^\top$):**
1. $u_0^* = -1.2(0.10) + 0.032 = -0.088$ ($26.4/1000$ STS3215 load delta), yielding $\mathbb{E}[x_1] = 0.10 + 0.5(-0.088) - 0.02 = +0.036\text{ rad}$.
2. $u_1^* = -1.0(0.036) + 0.02 = -0.016$ ($4.8/1000$ STS3215 load delta), yielding $\mathbb{E}[x_2] = 0.036 + 0.5(-0.016) - 0.02 = +0.008\text{ rad}$.
3. **Exact Cost-to-Go Verification:** The deterministic mean-trajectory cost is $4(0.10)^2 + (-0.088)^2 + 4(0.036)^2 + (-0.016)^2 + 4(0.008)^2 = 0.05344$, matching $\tilde{x}_0^\top \tilde{P}_0 \tilde{x}_0 = 6.4(0.01) - 2(0.064)(0.10) + 0.00224 = 0.05344$ exactly! Adding the uncontrollable noise term $p_0 = 0.00025$ gives the exact stochastic expected cost-to-go $J_0^*(x_0) = 0.05369$.

---

### Example 6 — $\Delta u$-Penalized Augmented LQR on `elbow_flex` (STS3215 Current-Spike Suppression)

Consider `elbow_flex` ($q_2$) starting from rest ($u_{-1} = 0$) at error $x_0 = 0.40\text{ rad}$ over $H = 2$ steps at $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$) with $x_{t+1} = x_t + 0.5\, u_t$. To prevent audible 12V STS3215 buzzing and gear-tooth current spikes, we add a control-rate penalty $c_{\Delta u} = 1$ to the Example 2 weights ($c_x = 4$, $c_u = 1$):

$$c(x_t, u_t, u_{t-1}) = 4 x_t^2 + u_t^2 + (u_t - u_{t-1})^2, \qquad c_2(x_2) = 4 x_2^2$$

Augmenting the state to $z_t = [x_t,\; u_{t-1}]^\top \in \mathbb{R}^2$ gives:

$$F_z = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}, \quad F_u = \begin{bmatrix} 0.5 \\ 1 \end{bmatrix}, \quad C_z = \begin{bmatrix} 4 & 0 \\ 0 & 1 \end{bmatrix}, \quad C_{u,\text{aug}} = [2], \quad M = [0,\; -2], \quad P_2 = \begin{bmatrix} 4 & 0 \\ 0 & 0 \end{bmatrix}$$

where $u_t^\top M z_t = -2 u_t u_{t-1}$ captures the cross-term in $(u_t - u_{t-1})^2$.

**Backward Riccati Pass (with Cross-Term $\frac{1}{2}M = [0,\; -1]$):**
- **Step $h = 1$:** $S_1 = 2 + [0.5,\; 1]\begin{bmatrix} 4 & 0 \\ 0 & 0 \end{bmatrix}\begin{bmatrix} 0.5 \\ 1 \end{bmatrix} = 3$, and $\frac{1}{2}M + F_u^\top P_2 F_z = [0,\; -1] + [2,\; 0] = [2,\; -1]$:
  $$K_1^* = -\frac{1}{3}[2,\; -1] = \left[-\frac{2}{3},\; +\frac{1}{3}\right] \approx [-0.6667,\; +0.3333], \qquad P_1 = \begin{bmatrix} 20/3 & 2/3 \\ 2/3 & 2/3 \end{bmatrix}$$
- **Step $h = 0$:** $S_0 = 2 + [0.5,\; 1]\begin{bmatrix} 20/3 & 2/3 \\ 2/3 & 2/3 \end{bmatrix}\begin{bmatrix} 0.5 \\ 1 \end{bmatrix} = 2 + \left(\frac{5}{3} + \frac{2}{3} + \frac{2}{3}\right) = 5$, and $\frac{1}{2}M + F_u^\top P_1 F_z = [0,\; -1] + [4,\; 0] = [4,\; -1]$:
  $$K_0^* = -\frac{1}{5}[4,\; -1] = [-0.8000,\; +0.2000], \qquad P_0 = \begin{bmatrix} 112/15 & 4/5 \\ 4/5 & 4/5 \end{bmatrix} \approx \begin{bmatrix} 7.4667 & 0.8000 \\ 0.8000 & 0.8000 \end{bmatrix}$$

**Forward Rollout from $z_0 = [0.40,\; 0]^\top$ vs. Unpenalized LQR (Example 2):**
1. **Step $t = 0$:** $u_0^* = -0.8(0.40) + 0.2(0) = -0.3200$ ($\Delta u_0 = -0.3200$), giving $x_1 = 0.40 + 0.5(-0.3200) = 0.2400\text{ rad}$ and stage cost $0.8448$. Compare with Example 2 ($c_{\Delta u} = 0$), which spiked immediately to $u_0^* = -0.4800$ (**$33.3\%$ lower initial 12V STS3215 load jump**).
2. **Step $t = 1$:** $u_1^* = -\frac{2}{3}(0.2400) + \frac{1}{3}(-0.3200) = -0.2667$ ($\Delta u_1 = +0.0533$), giving $x_2 = 0.1067\text{ rad}$ and stage cost $0.3044$. Notice $|\Delta u_1| = 0.0533$ versus $|\Delta u_1| = |-0.1600 - (-0.4800)| = 0.3200$ in Example 2—a **$6\times$ smoother control-rate transition**!
3. **Exact Cost-to-Go Check:** Total cost $= 0.8448 + 0.304356 + 4(0.106667)^2 = 1.194667$, matching $z_0^\top P_0 z_0 = \frac{112}{15}(0.40)^2 = 1.194667$ identically.

---

### Example 7 — Runnable PyTorch Autograd iLQR + Receding-Horizon MPC on 6-DOF SO-101

In Example 3, we hand-coded finite-difference Jacobians (`eps = 1e-5`) and analytic cost gradients. Using **PyTorch (`torch.func`)**, we can differentiate the full non-linear 6-DOF SO-101 forward kinematics, smooth `tanh` actuator saturation, tabletop clearance barrier, downward wrist pitch alignment, dynamic `gripper` closing, joint-limit barriers, and **$\Delta u$ control-rate smoothing** across the entire horizon in parallel via `torch.vmap`—with zero manual Jacobian code.

```python
import torch

torch.set_default_dtype(torch.float64)

JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]
JOINT_LOW = torch.tensor([-1.92, -1.75, -1.69, -1.66, -2.74, 0.00])
JOINT_HIGH = torch.tensor([1.92, 1.75, 1.69, 1.66, 2.74, 1.75])
L1, L2, L3, BASE_Z = 0.116, 0.135, 0.134, 0.115


def so101_fk_torch(q: torch.Tensor) -> torch.Tensor:
    pan, lift, elbow, wrist_f = q[0], q[1], q[2], q[3]
    t1, t2, t3 = lift, lift + elbow, lift + elbow + wrist_f
    r = L1 * torch.sin(t1) + L2 * torch.sin(t2) + L3 * torch.sin(t3)
    z = BASE_Z + L1 * torch.cos(t1) + L2 * torch.cos(t2) + L3 * torch.cos(t3)
    return torch.stack([r * torch.cos(pan), r * torch.sin(pan), z])


def step_dynamics(x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Augmented 12-D state x = [q (6,), u_prev (6,)] at 20 Hz (dt = 0.05 s)."""
    q = x[:6]
    dq = 0.06 * torch.tanh(u)
    q_next = torch.clamp(q + dq, JOINT_LOW, JOINT_HIGH)
    return torch.cat([q_next, u])


def stage_cost_fn(
    x: torch.Tensor, u: torch.Tensor, target: torch.Tensor, is_terminal: bool = False
) -> torch.Tensor:
    q, u_prev = x[:6], x[6:]
    ee = so101_fk_torch(q)
    w_ee = 180.0 if is_terminal else 60.0
    ee_cost = w_ee * torch.sum((ee - target) ** 2)
    z_pen = 250.0 * torch.relu(0.02 - ee[2]) ** 2  # Tabletop safety z >= 0.02 m
    pitch = q[1] + q[2] + q[3]
    orient_cost = 0.10 * (pitch - torch.pi) ** 2 + 0.30 * q[4] ** 2  # wrist_roll -> 0
    dist = torch.linalg.norm(ee - target)
    g_des = torch.where(dist < 0.05, torch.tensor(0.25), torch.tensor(1.10))
    grip_cost = 1.5 * (q[5] - g_des) ** 2  # Close gripper inside 5 cm grasp zone
    margin = 0.05
    lim_pen = 50.0 * torch.sum(
        torch.relu(JOINT_LOW + margin - q) ** 2 + torch.relu(q - (JOINT_HIGH - margin)) ** 2
    )
    if is_terminal:
        return ee_cost + z_pen + orient_cost + grip_cost + lim_pen
    du = u - u_prev
    return (
        ee_cost + z_pen + orient_cost + grip_cost + lim_pen
        + 0.04 * torch.sum(u ** 2)
        + 0.20 * torch.sum(du ** 2)
    )


def _single_step_derivs(x: torch.Tensor, u: torch.Tensor, target: torch.Tensor):
    Fx = torch.func.jacrev(step_dynamics, argnums=0)(x, u)
    Fu = torch.func.jacrev(step_dynamics, argnums=1)(x, u)
    lx = torch.func.grad(stage_cost_fn, argnums=0)(x, u, target, False)
    lu = torch.func.grad(stage_cost_fn, argnums=1)(x, u, target, False)
    lxx = torch.func.hessian(stage_cost_fn, argnums=0)(x, u, target, False)
    luu = torch.func.hessian(stage_cost_fn, argnums=1)(x, u, target, False)
    lux = torch.func.jacrev(torch.func.grad(stage_cost_fn, argnums=1), argnums=0)(
        x, u, target, False
    )
    return Fx, Fu, lx, lu, lxx, luu, lux


batched_derivs = torch.vmap(_single_step_derivs, in_dims=(0, 0, None))
term_grad_fn = torch.func.grad(stage_cost_fn, argnums=0)
term_hess_fn = torch.func.hessian(stage_cost_fn, argnums=0)


def psd_regularize(M: torch.Tensor, min_eig: float = 1e-4) -> torch.Tensor:
    M_sym = 0.5 * (M + M.T)
    evals, evecs = torch.linalg.eigh(M_sym)
    return (evecs * torch.clamp(evals, min=min_eig)) @ evecs.T


def ilqr_solve_torch(
    x0: torch.Tensor, u_init: torch.Tensor, target: torch.Tensor, n_iters: int = 12
):
    H = u_init.shape[0]
    u_seq = u_init.clone()

    def rollout_fn(x_start: torch.Tensor, u_s: torch.Tensor) -> torch.Tensor:
        xs = [x_start]
        cur = x_start
        for t in range(H):
            cur = step_dynamics(cur, u_s[t])
            xs.append(cur)
        return torch.stack(xs)

    def total_cost(x_s: torch.Tensor, u_s: torch.Tensor) -> torch.Tensor:
        c = sum(stage_cost_fn(x_s[t], u_s[t], target, False) for t in range(H))
        return c + stage_cost_fn(x_s[-1], torch.zeros(6), target, True)

    x_seq = rollout_fn(x0, u_seq)
    reg = 1e-3

    for _ in range(n_iters):
        Fxs, Fus, lxs, lus, lxxs, luus, luxs = batched_derivs(x_seq[:-1], u_seq, target)
        Vx = term_grad_fn(x_seq[-1], torch.zeros(6), target, True)
        Vxx = psd_regularize(term_hess_fn(x_seq[-1], torch.zeros(6), target, True))
        k_seq = torch.zeros((H, 6))
        K_seq = torch.zeros((H, 6, 12))

        for t in range(H - 1, -1, -1):
            Fx, Fu = Fxs[t], Fus[t]
            lxx = psd_regularize(lxxs[t])
            Qx = lxs[t] + Fx.T @ Vx
            Qu = lus[t] + Fu.T @ Vx
            Qxx = lxx + Fx.T @ Vxx @ Fx
            Quu = psd_regularize(luus[t] + Fu.T @ Vxx @ Fu) + reg * torch.eye(6)
            Qux = luxs[t] + Fu.T @ Vxx @ Fx

            k = -torch.linalg.solve(Quu, Qu)
            K = -torch.linalg.solve(Quu, Qux)
            k_seq[t], K_seq[t] = k, K

            Vx = Qx + K.T @ Quu @ k + K.T @ Qu + Qux.T @ k
            Vxx = psd_regularize(Qxx + K.T @ Quu @ K + K.T @ Qux + Qux.T @ K)

        cur_cost = total_cost(x_seq, u_seq)
        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.1):
            u_new = torch.zeros_like(u_seq)
            x_new = [x0]
            cur = x0
            for t in range(H):
                u_t = torch.clamp(
                    u_seq[t] + alpha * k_seq[t] + K_seq[t] @ (cur - x_seq[t]), -1.0, 1.0
                )
                u_new[t] = u_t
                cur = step_dynamics(cur, u_t)
                x_new.append(cur)
            x_new_t = torch.stack(x_new)
            if total_cost(x_new_t, u_new) < cur_cost:
                x_seq, u_seq, reg, accepted = x_new_t, u_new, max(1e-5, reg * 0.5), True
                break
        if not accepted:
            reg *= 5.0
            if reg > 1e3:
                break
    return x_seq, u_seq


def true_plant_step(q_cur: torch.Tensor, u_cmd: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """15% actuator under-actuation + gravity droop on lift/elbow + 12-bit encoder noise."""
    droop = torch.tensor([0.0, -0.008, -0.006, 0.0, 0.0, 0.0])
    noise = 0.003 * torch.randn(6, generator=gen)
    dq = 0.06 * 0.85 * torch.tanh(u_cmd) + droop + noise
    return torch.clamp(q_cur + dq, JOINT_LOW, JOINT_HIGH)


if __name__ == "__main__":
    q_init = torch.tensor([0.0, 0.35, 0.75, 0.45, 0.15, 1.20])
    x_init = torch.cat([q_init, torch.zeros(6)])
    target = torch.tensor([0.24, 0.08, 0.04])

    # 1. Open-loop PyTorch autograd iLQR (25 steps @ 20 Hz = 1.25 s)
    gen = torch.Generator().manual_seed(42)
    _, u_ol = ilqr_solve_torch(x_init, torch.zeros((25, 6)), target, n_iters=15)
    q_ol = q_init.clone()
    for t in range(25):
        q_ol = true_plant_step(q_ol, u_ol[t], gen)

    # 2. Receding-horizon Autograd iLQR-MPC (h_mpc = 8, warm-started)
    gen = torch.Generator().manual_seed(42)
    q_mpc, u_prev = q_init.clone(), torch.zeros(6)
    u_warm = torch.zeros((8, 6))
    du_sq_sum = 0.0
    for _ in range(25):
        x_obs = torch.cat([q_mpc, u_prev])
        _, u_plan = ilqr_solve_torch(x_obs, u_warm, target, n_iters=4)
        u_cmd = u_plan[0]
        du_sq_sum += float(torch.sum((u_cmd - u_prev) ** 2))
        q_mpc = true_plant_step(q_mpc, u_cmd, gen)
        u_prev = u_cmd.clone()
        u_warm = torch.vstack([u_plan[1:], torch.zeros((1, 6))])

    ee_ol, ee_mpc = so101_fk_torch(q_ol), so101_fk_torch(q_mpc)
    print(f"Open-loop Autograd iLQR EE error: {torch.linalg.norm(ee_ol - target):.4f} m (z={ee_ol[2]:.4f} m)")
    print(f"Receding-horizon MPC EE error:     {torch.linalg.norm(ee_mpc - target):.4f} m (z={ee_mpc[2]:.4f} m)")
    print(f"Mean ||Delta u||^2 per 20 Hz step: {du_sq_sum / 25:.4f}")
    for name, val in zip(JOINT_NAMES, q_mpc.tolist()):
        print(f"  {name:14s}: {val:+.3f} rad")
```

Running this script produces:
```text
Open-loop Autograd iLQR EE error: 0.0527 m (z=0.0761 m)
Receding-horizon MPC EE error:     0.0078 m (z=0.0476 m)
Mean ||Delta u||^2 per 20 Hz step: 0.1753
  shoulder_pan  : +0.316 rad
  shoulder_lift : +0.695 rad
  elbow_flex    : +1.106 rad
  wrist_flex    : +0.986 rad
  wrist_roll    : +0.005 rad
  gripper       : +0.325 rad
```
Notice how `psd_regularize` protects the backward pass from non-convex `relu` barriers and piecewise-differentiable `gripper` switching, while receding-horizon MPC rejects the $15\%$ actuator gain loss plus gravity droop on `shoulder_lift` and `elbow_flex` to reach **$7.8\text{ mm}$** accuracy—and closes `gripper` to $+0.325\text{ rad}$ once inside the $5\text{ cm}$ grasp zone.

---

## 4. SO-101 Hardware Safety & Practical Tips

- **Control-Rate Penalty ($\Delta u$) Saves Gears:** High state-cost ratios ($C_x \gg C_u$) yield large Riccati gains $K_t^*$, which amplify 12-bit STS3215 encoder quantization noise into audible buzzing and rapid servo heating. Always augment the state with $u_{t-1}$ and include $C_{\Delta u} \succ 0$ before running on 12V follower servos.
- **Respect $20\text{ Hz}$ Timing Budgets:** Keep `h_mpc` small ($8\text{–}15$ steps) and **warm-start** $u^{(0)}$ from the shifted previous solution (`u_plan[1:]`) so each MPC tick finishes well under the $50\text{ ms}$ control period.
- **Enforce Workspace & Joint Bounds:** iLQR natively penalizes soft limits, but always apply hard clamping (`|\Delta q_i| \le 0.05 rad`, $z_{\text{ee}} \ge 0.015\text{ m}$, $r \le 0.46\text{ m}$) as a final safety gate before writing to the USB-to-Serial bus.
- **Thermal & Torque Watchdog:** Under continuous trajectory tracking against gravity (especially `shoulder_lift` and `elbow_flex` at full extension), monitor STS3215 telemetry and pause if $T_{\text{servo}} > 60^\circ\text{C}$ or load exceeds $80\%$ stall torque.

---

## 5. Hands-On Exercises

**Exercise 1 (Curse of Dimensionality).** Suppose you discretize the 5 arm joints of the SO-101 (`shoulder_pan` through `wrist_roll`) and their velocities ($d = 10$), plus 5 joint actions ($k = 5$), using $\epsilon = 0.05$ (20 bins per dimension). How many state-action grid points would tabular Value Iteration require, and why does LQR bypass this limit?

<details><summary>Solution</summary>

With $20 = 1/\epsilon$ bins per dimension across $d + k = 15$ total dimensions, the discretized grid has:
$$\left(\frac{1}{\epsilon}\right)^{d+k} = 20^{15} = 3.2768 \times 10^{19}\text{ state-action pairs.}$$
Storing even 1 byte per entry would require $> 32\text{ exabytes}$ of RAM. LQR avoids discretization completely because a quadratic value function $J_h^*(x) = x^\top P_h x$ is parameterized by a single $d \times d$ matrix ($10 \times 10 = 100$ numbers) regardless of continuous resolution.

</details>

**Exercise 2 (Stochastic LQR & Certainty Equivalence).** Suppose `elbow_flex` experiences zero-mean Gaussian belt/gear backlash noise $w_t \sim \mathcal{N}(0, \sigma^2 I)$ in $x_{t+1} = F_x x_t + F_u u_t + w_t$. Show why the optimal Riccati gain $K_h^*$ is identical to the deterministic case while $J_h^*(x_t)$ increases by $p_h$.

<details><summary>Solution</summary>

Substituting $J_{h+1}^*(x') = (x')^\top P_{h+1} x' + p_{h+1}$ into the Bellman expectation:
$$\mathbb{E}_{w_t}\!\left[(F_x x_t + F_u u_t + w_t)^\top P_{h+1} (F_x x_t + F_u u_t + w_t) + p_{h+1}\right]$$
Because $\mathbb{E}[w_t] = 0$, the cross-terms $2 (F_x x_t + F_u u_t)^\top P_{h+1} \mathbb{E}[w_t]$ vanish, leaving:
$$(F_x x_t + F_u u_t)^\top P_{h+1} (F_x x_t + F_u u_t) + \underbrace{\operatorname{tr}(P_{h+1} \sigma^2 I) + p_{h+1}}_{p_h}.$$
Since $p_h$ does not depend on $u_t$, $\nabla_{u_t} Q_h^*(x_t, u_t)$ is completely unchanged, so $K_h^*$ is identical (certainty equivalence) while $J_h^*(x_t) = x_t^\top P_h x_t + p_h$ accumulates the unavoidable noise cost.

</details>

**Exercise 3 (Penalizing $\Delta u$ via State Augmentation).** Write the augmented state $\tilde{x}_t$, transition matrices $(\tilde{F}_x, \tilde{F}_u)$, and cost term needed to penalize $(u_t - u_{t-1})^\top C_{\Delta u} (u_t - u_{t-1})$ in standard LQR form.

<details><summary>Solution</summary>

Define $\tilde{x}_t = \begin{bmatrix} x_t \\ u_{t-1} \end{bmatrix} \in \mathbb{R}^{d+k}$. Then the linear dynamics become:
$$\tilde{x}_{t+1} = \begin{bmatrix} F_x & 0 \\ 0 & 0 \end{bmatrix} \tilde{x}_t + \begin{bmatrix} F_u \\ I_k \end{bmatrix} u_t.$$
Notice that $\Delta u_t = u_t - u_{t-1} = \begin{bmatrix} 0 & -I_k \end{bmatrix} \tilde{x}_t + u_t$, so expanding $\Delta u_t^\top C_{\Delta u} \Delta u_t$ adds $C_{\Delta u}$ to the lower-right block of $\tilde{C}_x$, $C_{\Delta u}$ to $\tilde{C}_u$, and a bilinear cross-term $-2 u_t^\top C_{\Delta u} u_{t-1}$ (handled by the standard 2nd-order LQR cross-matrix $M$).

</details>

**Exercise 4 (Tuning iLQR-MPC in Python).** In the Example 3 script, increase `w_u` from `0.05` to `2.0`, or change the actuator mismatch from `0.85` to `0.60`. Observe how backtracking line search and receding-horizon replanning behave.

<details><summary>Solution</summary>

Raising `w_u` from `0.05` to `2.0` heavily penalizes joint motion, producing gentler, lower-torque trajectories that take slightly more steps (or settle with a small steady-state offset if `H = 20` is short) while keeping STS3215 servo loads low. Reducing actuator effectiveness to `0.60` (simulating heavy payload droop) degrades open-loop iLQR substantially ($> 10\text{ cm}$ error), whereas MPC continues observing the true shortfall at every step and drives the end-effector onto the target.

</details>

---

## 6. Key Takeaways

- **Finite-Horizon Optimal Control** uses time-indexed policies $\pi_h$ and cost-to-go $J_h^*(x)$ solved backward from $H$; grid discretization fails above $5\text{–}6$ dimensions.
- **LQR** solves linear-quadratic continuous control in closed form via the backward **Riccati recursion** ($K_h^*, P_h$) and extends cleanly to **LTV**, **affine**, **stochastic** (certainty-equivalent), and **$\Delta u$-smoothed** systems.
- **iLQR** handles non-linear dynamics and non-quadratic costs by alternating 1st/2nd-order Taylor approximations, LTV-Riccati backward passes, and line-searched forward rollouts with PSD regularization.
- **MPC** turns iLQR into a closed-loop **receding-horizon** controller that replans online at every $20\text{ Hz}$ tick, compensating for SO-101 model mismatch, backlash, and external disturbances.

---

[← Previous: Module 05](05-policy-iteration.md) · [Course Home](../index.md) · [Next: Module 07 →](07-approximate-policy-iteration.md)
