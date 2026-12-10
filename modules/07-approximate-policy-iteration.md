[Course Home](../index.md) · [SO-101 Guide](../so101-guide.md) · [← Previous: Module 06](06-lqr-ilqr-mpc.md) · [Next: Module 08 →](08-q-learning-sarsa.md)

# Module 07: Approximate Policy Iteration (API)

> **Source Lecture:** `L07_approximate_policy_iteration.pdf` · **Signature SO-101 Task:** Fitting joint-space value predictors under shifting SO-101 trajectory distributions

> **Interactive Lab:** [Launch Notebook (07_approximate_policy_iteration.ipynb)](../notebooks/07_approximate_policy_iteration.ipynb ':ignore')

---

## Learning Objectives

By the end of this module, you will be able to:
1. Define the **discounted state-action visitation probability** $d_{s_0}^\pi(s,a)$ as an infinite geometric mixture over trajectory time steps and sample from it without knowing the transition model.
2. Formulate **Approximate Policy Iteration (API)** for large or continuous state spaces using a **function class** $\mathcal{F}$ to fit $\hat{Q}^{\pi_t}$ directly—eliminating the need to know the MDP dynamics $T$.
3. Implement **unbiased two-step data generation** (geometric roll-in and geometric-termination roll-out) paired with **least-squares regression (Empirical Risk Minimization)**.
4. Diagnose **covariate / distribution shift** between $d_{\mu_0}^{\pi_k}$ and $d_{\mu_0}^{\pi_{k+1}}$, and explain why distribution mismatch destroys monotonic improvement and causes **policy oscillation (chattering)**.
5. Apply **mixture-distribution roll-ins** ($(1-\alpha) d_{\mu_0}^{\pi_k} + \alpha \nu_{\text{exp}}$) to stabilize value fitting on the Hugging Face SO-101 arm and connect them to replay mixing in LeRobot HIL-SERL.

---

## 1. Why This Matters on the Hugging Face SO-101 Arm

In Module 05, exact **Policy Iteration** solved tabular MDPs with guaranteed monotonic improvement $V^{\pi_{t+1}} \ge V^{\pi_t}$. In Module 06, **LQR and iLQR** bypassed discretization by assuming known dynamics and smooth quadratic costs. Real-world manipulation on a **Hugging Face LeRobot SO-101** (`so101_follower`) breaks both assumptions:
- **Continuous, High-Dimensional State:** Even tracking joint positions and velocities $(q_t, \dot{q}_t) \in \mathbb{R}^{12}$ across `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, and `gripper` (plus target coordinates or camera features) makes tabular evaluation impossible.
- **Unknown Hardware Dynamics:** Backlash in the 3D-printed PLA/PETG links, **Feetech STS3215** servo deadbands, cable drag on the 12V serial bus, and tabletop contact friction mean we rarely know the true transition kernel $T(s' \mid s,a)$ upfront.

**Approximate Policy Iteration (API)** moves us into **model-free RL**: instead of storing a table over $\mathcal{S}$ or differentiating a physics model, we collect real roll-outs from `SO101SimEnv`, `gym_hil`, or physical teleoperation (`so101_leader` / `so101_follower`) and fit a value predictor $\hat{Q}^{\pi_t} \in \mathcal{F}$ via regression. However, robotics introduces a notorious trap: as soon as greedy improvement changes the arm's trajectory from $\pi_k$ to $\pi_{k+1}$, the arm visits **new joint poses** where the fitted $\hat{Q}^{\pi_k}$ was never trained—causing violent **chattering** on the STS3215 servos unless we deliberately mix exploratory trajectories into our training distribution.

---

## 2. Core Theory & Mathematics

### 2.1 Infinite-Horizon Setup & State Visitation Probability $d^\pi$

> **Recap Bridge (`L07` `[p2–p14]` — From Finite-Horizon Control to Model-Free Infinite Horizon):** In Modules 04–06, we first analyzed finite-horizon MDPs $(\mathcal{S}, \mathcal{A}, R, T, H, \mu_0)$ with time-dependent policies $\pi_h$, and then continuous optimal control minimizing $\mathbb{E}_\pi\!\left[c_H(x_H) + \sum_{h=0}^{H-1} c_h(x_h, u_h)\right]$. Discretizing an $n$-dimensional state space requires $(1/\epsilon)^n$ grid cells—feasible up to only $5\text{–}6$ dimensions due to **Bellman's Curse of Dimensionality**, and impossible once we add velocities or object coordinates to the 6-DOF SO-101 arm. Closed-form **LQR / Riccati** backups bypass discretization only when dynamics $(F_x, F_u)$ are known and costs $(C_x, C_u)$ are quadratic. Here we drop known dynamics entirely and tackle unknown infinite-horizon MDPs via function approximation.

Consider an infinite-horizon discounted MDP $(\mathcal{S}, \mathcal{A}, R, T, \gamma, \mu_0)$ with initial state distribution $s_0 \sim \mu_0$, discount factor $\gamma \in [0, 1)$, and bounded rewards $r(s,a) \in [0, 1]$, which implies bounded action values:

$$Q^\pi(s,a) \in \left[0, \frac{1}{1-\gamma}\right] \quad \forall (s,a) \in \mathcal{S} \times \mathcal{A}$$

Suppose we deploy a policy $\pi$ from starting state $s_0$. Let $\mathbb{P}_h^\pi(s,a; s_0)$ denote the probability of visiting state-action pair $(s,a)$ at step $h$ when executing $\pi$ starting at $s_0$. Weighting each time step $h$ by $\gamma^h$ and normalizing by $(1-\gamma)$ defines the **discounted state-action visitation probability**:

$$d_{s_0}^\pi(s,a) = (1-\gamma) \sum_{h=0}^{\infty} \gamma^h\, \mathbb{P}_h^\pi(s,a; s_0), \qquad d_{\mu_0}^\pi(s,a) = \mathbb{E}_{s_0 \sim \mu_0}\!\left[d_{s_0}^\pi(s,a)\right]$$

Because $\sum_{h=0}^\infty (1-\gamma)\gamma^h = 1$ and each $\mathbb{P}_h^\pi(\cdot; s_0)$ is a valid probability distribution over $\mathcal{S} \times \mathcal{A}$, $d_{s_0}^\pi$ (and $d_{\mu_0}^\pi$) is an **infinite geometric mixture** of step-wise visitation distributions—and therefore a valid probability distribution itself. Marginalizing over actions gives the state visitation measure $d_{\mu_0}^\pi(s) = \sum_{a \in \mathcal{A}} d_{\mu_0}^\pi(s,a)$, which satisfies the **Bellman flow conservation identity**:

$$d_{\mu_0}^\pi(s') = (1-\gamma)\mu_0(s') + \gamma \sum_{s \in \mathcal{S},\, a \in \mathcal{A}} d_{\mu_0}^\pi(s,a)\, T(s' \mid s,a)$$

Equivalently, $d_{\mu_0}^\pi$ is the stationary distribution of a modified Markov chain that follows $\pi$ with probability $\gamma$ and teleports back to $s_0 \sim \mu_0$ with probability $1-\gamma$ at every step.

### 2.2 Approximate Policy Iteration (API) & Direct $Q$-Approximation

When $|\mathcal{S}|$ is huge or continuous, we cannot enumerate every $s \in \mathcal{S}$ to compute exact $V^\pi(s)$ or $Q^\pi(s,a)$. **Approximate Policy Iteration (API)** replaces exact policy evaluation with a learned approximation $\hat{Q}^{\pi_t}$ while keeping action selection tractable (assuming $\mathcal{A}$ is finite or discretized, e.g., cardinal joint-delta commands on the SO-101):

1. **Initialize** an arbitrary policy $\pi_0$.
2. **For** $t = 0, 1, \dots, T$:
   - **Approximate Policy Evaluation:** Fit $\hat{Q}^{\pi_t} \approx Q^{\pi_t}$ from a chosen **function class** $\mathcal{F} : \mathcal{S} \times \mathcal{A} \to [0, \frac{1}{1-\gamma}]$ (such as linear combinations of basis features $\phi(s,a)^\top \theta$, RBF networks, neural networks, or non-parametric regressors).
   - **Greedy Policy Improvement:** Define $\pi_{t+1}(s) = \arg\max_{a \in \mathcal{A}} \hat{Q}^{\pi_t}(s,a)$.

Why approximate $Q^\pi$ instead of $V^\pi$? Computing greedy actions from $\hat{V}^\pi$ requires evaluating $\arg\max_a \left[r(s,a) + \gamma \mathbb{E}_{s' \sim T(\cdot \mid s,a)} \hat{V}^\pi(s')\right]$, which still demands knowing the transition dynamics $T$. **Approximating $Q^\pi$ directly eliminates $T$ from both evaluation and improvement**—from this module onward, **the MDP dynamics are unknown**.

**Theoretical Error Bounds & Key Literature (`Bertsekas & Tsitsiklis 1996`; `Kakade & Langford 2002`; `Munos 2003, 2005`):** Even though `L07` skips the proofs in lecture, two classic results govern when $\hat{Q}^{\pi_t} \approx Q^{\pi_t}$ produces near-optimal policies:

1. **Performance Difference Lemma (Kakade & Langford, 2002):** For any two policies $\pi$ and $\pi'$,
   $$V^{\pi'}(\mu_0) - V^{\pi}(\mu_0) = \frac{1}{1-\gamma}\,\mathbb{E}_{s \sim d_{\mu_0}^{\pi'}}\!\left[Q^\pi(s, \pi'(s)) - V^\pi(s)\right]$$
   Notice the expectation is over **$d_{\mu_0}^{\pi'}$** (the *new* policy's visitation), not $d_{\mu_0}^{\pi}$!
2. **API Asymptotic Performance Bounds:**
   - **Uniform ($L_\infty$) Bound (Bertsekas & Tsitsiklis, 1996):** If $\|\hat{Q}^{\pi_t} - Q^{\pi_t}\|_\infty \le \epsilon$ at every iteration $t$, then
     $$\limsup_{t \to \infty} \|V^* - V^{\pi_t}\|_\infty \le \frac{2\gamma}{(1-\gamma)^2}\,\epsilon$$
   - **Weighted-$L_2$ Bound under Concentrability (Munos, 2003, 2005; Farahmand et al., 2010):** If regression under sampling distribution $\nu$ achieves $\mathbb{E}_{(s,a) \sim \nu}[(\hat{Q}^{\pi_t}(s,a) - Q^{\pi_t}(s,a))^2] \le \epsilon_2^2$ and the **concentrability coefficient** $C_\nu = \sup_\pi \left\|\frac{d_{\mu_0}^\pi}{\nu}\right\|_\infty < \infty$, then
     $$\limsup_{t \to \infty} \|V^* - V^{\pi_t}\|_{1,\mu_0} \le \frac{2\gamma}{(1-\gamma)^2}\sqrt{C_\nu}\,\epsilon_2$$

The $\frac{1}{(1-\gamma)^2}$ factor arises because one $\frac{1}{1-\gamma}$ scales single-step errors into horizon returns and a second $\frac{1}{1-\gamma}$ accumulates shifts across greedy policy updates. Classic practical instantiations include **Least-Squares Policy Iteration (LSPI)** (Lagoudakis & Parr, 2003) and **Fitted Q-Iteration (FQI)** (Ernst et al., 2005).

### 2.3 Unbiased Data Generation & Least-Squares Regression

Without knowing $T$, how do we build a regression dataset $\{(s_i, a_i), y_i\}_{i=1}^N$ to fit $\hat{Q}^{\pi_t} \in \mathcal{F}$? We use a **two-step sampling procedure**:

1. **Roll-in (sampling $s_i \sim d_{\mu_0}^{\pi_t}$ and test action $a_i$):**
   - Sample $s_0 \sim \mu_0$.
   - Sample horizon $h \sim \text{Geom}(1-\gamma)$ so that $\mathbb{P}(H = h) = (1-\gamma)\gamma^h$ for $h = 0, 1, 2, \dots$.
   - Execute $\pi_t$ for $h$ steps to reach $s_h \sim d_{\mu_0}^{\pi_t}$.
   - **Action-Exploration Edge Case:** If $\pi_t$ is deterministic and we also chose $a_h = \pi_t(s_h)$, the regression dataset would never label off-policy actions $a \neq \pi_t(s_h)$, leaving $\arg\max_a \hat{Q}^{\pi_t}(s,a)$ blind to better alternatives. Therefore, at $s_h$ we branch $a_i \sim \text{Uniform}(\mathcal{A})$ (or evaluate every $a \in \mathcal{A}$), then resume $\pi_t$ from step $h+1$ onward.
2. **Roll-out & Target Estimation (unbiased estimate of $Q^{\pi_t}(s,a)$):**
   - Ideally we would average infinite-horizon discounted returns $\sum_{h=0}^\infty \gamma^h r_h$, which never terminates in finite time. Instead, **use $\gamma$ as a survival probability**:
   - Start at $(s,a)$. At step $h = 0, 1, \dots$: receive $r_h = r(s_h, a_h)$, then **terminate with probability $1-\gamma$** and return $y = \sum_{\tau=0}^L r_\tau$ (where $L \in \{0, 1, \dots\}$ is the stopping step); otherwise, transition $s_{h+1} \sim T(\cdot \mid s_h, a_h)$ and act with $a_{h+1} \sim \pi_t(s_{h+1})$.

**Why is $y$ an unbiased estimator of $Q^{\pi_t}(s,a)$?** Because the termination coin flips are **independent** of the trajectory dynamics, step $h$ is reached iff the coin survived steps $0, \dots, h-1$, i.e. $\mathbb{P}(L \ge h) = \gamma^h$. Since $r_h \ge 0$ and $\sum_{h=0}^\infty \gamma^h < \infty$, Tonelli's theorem justifies exchanging expectation and infinite summation:

$$\mathbb{E}_{\text{traj}, L}\!\left[\sum_{h=0}^{L} r_h\right] = \mathbb{E}_{\text{traj}}\!\left[\sum_{h=0}^{\infty} \mathbb{E}_L\!\left[\mathbb{I}(L \ge h)\right] r_h\right] = \mathbb{E}_{\text{traj}}\!\left[\sum_{h=0}^{\infty} \gamma^h r_h\right] = Q^{\pi_t}(s,a)$$

**Variance & Bounded-Noise Edge Case:** Notice that even when $r_h \in [0, 1]$, the roll-out target $y \le L + 1$ has **sub-exponential tails** rather than a strict deterministic cap $|\epsilon_i| \le c$ (because $L+1 \sim \text{Geom}(1-\gamma)$ is unbounded). Its second moment satisfies $\mathbb{E}[(L+1)^2] = \frac{1+\gamma}{(1-\gamma)^2}$, so a single geometric roll-out can have variance up to $\operatorname{Var}(y) \le \frac{1+\gamma}{(1-\gamma)^2}$. Averaging $M$ independent roll-outs from $(s_i, a_i)$ cuts target variance by $1/M$ while preserving unbiasedness (and motivates TD bootstrapping in Module 08).

Given $\{(s_i, a_i, y_i)\}_{i=1}^N$, **Least-Squares Regression (Empirical Risk Minimization)** extracts $\hat{Q}^{\pi_t} \in \mathcal{F}$:

$$\hat{Q}^{\pi_t} = \arg\min_{f \in \mathcal{F}} \frac{1}{N} \sum_{i=1}^{N} \left(f(s_i, a_i) - y_i\right)^2$$

For a linear feature class $f_\theta(s,a) = \phi(s,a)^\top \theta$ with design matrix $\Phi \in \mathbb{R}^{N \times d}$, ERM reduces to ridge normal equations $\hat{\theta} = (\Phi^\top \Phi + \lambda I)^{-1}\Phi^\top y$; for neural networks, we minimize the same MSE via Adam/SGD. Both enjoy standard supervised generalization bounds under the *training* distribution.

### 2.4 Supervised Learning Digression: i.i.d. Regression vs. Distribution Mismatch

In standard supervised learning, we draw samples $(x_i, y_i)$ i.i.d. from a **fixed** distribution $D$, with $y_i = f(x_i) + \epsilon_i$, $\mathbb{E}[\epsilon_i] = 0$, and $|\epsilon_i| \le c$. Empirical Risk Minimization produces $\hat{f}$ with small prediction error **under the same distribution $D$**:

$$\mathbb{E}_{x \sim D}\!\left[\left(\hat{f}(x) - f(x)\right)^2\right] \text{ is small.}$$

However, if we deploy $\hat{f}$ on a **different** test distribution $D' \neq D$ (covariate shift), all bets are off:

$$\mathbb{E}_{x \sim D'}\!\left[\left(\hat{f}(x) - f(x)\right)^2\right] \text{ can be arbitrarily large!}$$

Specifically, when $D'$ is absolutely continuous with respect to $D$ ($D' \ll D$), importance weighting bounds test error by the worst-case density ratio $\mathbb{E}_{x \sim D'}[(\hat{f}(x) - f(x))^2] \le \left(\sup_x \frac{D'(x)}{D(x)}\right) \mathbb{E}_{x \sim D}[(\hat{f}(x) - f(x))^2]$. As soon as $\operatorname{supp}(D') \not\subseteq \operatorname{supp}(D)$, that ratio becomes $+\infty$, and global models (linear regressors or ReLU MLPs) extrapolate wildly outside the training convex hull.

### 2.5 Covariate Shift, Policy Oscillation, and Mixture Remedies

This exact **distribution mismatch** breaks API when the greedy policy updates from $\pi_k$ to $\pi_{k+1}$:
- During iteration $k$, on-policy roll-ins draw training data from $D = d_{\mu_0}^{\pi_k}$.
- Greedy policy improvement produces $\pi_{k+1}(s) = \arg\max_a \hat{Q}^{\pi_k}(s,a)$, which changes the trajectories the robot executes, shifting the visitation distribution to $D' = d_{\mu_0}^{\pi_{k+1}} \neq d_{\mu_0}^{\pi_k}$.
- In states heavily visited by $\pi_{k+1}$ that were rarely or never visited by $\pi_k$, $\hat{Q}^{\pi_k}$ extrapolates poorly. Overestimating a suboptimal action or underestimating a safe action causes $\pi_{k+1}$ to perform **worse** than $\pi_k$.
- **Loss of Monotonicity & Policy Chattering:** Unlike exact PI (Module 05), API **cannot guarantee monotonic improvement**. By the Performance Difference Lemma (Section 2.2), if $\hat{Q}^{\pi_k}$ overestimates $\pi_{k+1}$ at an out-of-distribution state $s \in \operatorname{supp}(d_{\mu_0}^{\pi_{k+1}}) \setminus \operatorname{supp}(d_{\mu_0}^{\pi_k})$, the perceived advantage $\hat{Q}^{\pi_k}(s, \pi_{k+1}(s)) - \hat{Q}^{\pi_k}(s, \pi_k(s)) > 0$ masks a *negative* true advantage $Q^{\pi_k}(s, \pi_{k+1}(s)) - V^{\pi_k}(s) < 0$. On iteration $k+1$, data is collected around the bad states of $\pi_{k+1}$, fixing those estimates and snapping $\pi_{k+2}$ back toward $\pi_k$—where the old region becomes stale again! This cyclic failure is called **policy oscillation (or chattering)**. Guaranteeing improvement requires a finite **concentrability / coverage** constant $C_\nu < \infty$ across all reachable policies (Munos, 2003, 2005).

```mermaid
flowchart LR
    P["Policy pi_k"] -->|"On-policy roll-in (alpha = 0)"| D["Dataset ~ d^pi_k"]
    D -->|"Least-Squares ERM"| Q["Fitted Q_hat^pi_k"]
    Q -->|"Greedy argmax_a"| P2["New Policy pi_{k+1}"]
    P2 -->|"Covariate Shift: d^pi_{k+1} != d^pi_k"| ERR["Extrapolation Error & Chattering"]
    ERR -.->|"Next Iter Re-fits Old Gap"| P
    MIX["Mixture Roll-in: (1-alpha) d^pi_k + alpha nu_exp"] -->|"Broad Workspace Coverage"| D
```

**Data Generation Remedy — Sampling from Mixtures:** Rather than rolling in purely from $d_{\mu_0}^{\pi_k}$, we sample from a **mixture distribution** combining the current policy with an exploratory distribution $\nu_{\text{exp}}$ (or a mixture of past policies $\{\pi_0, \dots, \pi_k\}$ and an exploratory policy $\pi_{\text{exp}}$) with mixing weight $\alpha \in (0, 1)$:

$$\nu_{\text{mix}} = (1 - \alpha)\, d_{\mu_0}^{\pi_k} + \alpha\, \nu_{\text{exp}}$$

To draw each training point: **flip a coin with probabilities $[1-\alpha, \alpha]$**, commit to $\pi_k$ or $\pi_{\text{exp}}$ for that roll-in, and collect $(s,a)$. This preserves support across neighboring joint configurations before $\pi_{k+1}$ steps into them, bounding the concentrability ratio $C_\nu$ and damping chattering. Two complementary extensions reinforce this in practice:
- **Historical Policy Aggregation (DAgger / Replay Mixing):** Mixing across *all* past policies $\nu_{\text{mix}} = (1-\alpha)\frac{1}{k+1}\sum_{j=0}^k d_{\mu_0}^{\pi_j} + \alpha \nu_{\text{exp}}$ (Ross, Gordon & Bagnell, 2011) prevents forgetting early workspace regions as $\pi_k$ evolves.
- **Conservative Policy Iteration (CPI):** Replacing hard greedy jumps with a soft mixture $\pi_{k+1} = (1-\eta)\pi_k + \eta \pi_k^{\text{greedy}}$ (Kakade & Langford, 2002) bounds single-step distribution shift by $\|d_{\mu_0}^{\pi_{k+1}} - d_{\mu_0}^{\pi_k}\|_1 \le \frac{2\gamma\eta}{1-\gamma}$, trading step speed for monotonic improvement guarantees.

---

## 3. Worked SO-101 Examples

### Example 1 — SO-101 Problem Formulation (Joint-Space API)

We formulate tabletop reaching on the SO-101 arm as an unknown-dynamics infinite-horizon MDP $(\mathcal{S}, \mathcal{A}, R, T, \gamma, \mu_0)$:
- **State Space $\mathcal{S} \subseteq \mathbb{R}^6$:** Continuous joint angles $q_t = [q_0, q_1, q_2, q_3, q_4, q_5]^\top$ (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`) in radians, starting around $q_0 \sim \mu_0 = \mathcal{N}(q_{\text{init}}, \sigma_0^2 I)$ with $q_{\text{init}} = [0.0, 0.40, 1.05, 0.45, 0.0, 1.20]^\top$.
- **Action Space $\mathcal{A}$ (Discrete for $\arg\max_a$):** Seven safe $20\text{ Hz}$ joint-delta primitives ($\Delta q_{\text{step}} = 0.06\text{ rad}$): `hold` ($0$), $\pm\Delta q$ on `shoulder_pan`, $\pm\Delta q$ on `shoulder_lift`, and $\pm\Delta q$ on `elbow_flex` (while `wrist_flex`, `wrist_roll`, and `gripper` hold fixed grasp alignment).
- **Reward $R(s,a) \in [0, 1]$:** Bounded proximity reward $r(q, a) = \operatorname{clip}\!\left(\exp(-4 \|q'_{0:3} - q_{\text{goal},0:3}\|_2) - 0.3\,\mathbb{I}_{\text{table\_hit}},\, 0,\, 1\right)$, ensuring $Q^\pi(q,a) \in [0, \frac{1}{1-\gamma}]$.
- **Safety Constraints:** Hard joint bounds `JOINT_LOW <= q <= JOINT_HIGH` and tabletop floor $z_{\text{ee}}(q') \ge 0.015\text{ m}$ (blocking downward pitch on `shoulder_lift`, `elbow_flex`, `wrist_flex` if violated).

---

### Example 2 — Step-by-Step Numerical Walkthrough

Suppose $\gamma = 0.80$ (so $1 - \gamma = 0.20$ and $Q^\pi \in [0, 5.0]$).

**Part A: Two-Step Unbiased $Q^{\pi_0}$ Estimation**
1. **Roll-in:** Sample $s_0 \sim \mu_0$ and draw $h \sim \text{Geom}(0.20)$. Suppose $h = 2$ (probability $0.80^2 \cdot 0.20 = 0.128$). Stepping $\pi_0$ twice places the arm at $q_2 = [0.10, 0.50, 0.95, 0.45, 0.0, 1.20]^\top\text{ rad}$. We select test action $a_0 = \text{`+shoulder\_lift`}$.
2. **Geometric-termination roll-outs ($M = 3$):** From $(q_2, a_0)$, execute $\pi_0$ while flipping a termination coin (stop prob $0.20$) after each reward:
   - Roll-out 1 stops at $L = 0$: $r_0 = 0.60 \implies y^{(1)} = 0.60$.
   - Roll-out 2 stops at $L = 2$: $(r_0, r_1, r_2) = (0.60, 0.65, 0.70) \implies y^{(2)} = 0.60 + 0.65 + 0.70 = 1.95$.
   - Roll-out 3 stops at $L = 1$: $(r_0, r_1) = (0.60, 0.66) \implies y^{(3)} = 0.60 + 0.66 = 1.26$.
   - Unbiased target estimate: $\bar{y} = \frac{0.60 + 1.95 + 1.26}{3} = \frac{3.81}{3} = 1.27$.

**Part B: Covariate Shift & Mixture Fix**
Let $x = q_{\text{goal,pan}} - q_{\text{pan}}$ (rad) be the `shoulder_pan` error for action `hold`. Under $\pi_0$, on-policy roll-ins ($\alpha = 0$) visit only two pre-target errors: $(x_1 = 0.40, y_1 = 1.10)$ and $(x_2 = 0.30, y_2 = 1.50)$.
1. **Linear ERM under $d^{\pi_0}$:** Fitting $\hat{Q}^{\pi_0}(x) = w_0 + w_1 x$ gives slope $w_1 = \frac{1.50 - 1.10}{0.30 - 0.40} = -4.0$ and $w_0 = 1.50 - (-4.0)(0.30) = 2.70$, i.e. $\hat{Q}^{\pi_0}(x) = 2.70 - 4.0x$ (training MSE $= 0$).
2. **Distribution shift under $\pi_1$:** When $\pi_1$ overshoots to $x_3 = -0.20\text{ rad}$ (where the true return drops back to $Q^{\pi_0}(-0.20) = 1.40$), our on-policy fit extrapolates $\hat{Q}^{\pi_0}(-0.20) = 2.70 - 4.0(-0.20) = 3.50$—a squared error of $(3.50 - 1.40)^2 = 4.41$! Because `hold` looks artificially worth $3.50$, the arm locks in an off-target pose and chatters on subsequent iterations.
3. **Mixture Remedy ($\alpha = 0.3$):** Adding an exploratory sample at $(x_3 = -0.20, y_3 = 1.40)$ and fitting quadratic $\hat{Q}(x) = w_0 + w_1 x + w_2 x^2$ solves:
   $$\begin{cases} w_0 + 0.40 w_1 + 0.16 w_2 = 1.10 \\ w_0 + 0.30 w_1 + 0.09 w_2 = 1.50 \\ w_0 - 0.20 w_1 + 0.04 w_2 = 1.40 \end{cases} \implies (w_0, w_1, w_2) = (1.86,\; 0.90,\; -7.0)$$
   Now $\hat{Q}^{\pi_0}$ matches all three points with $0$ shift error and peaks cleanly near $x = -\frac{w_1}{2w_2} \approx 0.064\text{ rad}$.

---

### Example 3 — Runnable Python Implementation (On-Policy vs. Mixture API on SO-101)

Save and run this self-contained NumPy script (`so101_api.py`). It implements L07's exact geometric roll-in, geometric-termination roll-out, and ridge least-squares $Q$-fitting over local joint-space RBF features on `shoulder_pan` and `shoulder_lift`, comparing pure on-policy API ($\alpha = 0$) against mixture-sampled API ($\alpha = 0.45$).

```python
import numpy as np

JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]
LINK_LENGTHS = {"base_height": 0.115, "upper_arm": 0.116, "forearm": 0.135, "wrist_to_tip": 0.134}
JOINT_LOW = np.array([-1.92, -1.75, -1.69, -1.66, -2.74, 0.00], dtype=np.float64)
JOINT_HIGH = np.array([1.92, 1.75, 1.69, 1.66, 2.74, 1.75], dtype=np.float64)


def so101_forward_kinematics(q: np.ndarray) -> np.ndarray:
    """Compute 3D end-effector position (m) from SO-101 joint angles q."""
    pan, lift, elbow, wrist_f, _, _ = q
    l1, l2, l3 = LINK_LENGTHS["upper_arm"], LINK_LENGTHS["forearm"], LINK_LENGTHS["wrist_to_tip"]
    t1, t2, t3 = lift, lift + elbow, lift + elbow + wrist_f
    r = l1 * np.sin(t1) + l2 * np.sin(t2) + l3 * np.sin(t3)
    z = LINK_LENGTHS["base_height"] + l1 * np.cos(t1) + l2 * np.cos(t2) + l3 * np.cos(t3)
    return np.array([r * np.cos(pan), r * np.sin(pan), z], dtype=np.float64)


STEP = 0.08
ACTIONS = np.array([
    [ 0.0,   0.0,  0.0, 0.0, 0.0, 0.0],  # 0: hold
    [ STEP,  0.0,  0.0, 0.0, 0.0, 0.0],  # 1: +shoulder_pan
    [-STEP,  0.0,  0.0, 0.0, 0.0, 0.0],  # 2: -shoulder_pan
    [ 0.0,  STEP,  0.0, 0.0, 0.0, 0.0],  # 3: +shoulder_lift
    [ 0.0, -STEP,  0.0, 0.0, 0.0, 0.0],  # 4: -shoulder_lift
], dtype=np.float64)

Q_INIT = np.array([0.0, 0.40, 1.05, 0.45, 0.0, 1.20], dtype=np.float64)
Q_GOAL = np.array([0.32, 0.72, 1.05, 0.45, 0.0, 1.20], dtype=np.float64)
TARGET_EE = so101_forward_kinematics(Q_GOAL)
RBF_CENTERS = np.array([[0.00, 0.40], [0.32, 0.40], [0.00, 0.72], [0.32, 0.72]], dtype=np.float64)


def step_arm(q: np.ndarray, action_idx: int) -> tuple[np.ndarray, float]:
    """Advance SO-101 by one discrete joint delta with tabletop Z-floor check."""
    next_q = np.clip(q + ACTIONS[action_idx], JOINT_LOW, JOINT_HIGH)
    table_hit = so101_forward_kinematics(next_q)[2] < 0.015
    if table_hit:
        next_q[1:4] = q[1:4]
    j_dist = float(np.linalg.norm(next_q[:2] - Q_GOAL[:2]))
    reward = float(np.clip(np.exp(-4.0 * j_dist) - (0.3 if table_hit else 0.0), 0.0, 1.0))
    return next_q, reward


def state_rbfs(q: np.ndarray) -> np.ndarray:
    sq = np.sum((RBF_CENTERS - q[:2][None, :]) ** 2, axis=1)
    return np.concatenate([[1.0], np.exp(-sq / (2.0 * 0.22 ** 2))])


def greedy_action(q: np.ndarray, W: np.ndarray) -> int:
    return int(np.argmax(W @ state_rbfs(q)))


def rollout_return(q: np.ndarray, a0: int, W: np.ndarray, gamma: float,
                   rng: np.random.Generator, is_random_policy: bool, m_rollouts: int = 16) -> float:
    """L07 unbiased geometric-termination Monte Carlo estimator averaged over M runs."""
    total = 0.0
    for _ in range(m_rollouts):
        q_curr, a_curr = q.copy(), a0
        while True:
            q_curr, r = step_arm(q_curr, a_curr)
            total += r
            if rng.random() < (1.0 - gamma):
                break
            a_curr = int(rng.integers(len(ACTIONS))) if is_random_policy else greedy_action(q_curr, W)
    return total / m_rollouts


def collect_dataset(W: np.ndarray, gamma: float, n_samples: int, alpha_mix: float,
                    rng: np.random.Generator, is_random_policy: bool = False):
    """Collect (phi(s), a, y) dataset via mixture roll-ins + geometric roll-outs."""
    d = state_rbfs(Q_INIT).shape[0]
    X, A, Y = np.zeros((n_samples, d)), np.zeros(n_samples, dtype=np.int64), np.zeros(n_samples)
    for i in range(n_samples):
        if rng.random() < alpha_mix:
            # Exploratory mixture component covering (shoulder_pan, shoulder_lift)
            q = Q_INIT.copy()
            q[0] = rng.uniform(-0.08, 0.44)
            q[1] = rng.uniform(0.30, 0.84)
            q = np.clip(q, JOINT_LOW, JOINT_HIGH)
        else:
            # On-policy geometric roll-in from mu0
            q = Q_INIT + rng.normal(0.0, 0.02, size=6)
            q[2:] = Q_INIT[2:]
            q = np.clip(q, JOINT_LOW, JOINT_HIGH)
            h_in = int(rng.geometric(1.0 - gamma)) - 1
            for _ in range(h_in):
                a_in = int(rng.integers(len(ACTIONS))) if is_random_policy else greedy_action(q, W)
                q, _ = step_arm(q, a_in)
        a0 = int(rng.integers(len(ACTIONS)))
        X[i], A[i] = state_rbfs(q), a0
        Y[i] = rollout_return(q, a0, W, gamma, rng, is_random_policy)
    return X, A, Y


def fit_q_least_squares(X: np.ndarray, A: np.ndarray, Y: np.ndarray, n_actions: int, ridge: float = 1e-2) -> np.ndarray:
    d = X.shape[1]
    W = np.zeros((n_actions, d), dtype=np.float64)
    for a in range(n_actions):
        mask = A == a
        if np.sum(mask) >= 2:
            Xa, Ya = X[mask], Y[mask]
            W[a] = np.linalg.solve(Xa.T @ Xa + ridge * np.eye(d), Xa.T @ Ya)
    return W


def evaluate_policy(W: np.ndarray, gamma: float, episodes: int = 10) -> tuple[float, float]:
    rng = np.random.default_rng(999)
    returns, final_dists = [], []
    for _ in range(episodes):
        q = Q_INIT + rng.normal(0.0, 0.02, size=6)
        q[2:] = Q_INIT[2:]
        q = np.clip(q, JOINT_LOW, JOINT_HIGH)
        G, disc = 0.0, 1.0
        for _ in range(25):
            q, r = step_arm(q, greedy_action(q, W))
            G += disc * r
            disc *= gamma
        returns.append(G)
        final_dists.append(float(np.linalg.norm(so101_forward_kinematics(q) - TARGET_EE)))
    return float(np.mean(returns)), float(np.mean(final_dists))


def run_api(alpha_mix: float, n_iters: int = 6, n_samples: int = 350, gamma: float = 0.75, seed: int = 42):
    rng = np.random.default_rng(seed)
    W = np.zeros((len(ACTIONS), state_rbfs(Q_INIT).shape[0]), dtype=np.float64)
    history = []
    for t in range(n_iters):
        X, A, Y = collect_dataset(W, gamma, n_samples, alpha_mix, rng, is_random_policy=(t == 0))
        W = fit_q_least_squares(X, A, Y, len(ACTIONS))
        history.append(evaluate_policy(W, gamma))
    return history


if __name__ == "__main__":
    print(f"Initial EE dist: {np.linalg.norm(so101_forward_kinematics(Q_INIT) - TARGET_EE)*100:.2f} cm")
    for alpha in [0.0, 0.45]:
        print(f"alpha={alpha:.2f}:")
        for t, (ret, dist) in enumerate(run_api(alpha_mix=alpha), 1):
            print(f"  iter {t}: return={ret:.3f}, final_ee_err={dist*100:.2f} cm")
```

**Observed Output Highlights:**
- With **pure on-policy roll-ins ($\alpha = 0.00$)**, initial distance ($14.13\text{ cm}$) drops briefly to $7.50\text{ cm}$, then oscillates wildly between $7.90\text{ cm}$, $18.47\text{ cm}$, $8.64\text{ cm}$, $13.57\text{ cm}$, and $19.46\text{ cm}$ as the greedy policy shifts out of the fitted RBF support.
- With **mixture roll-ins ($\alpha = 0.45$)**, the SO-101 smoothly converges down to $2.53\text{–}3.48\text{ cm}$ error with higher discounted returns ($1.48\text{–}1.53$).

---

### Example 4 — Algorithm Comparison & Real-World LeRobot Case (`HIL-SERL`)

| Dimension | Pure On-Policy API ($\alpha = 0$) | Mixture-Distribution API ($\alpha > 0$) | LeRobot HIL-SERL (`gym_hil` / Real Arm) |
| :--- | :--- | :--- | :--- |
| **Data Distribution** | $d_{\mu_0}^{\pi_k}$ (narrow current path) | $(1-\alpha) d_{\mu_0}^{\pi_k} + \alpha \nu_{\text{exp}}$ | $50\%$ `so101_leader` demo buffer $+ 50\%$ online `so101_follower` replay |
| **Dynamics Model $T$** | Unknown (model-free) | Unknown (model-free) | Unknown (model-free off-policy SAC) |
| **Covariate Shift Risk** | **Severe:** extrapolates on $d^{\pi_{k+1}}$ | **Low:** broad state coverage | **Controlled:** human corrections anchor $Q$ near task manifold |
| **Policy Stability** | Prone to chattering / regression | Stable convergence across iterations | Smooth real-world convergence in ~15–30 min |

**Real-World LeRobot Bridge:** In Hugging Face's **HIL-SERL** workflow (`lerobot` + `gym_hil`), training a critic purely on early autonomous `so101_follower` rollouts causes the exact distribution mismatch studied here: as soon as the policy drifts slightly left of a cube, the critic extrapolates wildly and slams or oscillates. Mixing **human teleoperation demos and live `so101_leader` interventions** into every critic mini-batch (typically $50/50$ offline demo + online replay sampling) is the direct deep-RL descendant of L07's mixture-distribution remedy.

---

### Example 5 — Exact Numerical Calculation of API Chattering & Performance Difference on SO-101

Consider a 4-pose corridor for the SO-101 `shoulder_lift` ($q_1$) driven at $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$, step increment $\Delta q_1 = 0.15\text{ rad}$, joint speed $3.0\text{ rad/s}$) on a 12V **Feetech STS3215** servo (rated $1.95\text{ N}\cdot\text{m}$ stall torque, $1.50\text{ A}$ stall current):

| State | `shoulder_lift` $q_1$ (rad) | STS3215 Load ($\%$ / Current at $12\text{ V}$) | $r(s, \text{hold})$ | $r(s, \text{lift+})$ |
| :--- | :--- | :--- | :--- | :--- |
| $s_0$ (start, $\mu_0(s_0)=1$) | $0.30\text{ rad}$ | $22\%$ ($0.33\text{ A}$) | $0.20$ | $0.20$ |
| $s_1$ (approach) | $0.45\text{ rad}$ | $31\%$ ($0.47\text{ A}$) | $0.50$ | $0.60$ |
| $s_2$ (goal pose) | $0.60\text{ rad}$ | $42\%$ ($0.63\text{ A}$) | $1.00$ | $0.20$ |
| $s_3$ (table-edge overload) | $0.75\text{ rad}$ | $88\%$ ($1.32\text{ A}$) | $0.10$ | $0.10$ |

Let $\gamma = 0.80$ ($1-\gamma = 0.20$), action `lift+` move $s_k \to s_{\min(k+1,3)}$, and initial policy $\pi_0$ take $\pi_0(s_0) = \text{lift+}$ and $\pi_0(s_1) = \pi_0(s_2) = \pi_0(s_3) = \text{hold}$.

1. **Exact $Q^{\pi_0}$ and on-policy visitation $d_{s_0}^{\pi_0}$:**
   - $V^{\pi_0}(s_1) = \frac{0.50}{0.20} = 2.50$, $V^{\pi_0}(s_2) = \frac{1.00}{0.20} = 5.00$, $V^{\pi_0}(s_3) = \frac{0.10}{0.20} = 0.50$.
   - $V^{\pi_0}(s_0) = Q^{\pi_0}(s_0, \text{lift+}) = 0.20 + 0.80(2.50) = 2.20$, while $Q^{\pi_0}(s_0, \text{hold}) = 0.20 + 0.80(2.20) = 1.96$.
   - $Q^{\pi_0}(s_1, \text{hold}) = 2.50$, $Q^{\pi_0}(s_1, \text{lift+}) = 0.60 + 0.80(5.00) = 4.60$.
   - $Q^{\pi_0}(s_2, \text{hold}) = 5.00$, $Q^{\pi_0}(s_2, \text{lift+}) = 0.20 + 0.80(0.50) = 0.60$.
   - Under $\pi_0$, step $h=0$ is at $s_0$ (weight $1-\gamma = 0.20$) and all $h \ge 1$ remain at $s_1$ (weight $\gamma = 0.80$), so $d_{s_0}^{\pi_0} = (0.20,\; 0.80,\; 0,\; 0)$.
2. **Linear ERM under $d_{s_0}^{\pi_0}$ ($\alpha = 0$) & extrapolation failure:**
   Fitting $\hat{Q}^{\pi_0}(q_1, a) = w_{a,0} + w_{a,1} q_1$ on $\{s_0, s_1\}$ ($q_1 \in \{0.30, 0.45\}$):
   - For `hold`: $w_{\text{hold},1} = \frac{2.50 - 1.96}{0.45 - 0.30} = 3.60$, $w_{\text{hold},0} = 1.96 - 3.60(0.30) = 0.88$. At $s_2$ ($q_1 = 0.60$): $\hat{Q}^{\pi_0}(s_2, \text{hold}) = 0.88 + 3.60(0.60) = 3.04$.
   - For `lift+`: $w_{\text{lift+},1} = \frac{4.60 - 2.20}{0.45 - 0.30} = 16.00$, $w_{\text{lift+},0} = 2.20 - 16.00(0.30) = -2.60$. At $s_2$ ($q_1 = 0.60$): $\hat{Q}^{\pi_0}(s_2, \text{lift+}) = -2.60 + 16.00(0.60) = 7.00$.
   Greedy improvement chooses $\pi_1(s_2) = \text{lift+}$ ($7.00 > 3.04$, vs. true $0.60 < 5.00$), slamming past the goal into $s_3$ at $88\%$ STS3215 load!
3. **Monotonicity violation verified via the Performance Difference Lemma:**
   Under $\pi_1$, the arm walks $s_0 \to s_1 \to s_2 \to s_3$ and stays at $s_3$, yielding:
   $$V^{\pi_1}(s_0) = 0.20 + 0.80\bigl(0.60 + 0.80(0.20 + 0.80 \times 0.50)\bigr) = 1.064 < 2.200 = V^{\pi_0}(s_0).$$
   Using $\pi_1$'s shifted visitation $d_{s_0}^{\pi_1} = (0.20,\; 0.16,\; 0.128,\; 0.512)$, the Performance Difference Lemma matches identically:
   $$V^{\pi_1}(s_0) - V^{\pi_0}(s_0) = \frac{1}{0.20}\Bigl[0.20(0) + 0.16(4.60 - 2.50) + 0.128(0.60 - 5.00) + 0.512(0)\Bigr] = 5(0.336 - 0.5632) = -1.136.$$

---

### Example 6 — Concentrability Bound, Mixture Stabilization & $20\text{ Hz}$ STS3215 Roll-out Budget

Continuing Example 5 ($\gamma = 0.80$, $20\text{ Hz}$ tick $= 50\text{ ms}$), suppose the optimal policy $\pi^*$ moves $s_0 \to s_1 \to s_2$ and holds at $s_2$, giving state visitation $d_{s_0}^{\pi^*} = (0.20,\; 0.16,\; 0.64,\; 0.00)$. We form a mixture sampling distribution $\nu_\alpha = (1-\alpha) d_{s_0}^{\pi_0} + \alpha \nu_{\text{unif}}$ with $\nu_{\text{unif}} = (0.25,\; 0.25,\; 0.25,\; 0.25)$:

1. **Concentrability ratio $C_{\nu_\alpha} \ge \max_s \frac{d_{s_0}^{\pi^*}(s)}{\nu_\alpha(s)}$ & Munos $L_2$ Bound** (assuming regression error $\epsilon_2 = 0.05$ and horizon factor $\frac{2\gamma}{(1-\gamma)^2} = \frac{1.60}{0.04} = 40$):
   - **$\alpha = 0.00$ (pure on-policy):** $\nu_0 = (0.20, 0.80, 0, 0) \implies C_{\nu_0} \ge \frac{0.64}{0} = +\infty$, so the Munos bound $\frac{2\gamma}{(1-\gamma)^2}\sqrt{C_{\nu_0}}\,\epsilon_2 = +\infty$ (unbounded shift failure).
   - **$\alpha = 0.20$:** $\nu_{0.20} = (0.21,\; 0.69,\; 0.05,\; 0.05)$, giving $\max_s \frac{d^{\pi^*}(s)}{\nu_{0.20}(s)} = \max(0.952,\; 0.232,\; 12.80,\; 0) = 12.80$. With $C_{\nu_{0.20}} = 12.80$, the bound becomes $40\sqrt{12.80}(0.05) = 2\sqrt{12.80} \approx 7.155$.
   - **$\alpha = 0.50$:** $\nu_{0.50} = (0.225,\; 0.525,\; 0.125,\; 0.125)$, giving $\max_s \frac{d^{\pi^*}(s)}{\nu_{0.50}(s)} = \max(0.889,\; 0.305,\; 5.12,\; 0) = 5.12$. With $C_{\nu_{0.50}} = 5.12$, the bound tightens by $36.75\%$ to $40\sqrt{5.12}(0.05) = 2\sqrt{5.12} \approx 4.525$.
2. **Geometric Roll-out Variance & $20\text{ Hz}$ Bus Time:**
   With $\gamma = 0.80$, each geometric-termination roll-out lasts $\mathbb{E}[L+1] = \frac{1}{1-\gamma} = 5\text{ steps} = 0.25\text{ s}$ at $20\text{ Hz}$. Around a constant reward $r_h = 0.60$, a single roll-out has mean $\mathbb{E}[y_1] = \frac{0.60}{0.20} = 3.00$ and variance $\operatorname{Var}(y_1) = 0.60^2 \frac{0.80}{0.20^2} = 7.20$ ($\sigma_1 \approx 2.683$). Averaging $M = 16$ roll-outs cuts variance to $\operatorname{Var}(\bar{y}_{16}) = \frac{7.20}{16} = 0.45$ ($\sigma_{16} \approx 0.671$). Across $N = 200$ dataset points, total roll-out steps equal $200 \times 16 \times 5 = 16{,}000\text{ ticks} = 800\text{ s}$ ($13\text{ min } 20\text{ s}$) of $20\text{ Hz}$ servo time—confirming why bulk API roll-outs should run in `gym_hil` simulation rather than wearing physical STS3215 gearboxes.

---

### Example 7 — Runnable PyTorch Implementation (PyTorch MLP API with Mixture Roll-ins vs. On-Policy Chattering on SO-101)

Save and run `so101_pytorch_api.py`. It trains a 3-layer PyTorch MLP $\hat{Q}_\theta(q, a)$ across all 6 SO-101 joints (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`) at $20\text{ Hz}$ ($\Delta q = 0.08\text{ rad/tick}$), using batched geometric roll-ins, $M = 16$ geometric-termination roll-outs, and Adam MSE empirical risk minimization to contrast pure on-policy API ($\alpha = 0.00$) against mixture-sampled API ($\alpha = 0.45$).

```python
import numpy as np
import torch
import torch.nn as nn

JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]
LINK_LENGTHS = {"base_height": 0.115, "upper_arm": 0.116, "forearm": 0.135, "wrist_to_tip": 0.134}
JOINT_LOW = np.array([-1.92, -1.75, -1.69, -1.66, -2.74, 0.00], dtype=np.float32)
JOINT_HIGH = np.array([1.92, 1.75, 1.69, 1.66, 2.74, 1.75], dtype=np.float32)

STEP = 0.08  # 0.08 rad per 20 Hz tick (1.6 rad/s)
ACTIONS = np.array([
    [ 0.0,   0.0,   0.0,   0.0, 0.0, 0.0],  # 0: hold
    [ STEP,  0.0,   0.0,   0.0, 0.0, 0.0],  # 1: +shoulder_pan
    [-STEP,  0.0,   0.0,   0.0, 0.0, 0.0],  # 2: -shoulder_pan
    [ 0.0,  STEP,   0.0,   0.0, 0.0, 0.0],  # 3: +shoulder_lift
    [ 0.0, -STEP,   0.0,   0.0, 0.0, 0.0],  # 4: -shoulder_lift
    [ 0.0,   0.0,  STEP,   0.0, 0.0, 0.0],  # 5: +elbow_flex
    [ 0.0,   0.0, -STEP,   0.0, 0.0, 0.0],  # 6: -elbow_flex
], dtype=np.float32)

Q_INIT = np.array([0.00, 0.40, 1.05, 0.45, 0.0, 1.20], dtype=np.float32)
Q_GOAL = np.array([0.24, 0.64, 0.89, 0.45, 0.0, 1.20], dtype=np.float32)


def so101_fk_batch(q: np.ndarray) -> np.ndarray:
    """Compute 3D end-effector positions (N, 3) in meters from SO-101 joint angles (N, 6)."""
    pan, lift, elbow, wrist_f = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    l1, l2, l3 = LINK_LENGTHS["upper_arm"], LINK_LENGTHS["forearm"], LINK_LENGTHS["wrist_to_tip"]
    t1, t2, t3 = lift, lift + elbow, lift + elbow + wrist_f
    r = l1 * np.sin(t1) + l2 * np.sin(t2) + l3 * np.sin(t3)
    z = LINK_LENGTHS["base_height"] + l1 * np.cos(t1) + l2 * np.cos(t2) + l3 * np.cos(t3)
    return np.stack([r * np.cos(pan), r * np.sin(pan), z], axis=1).astype(np.float32)


TARGET_EE = so101_fk_batch(Q_GOAL[None, :])[0]


def step_so101_batch(q: np.ndarray, action_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Advance batch of SO-101 states at 20 Hz with joint bounds and 1.5 cm table floor."""
    next_q = np.clip(q + ACTIONS[action_idx], JOINT_LOW, JOINT_HIGH)
    table_hit = so101_fk_batch(next_q)[:, 2] < 0.015
    next_q[table_hit, 1:4] = q[table_hit, 1:4]
    j_err = np.linalg.norm(next_q[:, :3] - Q_GOAL[:3], axis=1)
    rewards = np.clip(np.exp(-4.0 * j_err) - 0.3 * table_hit, 0.0, 1.0).astype(np.float32)
    return next_q, rewards


class SO101QNetwork(nn.Module):
    """MLP Q-function mapping centered 6-DOF SO-101 joints to Q(q, a)."""

    def __init__(self, n_actions: int, q_ref: np.ndarray):
        super().__init__()
        self.register_buffer("q_ref", torch.from_numpy(q_ref).float())
        self.net = nn.Sequential(
            nn.Linear(6, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, n_actions),
        )

    def forward(self, q_tensor: torch.Tensor) -> torch.Tensor:
        return self.net((q_tensor - self.q_ref) / 0.4)


@torch.inference_mode()
def greedy_actions_batch(model: SO101QNetwork, q: np.ndarray) -> np.ndarray:
    return torch.argmax(model(torch.from_numpy(q).float()), dim=1).numpy()


def collect_api_dataset(model: SO101QNetwork, gamma: float, n_samples: int,
                        alpha_mix: float, rng: np.random.Generator,
                        random_pi: bool, m_rollouts: int = 16):
    """Batched L07 mixture roll-in + geometric-termination roll-out data generation."""
    is_mix = rng.random(n_samples) < alpha_mix
    S = np.repeat(Q_INIT[None, :], n_samples, axis=0)
    n_mix = int(np.sum(is_mix))
    S[is_mix, :3] = rng.uniform([-0.08, 0.30, 0.75], [0.34, 0.76, 1.15], size=(n_mix, 3)).astype(np.float32)

    on_idx = np.where(~is_mix)[0]
    S[on_idx, :3] += rng.normal(0.0, 0.02, size=(len(on_idx), 3)).astype(np.float32)
    S = np.clip(S, JOINT_LOW, JOINT_HIGH)
    h_in = rng.geometric(1.0 - gamma, size=len(on_idx)) - 1
    max_h = int(h_in.max()) if len(on_idx) > 0 else 0
    for step in range(max_h):
        active = on_idx[h_in > step]
        a_in = rng.integers(len(ACTIONS), size=len(active)) if random_pi else greedy_actions_batch(model, S[active])
        S[active], _ = step_so101_batch(S[active], a_in)

    A = rng.integers(len(ACTIONS), size=n_samples)
    q_roll = np.repeat(S, m_rollouts, axis=0)
    a_roll = np.repeat(A, m_rollouts)
    alive = np.ones(n_samples * m_rollouts, dtype=bool)
    totals = np.zeros(n_samples * m_rollouts, dtype=np.float32)

    while np.any(alive):
        idx = np.where(alive)[0]
        q_next, r = step_so101_batch(q_roll[idx], a_roll[idx])
        q_roll[idx] = q_next
        totals[idx] += r
        stop = rng.random(len(idx)) < (1.0 - gamma)
        alive[idx[stop]] = False
        cont = idx[~stop]
        if len(cont) > 0:
            a_roll[cont] = rng.integers(len(ACTIONS), size=len(cont)) if random_pi else greedy_actions_batch(model, q_roll[cont])

    Y = totals.reshape(n_samples, m_rollouts).mean(axis=1)
    return torch.from_numpy(S).float(), torch.from_numpy(A), torch.from_numpy(Y).float()


def fit_q_erm(S: torch.Tensor, A: torch.Tensor, Y: torch.Tensor,
              epochs: int = 400, lr: float = 5e-3) -> SO101QNetwork:
    """Least-squares Empirical Risk Minimization over the MLP function class."""
    model = SO101QNetwork(len(ACTIONS), Q_INIT)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    idx = torch.arange(len(S))
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(S)[idx, A], Y)
        loss.backward()
        opt.step()
    return model


def evaluate_so101(model: SO101QNetwork, gamma: float, episodes: int = 10) -> tuple[float, float]:
    rng = np.random.default_rng(123)
    q = np.repeat(Q_INIT[None, :], episodes, axis=0)
    q[:, :3] += rng.normal(0.0, 0.02, size=(episodes, 3)).astype(np.float32)
    q = np.clip(q, JOINT_LOW, JOINT_HIGH)
    G, disc = np.zeros(episodes, dtype=np.float32), 1.0
    for _ in range(25):
        q, r = step_so101_batch(q, greedy_actions_batch(model, q))
        G += disc * r
        disc *= gamma
    errs = np.linalg.norm(so101_fk_batch(q) - TARGET_EE[None, :], axis=1)
    return float(np.mean(G)), float(np.mean(errs))


def run_pytorch_api(alpha_mix: float, n_iters: int = 6, n_samples: int = 1200,
                    gamma: float = 0.84, seed: int = 7):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SO101QNetwork(len(ACTIONS), Q_INIT)
    for t in range(n_iters):
        S, A, Y = collect_api_dataset(model, gamma, n_samples, alpha_mix, rng, random_pi=(t == 0))
        model = fit_q_erm(S, A, Y)
        ret, err = evaluate_so101(model, gamma)
        print(f"  iter {t + 1}: return={ret:.3f}, final_ee_err={err * 100:.2f} cm")
    return model


if __name__ == "__main__":
    print(f"Initial EE err: {np.linalg.norm(so101_fk_batch(Q_INIT[None, :])[0] - TARGET_EE) * 100:.2f} cm")
    print(f"Active joints: {', '.join(JOINT_NAMES[:3])} | Held: {', '.join(JOINT_NAMES[3:])}")
    for alpha in (0.0, 0.45):
        print(f"PyTorch MLP API (alpha={alpha:.2f}):")
        final_model = run_pytorch_api(alpha_mix=alpha)
    q_sample = Q_INIT[None, :].copy()
    for _ in range(25):
        q_sample, _ = step_so101_batch(q_sample, greedy_actions_batch(final_model, q_sample))
    print("Final mixture-API joint angles (rad):")
    for name, val in zip(JOINT_NAMES, q_sample[0]):
        print(f"  {name:14s}: {val:+.3f} rad")
```

**Observed Output (`python so101_pytorch_api.py`):**
```text
Initial EE err: 8.59 cm
Active joints: shoulder_pan, shoulder_lift, elbow_flex | Held: wrist_flex, wrist_roll, gripper
PyTorch MLP API (alpha=0.00):
  iter 1: return=2.298, final_ee_err=6.15 cm
  iter 2: return=1.680, final_ee_err=47.71 cm
  iter 3: return=1.753, final_ee_err=14.71 cm
  iter 4: return=1.742, final_ee_err=42.70 cm
  iter 5: return=1.543, final_ee_err=41.20 cm
  iter 6: return=1.349, final_ee_err=47.31 cm
PyTorch MLP API (alpha=0.45):
  iter 1: return=3.092, final_ee_err=3.18 cm
  iter 2: return=3.139, final_ee_err=2.64 cm
  iter 3: return=2.078, final_ee_err=6.41 cm
  iter 4: return=1.984, final_ee_err=7.29 cm
  iter 5: return=2.935, final_ee_err=2.20 cm
  iter 6: return=3.023, final_ee_err=2.68 cm
Final mixture-API joint angles (rad):
  shoulder_pan  : +0.240 rad
  shoulder_lift : +0.640 rad
  elbow_flex    : +0.970 rad
  wrist_flex    : +0.450 rad
  wrist_roll    : +0.000 rad
  gripper       : +1.200 rad
```
Without exploratory mixture coverage ($\alpha = 0.00$), the MLP extrapolates violently outside $d^{\pi_k}$, swinging between $6.15\text{ cm}$ and $47.71\text{ cm}$ end-effector error. With mixture roll-ins ($\alpha = 0.45$), `shoulder_pan` ($+0.240\text{ rad}$) and `shoulder_lift` ($+0.640\text{ rad}$) lock onto `Q_GOAL` and `elbow_flex` ($+0.970\text{ rad}$) finishes within one discrete tick ($0.08\text{ rad}$) of target ($2.20\text{–}2.68\text{ cm}$ EE error).

---

## 4. SO-101 Hardware Safety & Practical Tips

- **Chattering Destroys Servo Gearboxes:** Policy oscillation between $\pi_k$ and $\pi_{k+1}$ often manifests on hardware as rapid back-and-forth reversals on `shoulder_pan` and `shoulder_lift`. This spikes **Feetech STS3215** current draw and heats motors past $60^\circ\text{C}$ within minutes—always validate convergence in `SO101SimEnv` or `gym_hil` first, and stop immediately if oscillation appears.
- **Safe Exploratory Mixtures on Hardware:** Never execute unconstrained uniform joint sampling on a physical 12V `so101_follower`. Instead, generate the $\alpha$-exploratory component from bounded local perturbations around `so101_leader` demonstrations, keeping per-step increments clamped to $|\Delta q_i| \le 0.05\text{ rad}$ at $20\text{ Hz}$.
- **Enforce Workspace & Table Clearance Inside Roll-outs:** Geometric roll-outs can wander across iterations; keep the $z_{\text{ee}} \ge 0.015\text{ m}$ tabletop floor and $r \le 0.46\text{ m}$ reach gate active at every step of both roll-in and roll-out.
- **Keep Monte Carlo Horizons Practical on Real Servos:** Long geometric roll-outs ($1/(1-\gamma)$ steps) wear hardware; collect most policy-evaluation roll-outs in `gym_hil` simulation, and reserve physical roll-outs for fine-tuning with a 12V E-stop switch in hand.

---

## 5. Hands-On Exercises

**Exercise 1 (Discounted Visitation Distribution).** Prove that $d_{s_0}^\pi(s,a) = (1-\gamma)\sum_{h=0}^\infty \gamma^h \mathbb{P}_h^\pi(s,a; s_0)$ is a valid probability distribution over $\mathcal{S} \times \mathcal{A}$ for any $\gamma \in [0, 1)$.

<details><summary>Solution</summary>

First, since $\gamma \ge 0$, $(1-\gamma) > 0$, and $\mathbb{P}_h^\pi(s,a; s_0) \ge 0$, every entry satisfies $d_{s_0}^\pi(s,a) \ge 0$. Second, summing over all $(s,a) \in \mathcal{S} \times \mathcal{A}$ (justified by Tonelli's theorem for non-negative terms):
$$\sum_{s,a} d_{s_0}^\pi(s,a) = (1-\gamma) \sum_{h=0}^\infty \gamma^h \underbrace{\sum_{s,a} \mathbb{P}_h^\pi(s,a; s_0)}_{=\,1} = (1-\gamma)\frac{1}{1-\gamma} = 1.$$
Hence $d_{s_0}^\pi$ is an infinite geometric mixture of probability distributions and sums to $1$.

</details>

**Exercise 2 (Unbiased Geometric-Termination Roll-out).** Suppose an SO-101 reaching policy achieves deterministic rewards $r_h = 0.5$ at every step, and you use $\gamma = 0.75$. Compute the true $Q^\pi(s,a)$ and verify analytically that the geometric-termination roll-out $y = \sum_{h=0}^L r_h$ (where stopping probability is $1 - \gamma = 0.25$ at each step) has $\mathbb{E}[y] = Q^\pi(s,a)$, and find its standard deviation $\sigma(y)$.

<details><summary>Solution</summary>

The true discounted return is $Q^\pi(s,a) = \sum_{h=0}^\infty 0.75^h (0.5) = \frac{0.5}{1 - 0.75} = 2.0$.
In the geometric-termination roll-out, the number of *surviving* steps $L \in \{0, 1, 2, \dots\}$ follows $\mathbb{P}(L = k) = 0.75^k (0.25)$, so $N_{\text{steps}} = L + 1$ has mean $\frac{1}{0.25} = 4$ and variance $\frac{0.75}{0.25^2} = 12$. Thus:
$$\mathbb{E}[y] = 0.5\,\mathbb{E}[L+1] = 0.5 \times 4 = 2.0 = Q^\pi(s,a), \qquad \sigma(y) = 0.5\sqrt{12} \approx 1.732.$$
Notice how large $\sigma(y) \approx 1.732$ is relative to a single step's reward ($0.5$), explaining why averaging $M$ roll-outs (or bootstrapping in Module 08) is critical.

</details>

**Exercise 3 (Covariate Shift Error Bound Failure).** In Example 2 Part B, suppose you keep the pure on-policy linear fit $\hat{Q}^{\pi_0}(x) = 2.70 - 4.0x$ trained on $d^{\pi_0}$ (which places probability $0.5$ on $x_1 = 0.40$ and $0.5$ on $x_2 = 0.30$). If $\pi_1$ shifts visitation to $d^{\pi_1}$ putting probability $0.2$ on $x_2 = 0.30$ and $0.8$ on $x_3 = -0.20$ (true $Q^{\pi_0}(-0.20) = 1.40$), compute $\mathbb{E}_{x \sim d^{\pi_0}}[(\hat{Q}-Q)^2]$ vs. $\mathbb{E}_{x \sim d^{\pi_1}}[(\hat{Q}-Q)^2]$.

<details><summary>Solution</summary>

Under $d^{\pi_0}$, both $x_1$ and $x_2$ are fit exactly ($\hat{Q}(0.40)=1.10$, $\hat{Q}(0.30)=1.50$), so:
$$\mathbb{E}_{x \sim d^{\pi_0}}\!\left[(\hat{Q}(x) - Q(x))^2\right] = 0.5(0)^2 + 0.5(0)^2 = 0.$$
Under $d^{\pi_1}$, $\hat{Q}(-0.20) = 2.70 - 4.0(-0.20) = 3.50$ vs. true $1.40$, giving:
$$\mathbb{E}_{x \sim d^{\pi_1}}\!\left[(\hat{Q}(x) - Q(x))^2\right] = 0.2(0)^2 + 0.8(3.50 - 1.40)^2 = 0.8 \times 4.41 = 3.528.$$
Even zero training MSE under $d^{\pi_0}$ produces massive test MSE under $d^{\pi_1}$.

</details>

**Exercise 4 (Tuning the Mixture Parameter $\alpha$ in Python).** In Example 3 (`so101_api.py`), test $\alpha \in \{0.0, 0.15, 0.45, 0.85\}$ with `seed=42`. Explain what happens when $\alpha$ is too small ($\alpha = 0.0$) versus too large ($\alpha = 0.85$).

<details><summary>Solution</summary>

When $\alpha = 0.0$, the arm has zero coverage outside its current trajectory, causing distribution mismatch and oscillatory errors ($7.5\text{–}19.5\text{ cm}$). Increasing to $\alpha = 0.15\text{–}0.45$ populates all workspace RBF centers so API stabilizes at $2.5\text{–}3.5\text{ cm}$. However, if $\alpha = 0.85$ is too large, $85\%$ of samples come from random exploratory states rather than states actually visited by $\pi_t$, diluting accuracy along the optimal trajectory (and degrading performance on the evaluation distribution $d^{\pi_t}$).

</details>

---

## 6. Key Takeaways

- **State Visitation Probability** $d_{s_0}^\pi(s,a) = (1-\gamma)\sum_{h=0}^\infty \gamma^h \mathbb{P}_h^\pi(s,a; s_0)$ expresses discounted occupancy as a geometric mixture over time steps, enabling unbiased sampling via a $\text{Geom}(1-\gamma)$ roll-in.
- **Approximate Policy Iteration (API)** generalizes across large/continuous states using $\hat{Q}^{\pi_t} \in \mathcal{F}$, and by fitting $Q$ directly via **two-step geometric roll-outs + least-squares ERM**, it completely removes the need to know the MDP dynamics $T$.
- **Covariate Shift Breaks Monotonicity:** Because $\pi_{k+1}$ shifts the visitation distribution from $d^{\pi_k}$ to $d^{\pi_{k+1}}$, least-squares generalization under $d^{\pi_k}$ does not protect against large errors under $d^{\pi_{k+1}}$, causing **policy oscillation / chattering**.
- **Mixture Sampling Stabilizes API:** Rolling in from a mixture $(1-\alpha) d^{\pi_k} + \alpha \nu_{\text{exp}}$ maintains workspace coverage across iterations—the core principle behind mixing teleoperation demonstrations with online rollouts in LeRobot HIL-SERL.

---

[← Previous: Module 06](06-lqr-ilqr-mpc.md) · [Course Home](../index.md) · [Next: Module 08 →](08-q-learning-sarsa.md)
