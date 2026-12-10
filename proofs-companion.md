# Proofs & Derivations Companion

[← Back to Course Home](index.md) · [SO-101 Guide](so101-guide.md) · [Prompts & Offloading](prompts-and-offloading.md)

This companion provides complete, self-contained, step-by-step derivations for the eight foundational theorems of the **RL 2026–27** course, using consistent notation and grounded in **Hugging Face LeRobot SO-101** robotic arm control (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`).

| # | Theorem / Derivation | Course Module |
| :-: | :--- | :--- |
| 1 | Hoeffding's Inequality → UCB1 $O(\sqrt{KT\ln T})$ Regret Bound | [Module 01](modules/01-bandits-regret.md) |
| 2 | Contraction Mapping & Banach Fixed-Point Convergence of $\mathcal{B}$ | [Module 04](modules/04-value-iteration.md) |
| 3 | Performance Difference Lemma (PDL) | [Module 05](modules/05-policy-iteration.md) |
| 4 | Inductive Riccati Equations for Finite-Horizon LQR | [Module 06](modules/06-lqr-ilqr-mpc.md) |
| 5 | Forward-View / Backward-View Equivalence of $\text{TD}(\lambda)$ | [Module 09](modules/09-n-step-bootstrapping.md) |
| 6 | Simulation Lemma for Model-Based RL | [Module 12](modules/12-model-based-rl.md) |
| 7 | Policy Gradient Theorem & Baseline Unbiasedness | [Modules 13](modules/13-policy-search.md)–[14](modules/14-reinforce-actor-critic.md) |
| 8 | TRPO Monotonic Improvement & DPO Bradley–Terry Closed-Form Optimum | [Modules 15](modules/15-trust-region-ppo.md)–[16](modules/16-imitation-irl.md) |

---

## 1. Hoeffding's Inequality → UCB1 $O(\sqrt{KT \ln T})$ Regret Bound

**Reference:** [Module 01 — Exploration: Bandits & Regret](modules/01-bandits-regret.md)

### Assumptions
1. $K$ arms (grasp presets) with unknown expected rewards $\mu_1, \dots, \mu_K \in [0, 1]$, and $\mu^\star = \max_k \mu_k$.
2. Rewards from pulling arm $k$ are i.i.d. bounded random variables $X_{k,1}, X_{k,2}, \dots \in [0, 1]$ with $\mathbb{E}[X_{k,n}] = \mu_k$.
3. Horizon $T \ge K \ge 1$. Pseudo-regret is $R_T = \sum_{t=1}^T (\mu^\star - \mu_{I_t})$.

### Step 1 — Hoeffding's Inequality
For i.i.d. $X_1, \dots, X_n \in [0, 1]$ with mean $\mu$ and empirical average $\bar{X}_n = \frac{1}{n}\sum_{i=1}^n X_i$:
1. **Hoeffding's Lemma:** For any centered bounded variable $Y \in [a, b]$ ($\mathbb{E}[Y]=0$) and $\lambda \in \mathbb{R}$, $\mathbb{E}[e^{\lambda Y}] \le \exp\!\left(\frac{\lambda^2 (b-a)^2}{8}\right)$.
2. **Chernoff bound:** For any $\lambda > 0$ and $\varepsilon > 0$,
   $$\Pr(\bar{X}_n - \mu \ge \varepsilon) = \Pr\!\left(e^{\lambda \sum_{i=1}^n (X_i - \mu)} \ge e^{\lambda n \varepsilon}\right) \le e^{-\lambda n \varepsilon} \prod_{i=1}^n \mathbb{E}\!\left[e^{\lambda(X_i - \mu)}\right] \le \exp\!\left(-\lambda n \varepsilon + \frac{n \lambda^2}{8}\right).$$
3. **Optimize $\lambda$:** Minimizing $-\lambda n \varepsilon + \frac{n\lambda^2}{8}$ gives $\lambda = 4\varepsilon$, yielding $\Pr(\bar{X}_n - \mu \ge \varepsilon) \le e^{-2n\varepsilon^2}$, and by symmetry:
   $$\Pr\!\left(|\bar{X}_n - \mu| \ge \varepsilon\right) \le 2e^{-2n\varepsilon^2}.$$
Setting $2e^{-2n\varepsilon^2} = \delta'$, with probability at least $1 - \delta'$ we have $|\bar{X}_n - \mu| \le \sqrt{\frac{\ln(2/\delta')}{2n}}$.

### Step 2 — Good Event Across All Arms and Pull Counts
Define the confidence radius $b_t(k) = \sqrt{\frac{\ln(2KT/\delta)}{2 N_t(k)}}$ after pulling each arm once ($t > K$), where $N_t(k)$ is the number of pulls of arm $k$ before round $t$, and UCB1 selects $I_t = \arg\max_k \big(\hat{\mu}_t(k) + b_t(k)\big)$.

Apply Hoeffding's inequality with $\delta' = \frac{\delta}{KT}$ for every arm $k \in \{1,\dots,K\}$ and every possible sample count $n \in \{1,\dots,T\}$ (via the reward-tape model). By a union bound over all $KT$ pairs, the "good event"
$$\mathcal{E} = \left\{ \forall t \in \{K+1,\dots,T\},\;\forall k \in \{1,\dots,K\}:\; |\hat{\mu}_t(k) - \mu_k| \le b_t(k) \right\}$$
holds with probability $\Pr(\mathcal{E}) \ge 1 - \delta$.

### Step 3 — Per-Step Regret Under Optimism
On event $\mathcal{E}$, let $k^\star$ be an optimal arm ($\mu_{k^\star} = \mu^\star$). For any round $t > K$:
$$\mu^\star \le \hat{\mu}_t(k^\star) + b_t(k^\star) = \mathrm{UCB}_t(k^\star) \le \mathrm{UCB}_t(I_t) = \hat{\mu}_t(I_t) + b_t(I_t) \le \mu_{I_t} + 2b_t(I_t).$$
Rearranging gives the instantaneous regret bound:
$$\Delta_{I_t} := \mu^\star - \mu_{I_t} \le 2b_t(I_t) = \sqrt{\frac{2\ln(2KT/\delta)}{N_t(I_t)}}.$$

### Step 4 — Grouping by Arm & Cauchy–Schwarz
The first $K$ initialization pulls incur regret at most $K$. Grouping the remaining pulls by which arm $k$ was pulled (as $n = N_t(k)$ runs from $1$ to $N_T(k)-1$):
$$R_T \le K + \sum_{k=1}^K \sum_{n=1}^{N_T(k)-1} \sqrt{\frac{2\ln(2KT/\delta)}{n}} \le K + \sqrt{2\ln(2KT/\delta)} \sum_{k=1}^K 2\sqrt{N_T(k)},$$
using $\sum_{n=1}^{m} n^{-1/2} \le \int_0^m x^{-1/2}\,dx = 2\sqrt{m}$. Since $\sum_{k=1}^K N_T(k) = T$, **Cauchy–Schwarz** gives $\sum_{k=1}^K \sqrt{N_T(k)} \le \sqrt{K \sum_{k=1}^K N_T(k)} = \sqrt{KT}$. Thus, with probability $\ge 1-\delta$:
$$R_T \le K + 2\sqrt{2KT\ln\!\left(\frac{2KT}{\delta}\right)}.$$
Choosing $\delta = 1/T$ (since off $\mathcal{E}$ regret is at most $T$, adding $\delta T = 1$) gives $\mathbb{E}[R_T] = O\big(\sqrt{KT \ln T}\big)$.

> **Exact Algebraic Trick:** Using **optimism** ($\mathrm{UCB}_t(k^\star) \le \mathrm{UCB}_t(I_t)$) replaces the unknown $\mu^\star$ with the upper confidence bound of the arm *actually pulled* ($I_t$), bounding $\Delta_{I_t}$ purely by $2b_t(I_t)$, then grouping by arm so $\sum_{n} n^{-1/2} \le 2\sqrt{N_T(k)}$ and Cauchy–Schwarz turn $\sum_k \sqrt{N_T(k)}$ into $\sqrt{KT}$.

> **SO-101 Intuition:** Each `gripper` force preset has an "uncertainty bonus" shrinking at $1/\sqrt{N_t(k)}$; the arm only risks trying a suboptimal torque while its bonus can plausibly beat the best grasp, so wasted slip/crush attempts grow sublinearly as $\sqrt{KT\ln T}$.

---

## 2. Contraction Mapping & Banach Fixed-Point Convergence of $\mathcal{B}$

**Reference:** [Module 04 — Value Iteration & Contraction Operators](modules/04-value-iteration.md)

### Assumptions
1. Finite MDP $(\mathcal{S}, \mathcal{A}, P, r, \gamma)$ with bounded rewards $r(s,a) \in \mathbb{R}$ and discount factor $\gamma \in [0, 1)$.
2. Value functions live in the normed vector space $(\mathbb{R}^{|\mathcal{S}|}, \|\cdot\|_\infty)$, which is **complete** (Banach space).
3. Bellman Optimality Operator $\mathcal{B}: \mathbb{R}^{|\mathcal{S}|} \to \mathbb{R}^{|\mathcal{S}|}$ is defined by:
   $$(\mathcal{B}V)(s) := \max_{a \in \mathcal{A}} \left[ r(s,a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s,a)\, V(s') \right].$$

### Step 1 — Proof that $\mathcal{B}$ is a $\gamma$-Contraction in $\|\cdot\|_\infty$
Let $U, V \in \mathbb{R}^{|\mathcal{S}|}$ and fix any state $s \in \mathcal{S}$. Using the elementary identity $|\max_a f(a) - \max_a g(a)| \le \max_a |f(a) - g(a)|$:
$$\begin{aligned}
|(\mathcal{B}U)(s) - (\mathcal{B}V)(s)| &= \left| \max_{a} \Big(r(s,a) + \gamma \sum_{s'} P(s'\mid s,a) U(s')\Big) - \max_{a} \Big(r(s,a) + \gamma \sum_{s'} P(s'\mid s,a) V(s')\Big) \right| \\
&\le \max_{a \in \mathcal{A}} \gamma \left| \sum_{s' \in \mathcal{S}} P(s'\mid s,a)\,\big(U(s') - V(s')\big) \right| \\
&\le \max_{a \in \mathcal{A}} \gamma \sum_{s' \in \mathcal{S}} P(s'\mid s,a)\, \|U - V\|_\infty = \gamma \|U - V\|_\infty,
\end{aligned}$$
because $P(\cdot \mid s,a)$ is a probability distribution ($\sum_{s'} P(s'\mid s,a) = 1$, $P \ge 0$). Taking $\max_{s \in \mathcal{S}}$ on the left yields:
$$\|\mathcal{B}U - \mathcal{B}V\|_\infty \le \gamma \|U - V\|_\infty.$$
(The exact same steps without $\max_a$ prove that $\mathcal{B}^\pi$ is also a $\gamma$-contraction.)

### Step 2 — Banach Fixed-Point Convergence ($V_k = \mathcal{B}^k V_0$)
1. **Cauchy sequence:** By induction, $\|V_{k+1} - V_k\|_\infty \le \gamma^k \|V_1 - V_0\|_\infty$. For any $m > k$, the triangle inequality gives:
   $$\|V_m - V_k\|_\infty \le \sum_{j=k}^{m-1} \|V_{j+1} - V_j\|_\infty \le \sum_{j=k}^{\infty} \gamma^j \|V_1 - V_0\|_\infty = \frac{\gamma^k}{1-\gamma}\|V_1 - V_0\|_\infty \xrightarrow{k\to\infty} 0.$$
2. **Existence & Fixed Point:** Because $(\mathbb{R}^{|\mathcal{S}|}, \|\cdot\|_\infty)$ is complete, $V_k \to V^\star$ for some $V^\star$. Since $\mathcal{B}$ is $\gamma$-Lipschitz (hence continuous), $\mathcal{B}V^\star = \mathcal{B}(\lim_k V_k) = \lim_k \mathcal{B}V_k = \lim_k V_{k+1} = V^\star$.
3. **Uniqueness:** If $U = \mathcal{B}U$ and $V = \mathcal{B}V$, then $\|U - V\|_\infty = \|\mathcal{B}U - \mathcal{B}V\|_\infty \le \gamma\|U - V\|_\infty$. Since $\gamma < 1$, $\|U - V\|_\infty = 0 \implies U = V$.
4. **Geometric Rate:** $\|V_k - V^\star\|_\infty = \|\mathcal{B}V_{k-1} - \mathcal{B}V^\star\|_\infty \le \gamma\|V_{k-1} - V^\star\|_\infty \le \gamma^k \|V_0 - V^\star\|_\infty$.

> **Exact Algebraic Trick:** Applying $|\max_a f(a) - \max_a g(a)| \le \max_a |f(a) - g(a)|$ eliminates the nonlinear $\max$, cancels the reward $r(s,a)$, and leaves a convex combination $\sum_{s'} P(s'|s,a)(\cdot)$ whose $\ell_\infty$ norm never exceeds $1$.

> **SO-101 Intuition:** Every Value Iteration sweep over the discretized (`shoulder_pan`, `shoulder_lift`, `elbow_flex`) workspace shrinks the worst-case value error by $\gamma$, guaranteeing convergence to one unique optimal cost-to-go map regardless of initialization.

---

## 3. Performance Difference Lemma (PDL)

**Reference:** [Module 05 — Policy Iteration & Linear Programming](modules/05-policy-iteration.md)

### Assumptions
1. Discounted MDP $(\mathcal{S}, \mathcal{A}, P, r, \gamma)$ with bounded rewards and $\gamma \in [0, 1)$.
2. Two arbitrary stationary policies $\pi$ (baseline/old) and $\pi'$ (new).
3. Discounted state visitation distribution starting from $s_0$ under $\pi'$:
   $$d^{\pi'}_{s_0}(s) := (1-\gamma) \sum_{t=0}^\infty \gamma^t \Pr{}^{\pi'}(s_t = s \mid s_0).$$

### Statement
$$V^{\pi'}(s_0) - V^\pi(s_0) = \frac{1}{1-\gamma}\, \mathbb{E}_{s \sim d^{\pi'}_{s_0}}\, \mathbb{E}_{a \sim \pi'(\cdot \mid s)}\big[A^\pi(s, a)\big],$$
where $A^\pi(s,a) = Q^\pi(s,a) - V^\pi(s)$ is the advantage function of $\pi$.

### Step-by-Step Proof
1. **Expand $V^{\pi'}(s_0)$ one step** using $\pi'$:
   $$V^{\pi'}(s_0) - V^\pi(s_0) = \mathbb{E}_{a_0 \sim \pi'(\cdot|s_0),\, s_1 \sim P(\cdot|s_0,a_0)} \big[ r(s_0, a_0) + \gamma V^{\pi'}(s_1) \big] - V^\pi(s_0).$$
2. **Add and subtract $\gamma V^\pi(s_1)$** inside the expectation:
   $$\begin{aligned}
   V^{\pi'}(s_0) - V^\pi(s_0) &= \mathbb{E}_{a_0 \sim \pi',\, s_1 \sim P}\Big[\underbrace{r(s_0,a_0) + \gamma V^\pi(s_1)}_{Q^\pi(s_0,a_0)\text{ in expectation}} - V^\pi(s_0)\Big] + \gamma\,\mathbb{E}_{a_0 \sim \pi',\, s_1 \sim P}\big[V^{\pi'}(s_1) - V^\pi(s_1)\big] \\
   &= \mathbb{E}_{a_0 \sim \pi'(\cdot|s_0)}\big[A^\pi(s_0, a_0)\big] + \gamma\,\mathbb{E}_{s_1 \sim P^{\pi'}(\cdot|s_0)}\big[V^{\pi'}(s_1) - V^\pi(s_1)\big].
   \end{aligned}$$
3. **Unroll recursively** along trajectories $(s_0, a_0, s_1, a_1, \dots)$ generated by $\pi'$:
   $$V^{\pi'}(s_0) - V^\pi(s_0) = \sum_{t=0}^{H-1} \gamma^t\, \mathbb{E}_{s_t \sim \Pr^{\pi'}(\cdot|s_0),\, a_t \sim \pi'(\cdot|s_t)}\big[A^\pi(s_t, a_t)\big] + \gamma^H\, \mathbb{E}_{s_H}\big[V^{\pi'}(s_H) - V^\pi(s_H)\big].$$
4. **Take $H \to \infty$:** Since $V^\pi, V^{\pi'}$ are bounded by $\frac{r_{\max}}{1-\gamma}$, the remainder $\gamma^H \mathbb{E}[V^{\pi'}(s_H) - V^\pi(s_H)] \to 0$.
5. **Convert to $d^{\pi'}_{s_0}$:** Using $\sum_{t=0}^\infty \gamma^t \Pr^{\pi'}(s_t = s \mid s_0) = \frac{1}{1-\gamma} d^{\pi'}_{s_0}(s)$, we obtain:
   $$V^{\pi'}(s_0) - V^\pi(s_0) = \frac{1}{1-\gamma}\, \mathbb{E}_{s \sim d^{\pi'}_{s_0}}\, \mathbb{E}_{a \sim \pi'(\cdot \mid s)}\big[A^\pi(s, a)\big]. \qquad \blacksquare$$

> **Exact Algebraic Trick:** Telescoping by adding and subtracting $\gamma V^\pi(s_{t+1})$ at every step converts $r(s_t,a_t) + \gamma V^\pi(s_{t+1}) - V^\pi(s_t)$ into $A^\pi(s_t,a_t)$ while keeping the trajectory distribution anchored to $\pi'$.

> **SO-101 Intuition:** A new reaching policy $\pi'$ outperforms the old policy $\pi$ if and only if its actions have positive average advantage $A^\pi$ on the *new* joint poses $d^{\pi'}$ it visits—explaining both Policy Iteration's monotonic improvement and why distribution shift breaks approximate critics.

---

## 4. Inductive Riccati Equations for Finite-Horizon LQR

**Reference:** [Module 06 — LQR, iLQR & Model Predictive Control](modules/06-lqr-ilqr-mpc.md)

### Assumptions (L06 Notation)
1. Finite horizon $h = 0, 1, \dots, H$ with deterministic linear dynamics $x_{h+1} = F_x x_h + F_u u_h$, where $x_h \in \mathbb{R}^d$ and $u_h \in \mathbb{R}^m$.
2. Quadratic **cost** (to minimize): $c_h(x_h, u_h) = x_h^\top C_x x_h + u_h^\top C_u u_h$ for $h < H$, and terminal cost $c_H(x_H) = x_H^\top C_x x_H$, with symmetric $C_x \succeq 0$ and symmetric positive definite $C_u \succ 0$.
3. Optimal cost-to-go $V_h^\star(x) = \min_{u_h,\dots,u_{H-1}} \left[x_H^\top C_x x_H + \sum_{t=h}^{H-1} (x_t^\top C_x x_t + u_t^\top C_u u_t)\right]$.

### Step 1 — Base Case ($h = H$)
At the final step $H$, no control is applied, so:
$$V_H^\star(x_H) = x_H^\top P_H x_H, \qquad \text{with } P_H := C_x = P_H^\top \succeq 0.$$

### Step 2 — Inductive Hypothesis & Bellman Backup
Assume $V_{h+1}^\star(x) = x^\top P_{h+1} x$ for some symmetric $P_{h+1} \succeq 0$. By the finite-horizon Bellman optimality equation:
$$Q_h^\star(x, u) = x^\top C_x x + u^\top C_u u + (F_x x + F_u u)^\top P_{h+1} (F_x x + F_u u).$$
Expanding and grouping terms in $x$ and $u$ (using $P_{h+1} = P_{h+1}^\top$):
$$Q_h^\star(x, u) = x^\top (C_x + F_x^\top P_{h+1} F_x) x + 2 u^\top (F_u^\top P_{h+1} F_x) x + u^\top \underbrace{(C_u + F_u^\top P_{h+1} F_u)}_{=: M_h} u.$$
Because $C_u \succ 0$ and $F_u^\top P_{h+1} F_u \succeq 0$, we have $M_h \succ 0$ (strictly convex in $u$ and invertible).

### Step 3 — Optimal Control Gain $K_h$
Setting $\nabla_u Q_h^\star(x, u) = 0$:
$$2 M_h u + 2 F_u^\top P_{h+1} F_x x = 0 \implies u_h^\star(x) = K_h x, \qquad K_h := -\big(C_u + F_u^\top P_{h+1} F_u\big)^{-1} F_u^\top P_{h+1} F_x.$$

### Step 4 — Completing the Square / Discrete Riccati Recursion
Substituting $u = K_h x$ back into $Q_h^\star(x, u)$ (note $K_h^\top M_h K_h = F_x^\top P_{h+1} F_u M_h^{-1} F_u^\top P_{h+1} F_x$ and $2(K_h x)^\top F_u^\top P_{h+1} F_x x = -2 x^\top K_h^\top M_h K_h x$):
$$V_h^\star(x) = Q_h^\star(x, K_h x) = x^\top P_h x,$$
where the **Discrete-Time Riccati Equation** is:
$$P_h = C_x + F_x^\top P_{h+1} F_x - F_x^\top P_{h+1} F_u \big(C_u + F_u^\top P_{h+1} F_u\big)^{-1} F_u^\top P_{h+1} F_x.$$
Finally, $P_h$ is symmetric by construction and $x^\top P_h x = \min_u Q_h^\star(x,u) \ge 0$ (sum of PSD forms), so $P_h \succeq 0$, completing the induction. $\blacksquare$

> **Exact Algebraic Trick:** **Quadratic form invariance** (completing the square in $u$): plugging the linear minimizer $u = K_h x$ into a quadratic $Q_h^\star(x,u)$ collapses the cross-term $2u^\top F_u^\top P_{h+1}F_x x$ with $u^\top M_h u$ into $-x^\top K_h^\top M_h K_h x$, preserving $V_h^\star(x) = x^\top P_h x$.

> **SO-101 Intuition:** Around a smooth pick trajectory, the cost-to-go of a 6-DOF joint error $x_h = q_h - q_h^{\text{ref}}$ stays a quadratic bowl $x_h^\top P_h x_h$, so the optimal servo correction $u_h = K_h x_h$ is just one precomputed matrix multiply per 20 Hz tick.

---

## 5. Forward-View / Backward-View Equivalence of $\text{TD}(\lambda)$

**Reference:** [Module 09 — n-Step Bootstrapping & Eligibility Traces](modules/09-n-step-bootstrapping.md)

### Assumptions
1. Episodic MDP with trajectory $s_0, r_0, s_1, \dots, s_{T-1}, r_{T-1}, s_T$ where $s_T$ is terminal and $V(s_T) := 0$.
2. **Offline updating:** the value table $V$ is held fixed throughout the episode, and all increments are summed and applied at termination.
3. Parameter $\lambda \in [0, 1]$, step size $\alpha > 0$, and TD error $\delta_t := r_t + \gamma V(s_{t+1}) - V(s_t)$.

### Definitions
- **$n$-step return:** $G_t^{(n)} = \sum_{i=0}^{n-1} \gamma^i r_{t+i} + \gamma^n V(s_{t+n})$ for $t + n < T$, and $G_t^{(n)} = G_t$ (full MC return) for $t + n \ge T$.
- **$\lambda$-return:** $G_t^\lambda = (1-\lambda)\sum_{n=1}^\infty \lambda^{n-1} G_t^{(n)}$ (with $G_T^\lambda := 0$).
- **Forward-view total update** to state $s$: $\Delta V_{\text{fwd}}(s) = \alpha \sum_{t=0}^{T-1} \big(G_t^\lambda - V(s_t)\big)\,\mathbb{I}[s_t = s]$.
- **Backward-view eligibility trace** (accumulating): $e_{-1}(s) = 0$, $e_t(s) = \gamma\lambda\,e_{t-1}(s) + \mathbb{I}[s_t = s]$, and $\Delta V_{\text{bwd}}(s) = \alpha \sum_{k=0}^{T-1} \delta_k\, e_k(s)$.

### Step 1 — Recursive Identity for $G_t^\lambda$
Separate the $n=1$ term from $G_t^\lambda$ and use $G_t^{(n)} = r_t + \gamma G_{t+1}^{(n-1)}$ for $n \ge 2$:
$$\begin{aligned}
G_t^\lambda &= (1-\lambda)\big(r_t + \gamma V(s_{t+1})\big) + (1-\lambda)\sum_{n=2}^\infty \lambda^{n-1}\big(r_t + \gamma G_{t+1}^{(n-1)}\big) \\
&= (1-\lambda)r_t + (1-\lambda)\gamma V(s_{t+1}) + \lambda r_t + \gamma\lambda \underbrace{(1-\lambda)\sum_{m=1}^\infty \lambda^{m-1} G_{t+1}^{(m)}}_{=\,G_{t+1}^\lambda} \\
&= r_t + \gamma(1-\lambda)V(s_{t+1}) + \gamma\lambda\,G_{t+1}^\lambda.
\end{aligned}$$

### Step 2 — Express $G_t^\lambda - V(s_t)$ as a Discounted Sum of TD Errors
Subtract $V(s_t)$ from both sides and add/subtract $\gamma\lambda V(s_{t+1})$:
$$G_t^\lambda - V(s_t) = \big(r_t + \gamma V(s_{t+1}) - V(s_t)\big) + \gamma\lambda\big(G_{t+1}^\lambda - V(s_{t+1})\big) = \delta_t + \gamma\lambda\big(G_{t+1}^\lambda - V(s_{t+1})\big).$$
Unrolling this recursion from $t$ to $T-1$ (using $G_T^\lambda - V(s_T) = 0 - 0 = 0$):
$$G_t^\lambda - V(s_t) = \sum_{k=t}^{T-1} (\gamma\lambda)^{k-t}\, \delta_k.$$

### Step 3 — Swap the Double Summation
Plug this into the offline forward-view sum for any state $s$:
$$\Delta V_{\text{fwd}}(s) = \alpha \sum_{t=0}^{T-1} \mathbb{I}[s_t = s] \sum_{k=t}^{T-1} (\gamma\lambda)^{k-t} \delta_k = \alpha \sum_{k=0}^{T-1} \delta_k \underbrace{\sum_{t=0}^{k} (\gamma\lambda)^{k-t} \mathbb{I}[s_t = s]}_{=\,e_k(s)} = \Delta V_{\text{bwd}}(s),$$
because unrolling $e_k(s) = \gamma\lambda\,e_{k-1}(s) + \mathbb{I}[s_k = s]$ yields $\sum_{t=0}^k (\gamma\lambda)^{k-t} \mathbb{I}[s_t = s]$. $\blacksquare$

> **Exact Algebraic Trick:** Expanding $G_t^\lambda - V(s_t) = \sum_{k=t}^{T-1} (\gamma\lambda)^{k-t}\delta_k$ and **reversing the order of summation** $\sum_{t=0}^{T-1}\sum_{k=t}^{T-1} = \sum_{k=0}^{T-1}\sum_{t=0}^{k}$ turns future TD errors into past eligibility traces.

> **SO-101 Intuition:** When the arm succeeds at placing a block at $t=60$, the forward view waits until episode end to credit the grasp at $t=20$, whereas the backward view propagates every intermediate TD error immediately via decaying traces $e_t(s)$—producing the exact same offline update.

---

## 6. Simulation Lemma

**Reference:** [Module 12 — Model-Based RL, World Models & Sim-to-Real](modules/12-model-based-rl.md)

### Assumptions
1. Two MDPs sharing state/action spaces $(\mathcal{S}, \mathcal{A})$, known bounded reward $r(s,a) \in [0, 1]$, and discount $\gamma \in [0, 1)$, differing only in transition dynamics: true world $P$ vs. learned/simulated model $\hat{P}$.
2. Fixed policy $\pi$, with value functions $V^\pi$ (under $P$) and $\hat{V}^\pi$ (under $\hat{P}$), so $\|\hat{V}^\pi\|_\infty \le \frac{1}{1-\gamma}$.
3. Let $d_{s_0}^\pi(s,a)$ be the discounted state-action occupancy under the **true** dynamics $P$.

### Statement
$$\hat{V}^\pi(s_0) - V^\pi(s_0) = \frac{\gamma}{1-\gamma}\, \mathbb{E}_{(s,a)\sim d_{s_0}^\pi}\!\left[\mathbb{E}_{s'\sim \hat{P}(\cdot|s,a)}\hat{V}^\pi(s') - \mathbb{E}_{s'\sim P(\cdot|s,a)}\hat{V}^\pi(s')\right],$$
and consequently:
$$\big|\hat{V}^\pi(s_0) - V^\pi(s_0)\big| \le \frac{\gamma}{(1-\gamma)^2}\, \mathbb{E}_{(s,a)\sim d_{s_0}^\pi}\big\|\hat{P}(\cdot \mid s,a) - P(\cdot \mid s,a)\big\|_1.$$

### Step-by-Step Proof
1. **Expand one step:** Since $r(s_0, a_0)$ is identical in both models and $a_0 \sim \pi(\cdot \mid s_0)$ is the same:
   $$\hat{V}^\pi(s_0) - V^\pi(s_0) = \gamma\, \mathbb{E}_{a_0 \sim \pi}\!\left[\mathbb{E}_{s_1 \sim \hat{P}(\cdot|s_0,a_0)}\hat{V}^\pi(s_1) - \mathbb{E}_{s_1 \sim P(\cdot|s_0,a_0)} V^\pi(s_1)\right].$$
2. **Add and subtract $\mathbb{E}_{s_1 \sim P(\cdot|s_0,a_0)} \hat{V}^\pi(s_1)$:**
   $$\hat{V}^\pi(s_0) - V^\pi(s_0) = \gamma\, \mathbb{E}_{a_0 \sim \pi}\!\left[\mathbb{E}_{s_1 \sim \hat{P}}\hat{V}^\pi(s_1) - \mathbb{E}_{s_1 \sim P}\hat{V}^\pi(s_1)\right] + \gamma\, \mathbb{E}_{a_0 \sim \pi,\, s_1 \sim P}\big[\hat{V}^\pi(s_1) - V^\pi(s_1)\big].$$
3. **Recurse** on the second term along real-dynamics rollouts $(s_t, a_t) \sim \Pr^\pi_P$ (the remainder $\gamma^H \mathbb{E}[\hat{V}^\pi - V^\pi] \to 0$ as $H \to \infty$):
   $$\hat{V}^\pi(s_0) - V^\pi(s_0) = \gamma \sum_{t=0}^\infty \gamma^t\, \mathbb{E}_{(s_t,a_t) \sim \Pr^\pi_P}\!\left[\mathbb{E}_{s'\sim \hat{P}(\cdot|s_t,a_t)}\hat{V}^\pi(s') - \mathbb{E}_{s'\sim P(\cdot|s_t,a_t)}\hat{V}^\pi(s')\right].$$
4. **Normalize into $d_{s_0}^\pi$** using $\sum_{t=0}^\infty \gamma^t \Pr^\pi_P(s_t=s, a_t=a) = \frac{1}{1-\gamma} d_{s_0}^\pi(s,a)$, giving the exact identity.
5. **Apply Hölder's inequality** ($\ell_1$–$\ell_\infty$ duality):
   $$\left|\sum_{s'} \big(\hat{P}(s'\mid s,a) - P(s'\mid s,a)\big)\hat{V}^\pi(s')\right| \le \big\|\hat{P}(\cdot\mid s,a) - P(\cdot\mid s,a)\big\|_1\, \|\hat{V}^\pi\|_\infty \le \frac{\|\hat{P}(\cdot\mid s,a) - P(\cdot\mid s,a)\|_1}{1-\gamma}.$$
   Multiplying by $\frac{\gamma}{1-\gamma}$ gives the $\frac{\gamma}{(1-\gamma)^2}$ bound. $\blacksquare$

> **Exact Algebraic Trick:** A **hybrid telescoping argument**—step once in the *real* world $P$ and evaluate the remainder in the *model* $\hat{P}$ by adding and subtracting $\mathbb{E}_{s_1 \sim P}\hat{V}^\pi(s_1)$—isolates a single-step model error at every horizon step.

> **SO-101 Intuition:** A tiny per-step MuJoCo vs. physical servo mismatch $\varepsilon$ (backlash, friction, 50 ms USB latency) compounds quadratically with effective horizon $\frac{1}{(1-\gamma)^2}$—explaining why Dynamics Randomization is essential before deploying sim policies on the real SO-101.

---

## 7. Policy Gradient Theorem & Baseline Unbiasedness

**References:** [Module 13 — Policy Search](modules/13-policy-search.md) & [Module 14 — REINFORCE & Actor-Critic](modules/14-reinforce-actor-critic.md)

### Assumptions
1. Parameterized stochastic policy $\pi_\theta(a \mid s) > 0$ differentiable in $\theta$, with bounded score $\|\nabla_\theta \log \pi_\theta(a\mid s)\|$ and bounded rewards so $\nabla_\theta$ and $\mathbb{E}$ commute (dominated convergence).
2. Transition dynamics $P(s'\mid s,a)$ and initial distribution $\mu_0(s_0)$ do **not** depend on $\theta$.

### Part A — Finite-Horizon Score-Function Proof
Let $J(\theta) = \mathbb{E}_{\tau \sim p_\theta}[R(\tau)]$ where $p_\theta(\tau) = \mu_0(s_0)\prod_{t=0}^{H-1}\pi_\theta(a_t\mid s_t)P(s_{t+1}\mid s_t,a_t)$ and $R(\tau) = \sum_{t=0}^{H-1} r_t$.
1. **Log-derivative trick** ($\nabla_\theta p_\theta(\tau) = p_\theta(\tau)\nabla_\theta \log p_\theta(\tau)$):
   $$\nabla_\theta J(\theta) = \sum_\tau \nabla_\theta p_\theta(\tau)\, R(\tau) = \mathbb{E}_{\tau \sim p_\theta}\!\big[\nabla_\theta \log p_\theta(\tau)\, R(\tau)\big].$$
2. **Dynamics cancel:** $\log p_\theta(\tau) = \log\mu_0(s_0) + \sum_{t=0}^{H-1}\log\pi_\theta(a_t\mid s_t) + \sum_{t=0}^{H-1}\log P(s_{t+1}\mid s_t,a_t)$. Differentiating w.r.t. $\theta$ kills $\mu_0$ and $P$:
   $$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim p_\theta}\!\left[\left(\sum_{t=0}^{H-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t)\right) R(\tau)\right].$$
3. **Causality (future-only return):** For $t' < t$, $r_{t'}$ is fixed given history $\mathcal{F}_t = (s_0,a_0,\dots,s_t)$, and $\mathbb{E}_{a_t \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(a_t\mid s_t) \mid \mathcal{F}_t] = 0$ (Part C), so past rewards drop out, leaving reward-to-go $G_t = \sum_{t'=t}^{H-1} r_{t'}$, or by tower property $Q_t^{\pi_\theta}(s_t, a_t)$.

### Part B — Infinite-Horizon Policy Gradient Theorem
Differentiate $V^{\pi_\theta}(s) = \sum_{a \in \mathcal{A}} \pi_\theta(a\mid s) Q^{\pi_\theta}(s,a)$ via the product rule:
$$\begin{aligned}
\nabla_\theta V^{\pi_\theta}(s) &= \sum_a \nabla_\theta \pi_\theta(a\mid s)\, Q^{\pi_\theta}(s,a) + \sum_a \pi_\theta(a\mid s)\, \nabla_\theta Q^{\pi_\theta}(s,a) \\
&= \underbrace{\sum_a \nabla_\theta \pi_\theta(a\mid s)\, Q^{\pi_\theta}(s,a)}_{=:\,\phi(s)} + \gamma \sum_a \pi_\theta(a\mid s) \sum_{s'} P(s'\mid s,a)\, \nabla_\theta V^{\pi_\theta}(s'),
\end{aligned}$$
since $\nabla_\theta r(s,a) = 0$. Unrolling this recursion from $s_0$ gives:
$$\nabla_\theta V^{\pi_\theta}(s_0) = \sum_{t=0}^\infty \gamma^t \sum_{s \in \mathcal{S}} \Pr{}^{\pi_\theta}(s_t = s \mid s_0)\, \phi(s) = \frac{1}{1-\gamma}\,\mathbb{E}_{s \sim d^{\pi_\theta}_{s_0}}\,\mathbb{E}_{a \sim \pi_\theta(\cdot|s)}\big[\nabla_\theta \log\pi_\theta(a\mid s)\, Q^{\pi_\theta}(s,a)\big],$$
after substituting $\nabla_\theta \pi_\theta(a\mid s) = \pi_\theta(a\mid s)\nabla_\theta \log \pi_\theta(a\mid s)$. $\blacksquare$

### Part C — Baseline Unbiasedness
For any state-dependent baseline $b(s)$ independent of action $a$:
$$\mathbb{E}_{a \sim \pi_\theta(\cdot|s)}\big[\nabla_\theta \log \pi_\theta(a\mid s)\, b(s)\big] = b(s) \sum_{a \in \mathcal{A}} \pi_\theta(a\mid s)\, \frac{\nabla_\theta \pi_\theta(a\mid s)}{\pi_\theta(a\mid s)} = b(s)\, \nabla_\theta \underbrace{\sum_{a \in \mathcal{A}} \pi_\theta(a\mid s)}_{= 1} = 0.$$
Therefore, replacing $Q^{\pi_\theta}(s,a)$ with $Q^{\pi_\theta}(s,a) - b(s)$ (specifically $A^{\pi_\theta}(s,a)$ when $b(s) = V^{\pi_\theta}(s)$) leaves $\nabla_\theta J(\theta)$ **100% unbiased** while drastically reducing Monte Carlo variance. $\blacksquare$

> **Exact Algebraic Trick:** The **score-function identity** $\nabla_\theta \pi_\theta = \pi_\theta \nabla_\theta \log \pi_\theta$ turns a derivative of an expectation into an expectation of a derivative, and $\sum_a \nabla_\theta \pi_\theta(a\mid s) = \nabla_\theta 1 = 0$ makes every state-only baseline vanish in expectation.

> **SO-101 Intuition:** We can optimize a 6-DOF Gaussian joint policy $\pi_\theta(a\mid q)$ without ever differentiating through contact physics or Feetech servo dynamics; subtracting $V(q)$ centers returns around average pose quality so only unexpectedly good joint deltas reinforce $\theta$.

---

## 8. TRPO Monotonic Improvement & DPO Bradley–Terry Optimum

**References:** [Module 15 — Trust Regions, PPO, TD3 & SAC](modules/15-trust-region-ppo.md) & [Module 16 — Imitation Learning, IRL, RLHF & DPO](modules/16-imitation-irl.md)

### Part A — TRPO Monotonic Improvement Bound
**Assumptions:** Finite discounted MDP with $J(\pi) = \mathbb{E}_{s_0 \sim \mu_0}[V^\pi(s_0)]$, $d^\pi := d^\pi_{\mu_0}$, $\epsilon := \max_{s,a} |A^\pi(s,a)|$, $\alpha := \max_s \mathrm{TV}(\pi'(\cdot\mid s), \pi(\cdot\mid s))$, and $D^{\max}_{\mathrm{KL}}(\pi, \pi') := \max_s D_{\mathrm{KL}}(\pi(\cdot\mid s)\,\|\,\pi'(\cdot\mid s))$.

Define the local surrogate (evaluated under *old* occupancy $d^\pi$):
$$L_\pi(\pi') := J(\pi) + \frac{1}{1-\gamma}\, \mathbb{E}_{s \sim d^\pi}\, \mathbb{E}_{a \sim \pi'(\cdot\mid s)}\big[A^\pi(s,a)\big].$$

**Derivation:**
1. **Subtract $L_\pi(\pi')$ from the PDL (§3):** Let $f(s) := \mathbb{E}_{a \sim \pi'(\cdot\mid s)}[A^\pi(s,a)]$. Then:
   $$|J(\pi') - L_\pi(\pi')| = \frac{1}{1-\gamma}\left|\sum_s \big(d^{\pi'}(s) - d^\pi(s)\big) f(s)\right| \le \frac{1}{1-\gamma}\, \|d^{\pi'} - d^\pi\|_1\, \|f\|_\infty.$$
2. **Bound $\|f\|_\infty$:** Since $\mathbb{E}_{a\sim\pi}[A^\pi(s,a)] = 0$:
   $$|f(s)| = \left|\sum_a \big(\pi'(a\mid s) - \pi(a\mid s)\big) A^\pi(s,a)\right| \le \|\pi'(\cdot\mid s) - \pi(\cdot\mid s)\|_1\, \epsilon = 2\,\mathrm{TV}(\pi',\pi)\,\epsilon \le 2\alpha\epsilon.$$
3. **Bound $\|d^{\pi'} - d^\pi\|_1$ via the resolvent identity:** Writing row vectors $d^\pi = (1-\gamma)\mu_0^\top (I - \gamma P_\pi)^{-1}$ and using $A^{-1} - B^{-1} = B^{-1}(B-A)A^{-1}$:
   $$d^{\pi'} - d^\pi = \gamma\, d^\pi (P_{\pi'} - P_\pi)(I - \gamma P_{\pi'})^{-1}.$$
   Since $\|(P_{\pi'} - P_\pi)^\top\|_1$ row-wise is bounded by $2\alpha$ on $d^\pi$ ($\|d^\pi(P_{\pi'}-P_\pi)\|_1 \le 2\alpha$) and $\|(I - \gamma P_{\pi'})^{-1}\|_{\ell_1 \to \ell_1} \le \frac{1}{1-\gamma}$, we get $\|d^{\pi'} - d^\pi\|_1 \le \frac{2\gamma\alpha}{1-\gamma}$.
4. **Combine & apply Pinsker's inequality** ($\mathrm{TV}(p,q)^2 \le \frac{1}{2} D_{\mathrm{KL}}(p\|q)$, so $\alpha^2 \le \frac{1}{2} D^{\max}_{\mathrm{KL}}(\pi,\pi')$):
   $$J(\pi') \ge L_\pi(\pi') - \frac{4\gamma\epsilon}{(1-\gamma)^2}\alpha^2 \ge L_\pi(\pi') - \frac{2\gamma\epsilon}{(1-\gamma)^2}\, D^{\max}_{\mathrm{KL}}(\pi, \pi') =: M_\pi(\pi').$$
Because $M_\pi(\pi) = J(\pi)$ and $J(\pi') \ge M_\pi(\pi')$ everywhere, maximizing $M_\pi(\pi')$ guarantees $J(\pi_{k+1}) \ge M_{\pi_k}(\pi_{k+1}) \ge M_{\pi_k}(\pi_k) = J(\pi_k)$ (**monotonic improvement**). $\blacksquare$

### Part B — DPO Closed-Form Optimum from Bradley–Terry
**Assumptions:** Reference policy $\pi_{\text{ref}}(y\mid x) > 0$, KL penalty $\beta > 0$, and pairwise preference dataset $\mathcal{D} = \{(x, y_w, y_l)\}$ modeled by Bradley–Terry: $\Pr(y_w \succ y_l \mid x) = \sigma\big(r(x,y_w) - r(x,y_l)\big)$ where $\sigma(z) = \frac{1}{1+e^{-z}}$.

**Derivation:**
1. **Solve the KL-regularized RLHF objective for each $x$:**
   $$\max_\pi \;\mathbb{E}_{y\sim\pi(\cdot|x)}[r(x,y)] - \beta\, D_{\mathrm{KL}}\big(\pi(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\big).$$
   Define the Gibbs partition function $Z(x) := \sum_y \pi_{\text{ref}}(y\mid x)\exp\!\left(\frac{r(x,y)}{\beta}\right)$ and $\pi^\star(y\mid x) := \frac{1}{Z(x)}\pi_{\text{ref}}(y\mid x)\exp\!\left(\frac{r(x,y)}{\beta}\right)$. Rewriting the objective:
   $$-\beta \sum_y \pi(y\mid x)\log\frac{\pi(y\mid x)}{\pi_{\text{ref}}(y\mid x)\exp(r(x,y)/\beta)} = -\beta\, D_{\mathrm{KL}}\big(\pi(\cdot\mid x)\,\|\,\pi^\star(\cdot\mid x)\big) + \beta\log Z(x).$$
   Since $D_{\mathrm{KL}} \ge 0$ with equality iff $\pi = \pi^\star$, $\pi^\star$ is the **unique closed-form optimum**.
2. **Invert to express reward in terms of $\pi^\star$:**
   $$r(x, y) = \beta \log \frac{\pi^\star(y\mid x)}{\pi_{\text{ref}}(y\mid x)} + \beta \log Z(x).$$
3. **Cancel $Z(x)$ in Bradley–Terry:** Substituting $r(x,y_w)$ and $r(x,y_l)$ into $r(x,y_w) - r(x,y_l)$ cancels $\beta\log Z(x)$ identically:
   $$\Pr(y_w \succ y_l \mid x) = \sigma\!\left(\beta\log\frac{\pi^\star(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta\log\frac{\pi^\star(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right).$$
   Minimizing the negative log-likelihood over parameterized $\pi_\theta$ gives the **DPO loss**:
   $$\mathcal{L}_{\mathrm{DPO}}(\theta) = -\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\!\left[\log\sigma\!\left(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right)\right]. \qquad \blacksquare$$

> **Exact Algebraic Tricks:** For TRPO, the **resolvent identity** $A^{-1}-B^{-1} = B^{-1}(B-A)A^{-1}$ bounds $\|d^{\pi'}-d^\pi\|_1$, yielding a quadratic KL penalty against a linear surrogate gain. For DPO, **completing the Gibbs KL** turns reward maximization into $-D_{\mathrm{KL}}(\pi\|\pi^\star) + \beta\log Z(x)$, and $\beta\log Z(x)$ cancels in the **pairwise difference** of Bradley–Terry.

> **SO-101 Intuition:** TRPO keeps each 6-DOF policy update inside a KL trust region so old advantage estimates don't go stale and crash the arm into the table; DPO lets a human simply pick the better of two SO-101 trajectories and updates $\pi_\theta$ directly via supervised log-ratios against the cloned `so101_leader` policy.

---

[← Back to Course Home](index.md) · [SO-101 Guide](so101-guide.md) · [Prompts & Offloading](prompts-and-offloading.md)
