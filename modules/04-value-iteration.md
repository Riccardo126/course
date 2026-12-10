[Course Home](../index.md) · [SO-101 Guide](../so101-guide.md) · [← Previous: Module 03](03-mdps.md) · [Next: Module 05 →](05-policy-iteration.md)

# Module 04: Value Iteration & Contraction Operators

> **Source Lecture:** `L04_value_iteration.pdf` · **Signature SO-101 Task:** Solving a discretized `(shoulder_pan, shoulder_lift, elbow_flex)` obstacle-avoidance reaching grid

> **Interactive Lab:** [Launch Notebook (04_value_iteration.ipynb)](../notebooks/04_value_iteration.ipynb ':ignore')

---

## Learning Objectives

By the end of this module, you will be able to:

1. Compute the exact value function $V^\pi$ of a fixed SO-101 policy by solving the linear Bellman system $(I - \gamma P^\pi)^{-1} R^\pi$, and explain why its $O(|\mathcal{S}|^3)$ cost motivates iterative methods.
2. Apply Banach's Fixed-Point Theorem and the infinity norm $\|\cdot\|_\infty$ to prove why both the Bellman Expectation operator $\mathcal{B}^\pi$ and Bellman Optimality operator $\mathcal{B}$ are $\gamma$-contractions.
3. Implement Value Iteration for both $V^*$ and $Q^*$ with $O(|\mathcal{S}|^2 |\mathcal{A}|)$ per-sweep complexity and verify the fixed-point identities $V^* = \mathcal{B}V^*$ and $Q^* = \mathcal{B}Q^*$.
4. Derive and compute the suboptimality bound on a greedy extracted policy $\pi_i(s) = \arg\max_a Q_i(s, a)$ and the iteration count $i$ required for an $\epsilon$-optimal policy.
5. Formulate, solve, and safely deploy a discretized 3-DOF SO-101 obstacle-avoidance reaching grid on simulated and physical Feetech STS3215 servos.

---

## 1. Why This Matters on the Hugging Face SO-101 Arm

In [Module 03](03-mdps.md), we modeled robot control as a Markov Decision Process $(\mathcal{S}, \mathcal{A}, p, r, \gamma)$ and saw that for infinite-horizon tasks with $\gamma \in [0, 1)$, there always exists a deterministic optimal policy $\pi^*$ that dominates every other policy in every state. On a physical **SO-101 (`so101_follower`)** arm driven by **Feetech STS3215** smart servos, finding $\pi^*$ means choosing joint increments for `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, and `gripper` that reach a target object while avoiding tabletop obstacles and respecting the $z \ge 0.015\text{ m}$ safety floor.

Even if we freeze the distal wrist/jaw joints (`wrist_flex`, `wrist_roll`, `gripper`) at a fixed grasp-ready pose and discretize only the three primary positioning joints—`shoulder_pan`, `shoulder_lift`, and `elbow_flex`—into a modest $9 \times 7 \times 7 = 441$ configuration grid with $7$ joint-delta actions, there are $|\mathcal{A}|^{|\mathcal{S}|} = 7^{441} \approx 10^{372}$ possible deterministic policies. Brute-force enumeration is impossible, and even evaluating a single policy via exact matrix inversion scales as $O(|\mathcal{S}|^3)$.

**Value Iteration** bypasses policy enumeration completely. By repeatedly applying the nonlinear **Bellman Optimality Backup** $\mathcal{B}$, any bounded initial value estimate shrinks geometrically toward the unique fixed point $Q^* = \mathcal{B}Q^*$ at rate $\gamma$ per sweep. In the **LeRobot** ecosystem (`gym_hil` simulation and **HIL-SERL** real-world training from `so101_leader` demonstrations), contraction-based Bellman backups underpin both classical tabular safety planners and the modern critic updates used to train continuous-control policies on the 12V follower arm.

---

## 2. Core Theory & Mathematics

### 2.1 Bellman Recap, Optimality Theorems, & Exact Policy Evaluation

From [Module 03](03-mdps.md), an infinite-horizon MDP $(\mathcal{S}, \mathcal{A}, p, r, \gamma)$ with $\gamma \in [0, 1)$ always admits at least one **deterministic optimal policy** $\pi^*$ that simultaneously dominates every other policy $\pi$ in every state: $V^{\pi^*}(s) \ge V^\pi(s)$ for all $s \in \mathcal{S}$. For any fixed policy $\pi$, the scalar **Bellman Expectation equations** relate state values $V^\pi$ and action values $Q^\pi$:

$$V^\pi(s) = \mathbb{E}_{a \sim \pi(\cdot \mid s)}\!\left[r(s, a) + \gamma \mathbb{E}_{s' \sim p(\cdot \mid s, a)}\big[V^\pi(s')\big]\right], \qquad Q^\pi(s, a) = r(s, a) + \gamma \mathbb{E}_{s' \sim p(\cdot \mid s, a)}\!\big[V^\pi(s')\big]$$

When $\pi$ is deterministic ($a = \pi(s)$), the outer expectation collapses to $V^\pi(s) = r(s, \pi(s)) + \gamma \mathbb{E}_{s' \sim p(\cdot \mid s, \pi(s))}[V^\pi(s')]$. Two foundational **Bellman Optimality Theorems** (Bellman, 1957) connect local one-step lookahead to global optimality:

- **Bellman Optimality Theorem 1 (Greedy Extraction from $Q^*$):** If $\hat{\pi}(s) = \arg\max_{a \in \mathcal{A}} Q^*(s, a)$ for all $s \in \mathcal{S}$, then $V^{\hat{\pi}} = V^*$. Hence $\pi^*(s) = \arg\max_{a \in \mathcal{A}} Q^*(s, a)$ is an optimal policy.
- **Bellman Optimality Theorem 2 (Fixed-Point Characterization of $V^*$):** For any $V \in \mathbb{R}^{|\mathcal{S}|}$, if $V(s) = \max_{a \in \mathcal{A}} \big[r(s, a) + \gamma \mathbb{E}_{s' \sim p(\cdot \mid s, a)}[V(s')]\big]$ for all $s \in \mathcal{S}$, then $V(s) = V^*(s)$ everywhere. That is, we only need to optimize one step at a time while delegating the tail problem to $V(s')$, and any fixed point of this equation must equal $V^*$.

Given a known MDP and a fixed policy $\pi$, **Policy Evaluation** asks how to compute $V^\pi(s)$ for all $s \in \mathcal{S}$—a prerequisite for comparing the $|\mathcal{A}|^{|\mathcal{S}|}$ possible deterministic policies. Stacking the Bellman Expectation equation across all $|\mathcal{S}|$ states (following the standard tabular formulation, e.g. Wen Sun's RL notes) yields $|\mathcal{S}|$ linear equations in $|\mathcal{S}|$ unknowns:

$$V^\pi = R^\pi + \gamma P^\pi V^\pi$$

where $V^\pi \in \mathbb{R}^{|\mathcal{S}|}$, $R^\pi_s = \sum_{a \in \mathcal{A}} \pi(a \mid s)\, r(s, a)$, and $P^\pi_{s, s'} = \sum_{a \in \mathcal{A}} \pi(a \mid s)\, p(s' \mid s, a)$ (or $r(s, \pi(s))$ and $p(s' \mid s, \pi(s))$ for deterministic $\pi$). Rearranging gives **Exact Policy Evaluation**:

$$(I - \gamma P^\pi) V^\pi = R^\pi \implies V^\pi = (I - \gamma P^\pi)^{-1} R^\pi$$

> **Invertibility & the $\gamma = 1$ Edge Case:** Because $P^\pi$ is row-stochastic ($\|P^\pi\|_\infty = 1$), for any $\gamma \in [0, 1)$ the spectral radius satisfies $\rho(\gamma P^\pi) \le \gamma < 1$. Thus $(I - \gamma P^\pi)$ is a strictly diagonally dominant $M$-matrix and is guaranteed invertible, admitting the convergent Neumann series $(I - \gamma P^\pi)^{-1} = \sum_{k=0}^\infty (\gamma P^\pi)^k$. Setting $\gamma = 1$ in an infinite-horizon task is invalid: $P^\pi \mathbf{1} = \mathbf{1}$ implies $(I - P^\pi)\mathbf{1} = \mathbf{0}$, so $(I - P^\pi)$ is singular (non-invertible) unless absorbing zero-reward terminal states are explicitly factored out.

Even when $\gamma < 1$, inverting an $|\mathcal{S}| \times |\mathcal{S}|$ matrix requires $O(|\mathcal{S}|^3)$ arithmetic operations. Naive policy search—running exact evaluation for every deterministic policy—would cost $O(|\mathcal{A}|^{|\mathcal{S}|} |\mathcal{S}|^3)$, which is completely intractable beyond toy grids.

### 2.2 Fixed-Point Iteration & Banach Contraction Mappings

Instead of inverting a matrix, we can solve equations of the form $x = f(x)$ via **fixed-point iteration**: initialize $x_0$, iterate $x_{i+1} = f(x_i)$, and stop when $x_{i+1} \approx x_i$. Geometrically, fixed points are intersections of $y = f(x)$ with the diagonal $y = x$, and the iterates trace a cobweb sequence $(x_i, x_i) \to (x_i, x_{i+1}) \to (x_{i+1}, x_{i+1})$. For example, iterating $x_{i+1} = \cos(x_i)$ from any $x_0 \in [0, 1]$ converges to $x^* \approx 0.739085$ because $|\frac{d}{dx}\cos(x)| = |\sin(x)| \le \sin(1) \approx 0.8415 < 1$. When is convergence to a unique fixed point guaranteed in general spaces?

> **Definition (Contraction Mapping):** Let $(M, d)$ be a complete metric space. An operator $f: M \to M$ is a **$k$-contraction** (with contraction factor $k \in [0, 1)$) if for all $x, y \in M$:
> $$d\big(f(x), f(y)\big) \le k\, d(x, y)$$

**Uniqueness & Banach Fixed-Point Theorem (Banach, 1922):** A contraction mapping has **at most one fixed point**: if $x^* = f(x^*)$ and $y^* = f(y^*)$, then $d(x^*, y^*) = d(f(x^*), f(y^*)) \le k\, d(x^*, y^*)$, which forces $(1 - k)\,d(x^*, y^*) \le 0$ and hence $x^* = y^*$ (since $k < 1$). Completeness of $(M, d)$—which holds for $(\mathbb{R}^{|\mathcal{S}|}, \|\cdot\|_\infty)$ and $(\mathbb{R}^{|\mathcal{S}| \times |\mathcal{A}|}, \|\cdot\|_\infty)$—also guarantees that this fixed point **exists**, and for every starting point $x_0 \in M$, the sequence $x_i = f^i(x_0)$ satisfies:

$$d(x_i, x^*) \le k^i\, d(x_0, x^*) \xrightarrow{i \to \infty} 0$$

### 2.3 Contraction in the Infinity Norm $\|\cdot\|_\infty$

For value functions $U, V \in \mathbb{R}^{|\mathcal{S}|}$, we measure worst-case state error using the **infinity norm** (supremum norm):

$$\|U - V\|_\infty = \max_{s \in \mathcal{S}} |U(s) - V(s)|$$

In the linear case, an operator $O$ (such as the matrix $\gamma P^\pi$) acts as a $\gamma$-contraction under $\|\cdot\|_\infty$ whenever $\|O U - O V\|_\infty \le \gamma \|U - V\|_\infty$ (or componentwise $|OV - OV'| \le \gamma |V - V'|$ when $O$ is non-negative with row sums $\le \gamma$) for $\gamma \in [0, 1)$. Why $\gamma < 1$? Assuming normalized rewards $r(s, a) \in [0, 1]$, the maximum possible return is the geometric series $\sum_{h=0}^\infty \gamma^h = \frac{1}{1-\gamma}$, so $\gamma$ controls the effective lookahead horizon $\approx \frac{1}{1-\gamma}$ (e.g., $\gamma = 0.99 \implies \frac{1}{1-\gamma} = 100$, roughly $99\text{–}100$ steps ahead) and guarantees boundedness.

> **Edge Case — General Bounded Rewards $r(s, a) \in [r_{\min}, r_{\max}]$:** If rewards are not already in $[0, 1]$, every value function lies in $\left[\frac{r_{\min}}{1-\gamma},\; \frac{r_{\max}}{1-\gamma}\right]$. Applying the positive affine transformation $r_{\text{norm}}(s, a) = \frac{r(s, a) - r_{\min}}{r_{\max} - r_{\min}} \in [0, 1]$ rescales all state values via $V_{\text{norm}}(s) = \frac{V(s) - r_{\min}/(1-\gamma)}{r_{\max} - r_{\min}}$ without altering the optimal policy $\pi^*$ or the contraction factor $\gamma$.

### 2.4 Iterative Policy Evaluation ($\mathcal{B}^\pi$) & Convergence

Define the **Bellman Expectation backup operator** $\mathcal{B}^\pi : \mathbb{R}^{|\mathcal{S}|} \to \mathbb{R}^{|\mathcal{S}|}$ in vector form:

$$\mathcal{B}^\pi V = R^\pi + \gamma P^\pi V$$

Initialize $V_0(s) \in \left[0, \frac{1}{1-\gamma}\right]$ (typically $V_0 = \mathbf{0}$, since under $r \in [0, 1]$ no return can exceed $\frac{1}{1-\gamma}$, so there is no reason to initialize higher) and iterate $V_{i+1} = \mathcal{B}^\pi V_i$.

**Theorem (Contraction of $\mathcal{B}^\pi$):** For any $U, V \in \mathbb{R}^{|\mathcal{S}|}$ and **for every** state $s \in \mathcal{S}$:

$$\big|(\mathcal{B}^\pi U)(s) - (\mathcal{B}^\pi V)(s)\big| = \gamma \left|\sum_{s' \in \mathcal{S}} P^\pi_{s, s'} \big(U(s') - V(s')\big)\right| \le \gamma \sum_{s' \in \mathcal{S}} P^\pi_{s, s'} |U(s') - V(s')| \le \gamma \|U - V\|_\infty$$

where the first inequality uses convexity of $|\cdot|$ via **Jensen's inequality** ($|\mathbb{E}[X]| \le \mathbb{E}[|X|]$) and the second bounds every next-state error by $\max_{s'} |U(s') - V(s')| = \|U - V\|_\infty$ while $\sum_{s'} P^\pi_{s, s'} = 1$. Crucially, this bound holds pointwise for *all* $s \in \mathcal{S}$, including the state achieving the largest difference, so taking $\max_{s \in \mathcal{S}}$ yields $\|\mathcal{B}^\pi U - \mathcal{B}^\pi V\|_\infty \le \gamma \|U - V\|_\infty$. Thus $\mathcal{B}^\pi$ is a $\gamma$-contraction with unique fixed point $V^\pi$. Since $\|V_0 - V^\pi\|_\infty \le \frac{1}{1-\gamma}$ when $V_0 \in [0, \frac{1}{1-\gamma}]^{|\mathcal{S}|}$, achieving $\|V_n - V^\pi\|_\infty \le \frac{\gamma^n}{1-\gamma} \le \epsilon$ requires at most:

$$n \ge \frac{\ln\!\left(\frac{1}{\epsilon(1-\gamma)}\right)}{\ln(1/\gamma)}$$

sweeps. Each sweep computes a matrix-vector product $P^\pi V_i$ in $O(|\mathcal{S}|^2)$ operations, giving total computational cost $O\!\left(|\mathcal{S}|^2 \ln(1/\epsilon)\right)$ (at fixed $\gamma$)—a full factor of $|\mathcal{S}|$ faster than Exact Policy Evaluation's $O(|\mathcal{S}|^3)$ matrix inversion.

### 2.5 Bellman Optimality Backup Operator $\mathcal{B}$ & Contraction Proof

To find $\pi^*$ directly without iterating over all policies, we replace the fixed policy $\pi$ with a maximization over actions. Define the nonlinear **Bellman Optimality backup operator** $\mathcal{B}$ (often denoted $T$ in RL literature) for state values $V$ and action values $Q$:

$$(\mathcal{B}V)(s) = \max_{a \in \mathcal{A}} \left[ r(s, a) + \gamma \mathbb{E}_{s' \sim p(\cdot \mid s, a)} \big[V(s')\big] \right]$$

$$(\mathcal{B}Q)(s, a) = r(s, a) + \gamma \mathbb{E}_{s' \sim p(\cdot \mid s, a)} \left[ \max_{a' \in \mathcal{A}} Q(s', a') \right]$$

**Proof Sketch that $\mathcal{B}$ is a $\gamma$-Contraction:** Let $U, V \in \mathbb{R}^{|\mathcal{S}|}$ and fix any state $s \in \mathcal{S}$. Using the elementary identity $|\max_a f(a) - \max_a g(a)| \le \max_a |f(a) - g(a)|$ (because if $a^* = \arg\max_a f(a)$, then $\max_a f(a) - \max_a g(a) \le f(a^*) - g(a^*) \le \max_a |f(a) - g(a)|$, and symmetrically for $g$):

$$\begin{aligned}
\big|(\mathcal{B}U)(s) - (\mathcal{B}V)(s)\big| &= \left| \max_{a \in \mathcal{A}} \left(r(s,a) + \gamma \mathbb{E}_{s'}[U(s')]\right) - \max_{a \in \mathcal{A}} \left(r(s,a) + \gamma \mathbb{E}_{s'}[V(s')]\right) \right| \\
&\le \max_{a \in \mathcal{A}} \gamma \left| \mathbb{E}_{s' \sim p(\cdot \mid s, a)} \big[U(s') - V(s')\big] \right| \\
&\le \max_{a \in \mathcal{A}} \gamma\, \mathbb{E}_{s' \sim p(\cdot \mid s, a)} \big[ |U(s') - V(s')| \big] \quad \text{(Jensen's inequality)} \\
&\le \gamma \|U - V\|_\infty
\end{aligned}$$

Taking $\max_{s \in \mathcal{S}}$ on the left gives $\|\mathcal{B}U - \mathcal{B}V\|_\infty \le \gamma \|U - V\|_\infty$. Similarly, for any $Q, Q' \in \mathbb{R}^{|\mathcal{S}| \times |\mathcal{A}|}$ and any $(s, a) \in \mathcal{S} \times \mathcal{A}$:

$$\big|(\mathcal{B}Q)(s, a) - (\mathcal{B}Q')(s, a)\big| \le \gamma\, \mathbb{E}_{s' \sim p(\cdot \mid s, a)}\!\left[\big|\max_{a'} Q(s', a') - \max_{a'} Q'(s', a')\big|\right] \le \gamma \max_{s', a'} |Q(s', a') - Q'(s', a')| = \gamma \|Q - Q'\|_\infty$$

so $\|\mathcal{B}Q - \mathcal{B}Q'\|_\infty \le \gamma \|Q - Q'\|_\infty$. By Banach's theorem (Puterman, 1994), $V^*$ and $Q^*$ are the **unique fixed points**:

$$V^* = \mathcal{B}V^*, \qquad Q^* = \mathcal{B}Q^*$$

> **Edge Case — Unique Value vs. Non-Unique Optimal Policies:** While $V^*$ and $Q^*$ are strictly unique, the optimal policy $\pi^*$ need **not** be unique: if multiple actions tie at $\max_{a \in \mathcal{A}} Q^*(s, a)$, any deterministic or stochastic tie-breaking among those maximizing actions yields an optimal policy achieving the exact same $V^*$.

### 2.6 Value Iteration Algorithm & Complexity

Starting from $\|Q_0\|_\infty \le \frac{1}{1-\gamma}$ with $Q_0 \in \left[0, \frac{1}{1-\gamma}\right]^{|\mathcal{S}| \times |\mathcal{A}|}$ (typically $Q_0 = \mathbf{0}$), **Value Iteration** applies $Q_{i+1} = \mathcal{B}Q_i$ until $\|Q_{i+1} - Q_i\|_\infty < \delta$ (or equivalently $V_{i+1} = \mathcal{B}V_i$):

$$\forall (s, a) \in \mathcal{S} \times \mathcal{A}: \quad Q_{i+1}(s, a) \leftarrow r(s, a) + \gamma \sum_{s' \in \mathcal{S}} p(s' \mid s, a) \max_{a' \in \mathcal{A}} Q_i(s', a')$$

```mermaid
flowchart LR
    Init["Initialize Q_0(s, a) = 0"] --> Vmax["Compute V_i(s') = max_a' Q_i(s', a')"]
    Vmax --> Backup["Bellman Optimality Backup: Q_{i+1}(s, a) = r(s, a) + gamma * E[V_i(s')]"]
    Backup --> Check{"||Q_{i+1} - Q_i||_inf < tol ?"}
    Check -->|"No (contracts by gamma)"| Vmax
    Check -->|"Yes"| Extract["Extract Policy: pi_i(s) = argmax_a Q_i(s, a)"]
```

- **Per-iteration & total complexity:** Computing $\max_{a'} Q_i(s', a')$ for all $s'$ takes $O(|\mathcal{S}| |\mathcal{A}|)$, and summing over $s' \in \mathcal{S}$ for every $(s, a)$ pair takes **$O(|\mathcal{S}|^2 |\mathcal{A}|)$** operations per sweep—avoiding both the $O(|\mathcal{S}|^3)$ matrix inversion and the $O(|\mathcal{A}|^{|\mathcal{S}|})$ policy enumeration. Combined with the iteration bound below, finding an $\epsilon$-optimal policy costs $O\!\left(|\mathcal{S}|^2 |\mathcal{A}| \frac{\ln(1/(\epsilon(1-\gamma)^2))}{\ln(1/\gamma)}\right)$ operations.
- **Synchronous vs. In-Place (Gauss–Seidel) Backups:** Standard synchronous Value Iteration reads exclusively from $Q_i$ to produce $Q_{i+1}$, making it embarrassingly parallel across states and actions on vectorized CPUs/GPUs (Example 7). An **asynchronous / Gauss–Seidel** sweep updates entries in-place so newly updated states are reused within the same sweep; it remains a $\gamma$-contraction in $\|\cdot\|_\infty$ (Puterman, 1994) and often converges in fewer sweeps on sequential robotic state orders.

### 2.7 Policy Extraction, $\epsilon$-Error Iteration Bound, & Stopping Criterion

After $i$ iterations, we extract the greedy policy $\pi_i(s) = \arg\max_{a \in \mathcal{A}} Q_i(s, a)$. How close is $V^{\pi_i}$ to $V^*$?

**Theorem (Greedy Policy Suboptimality Bound; Singh & Yee, 1994):** For any state $s \in \mathcal{S}$, let $a^* = \pi^*(s)$ and $a_i = \pi_i(s) = \arg\max_a Q_i(s, a)$. Adding and subtracting $Q^*(s, a_i)$:

$$V^*(s) - V^{\pi_i}(s) = Q^*(s, a^*) - Q^{\pi_i}(s, a_i) = \big[Q^*(s, a^*) - Q^*(s, a_i)\big] + \big[Q^*(s, a_i) - Q^{\pi_i}(s, a_i)\big]$$

1. **Bound the first bracket** by adding and subtracting $Q_i(s, a^*)$ and $Q_i(s, a_i)$, and noting $Q_i(s, a^*) - Q_i(s, a_i) \le 0$ by greediness of $a_i$:
   $$Q^*(s, a^*) - Q^*(s, a_i) = \big[Q^*(s, a^*) - Q_i(s, a^*)\big] + \underbrace{\big[Q_i(s, a^*) - Q_i(s, a_i)\big]}_{\le\, 0} + \big[Q_i(s, a_i) - Q^*(s, a_i)\big] \le 2\|Q_i - Q^*\|_\infty$$
2. **Expand the second bracket** using the Bellman equations so the immediate reward $r(s, a_i)$ cancels:
   $$Q^*(s, a_i) - Q^{\pi_i}(s, a_i) = \big(r(s, a_i) + \gamma \mathbb{E}_{s'}[V^*(s')]\big) - \big(r(s, a_i) + \gamma \mathbb{E}_{s'}[V^{\pi_i}(s')]\big) = \gamma \mathbb{E}_{s' \sim p(\cdot \mid s, a_i)}\!\big[V^*(s') - V^{\pi_i}(s')\big] \le \gamma \|V^* - V^{\pi_i}\|_\infty$$

Taking $\max_{s \in \mathcal{S}}$ on both sides gives $\|V^* - V^{\pi_i}\|_\infty \le 2\|Q_i - Q^*\|_\infty + \gamma \|V^* - V^{\pi_i}\|_\infty$. Solving for $\|V^* - V^{\pi_i}\|_\infty$ and applying the contraction bound $\|Q_i - Q^*\|_\infty \le \gamma^i \|Q_0 - Q^*\|_\infty$ yields:

$$V^{\pi_i}(s) \ge V^*(s) - \frac{2\gamma^i}{1-\gamma} \|Q_0 - Q^*\|_\infty \quad \forall s \in \mathcal{S}$$

Under $r(s, a) \in [0, 1]$ and $Q_0 \in \left[0, \frac{1}{1-\gamma}\right]^{|\mathcal{S}| \times |\mathcal{A}|}$, $\|Q_0 - Q^*\|_\infty \le \frac{1}{1-\gamma}$, so $V^*(s) - V^{\pi_i}(s) \le \frac{2\gamma^i}{(1-\gamma)^2}$. Setting $\frac{2\gamma^i}{(1-\gamma)^2} \le \epsilon$ and taking logarithms (with $\ln(1/x) = -\ln x$) yields the **a priori $\epsilon$-suboptimality iteration bound**:

$$i \ge \frac{\ln\!\left(\frac{2}{\epsilon (1-\gamma)^2}\right)}{\ln(1/\gamma)}$$

Notice the extra $\frac{1}{1-\gamma}$ factor inside the logarithm compared to Iterative Policy Evaluation ($n \ge \frac{\ln(1/(\epsilon(1-\gamma)))}{\ln(1/\gamma)}$), reflecting the $\frac{2}{1-\gamma}$ amplification from greedy policy extraction.

> **A Posteriori Bellman Residual Stopping Bound (Puterman, 1994; Singh & Yee, 1994):** Because $Q^*$ is unknown at runtime, how small must the step residual $\|Q_{i+1} - Q_i\|_\infty$ be before stopping? By the triangle inequality and $\gamma$-contraction, $\|Q_i - Q^*\|_\infty \le \|Q_i - Q_{i+1}\|_\infty + \|Q_{i+1} - Q^*\|_\infty \le \|Q_{i+1} - Q_i\|_\infty + \gamma \|Q_i - Q^*\|_\infty$, so $\|Q_{i+1} - Q^*\|_\infty \le \gamma \|Q_i - Q^*\|_\infty \le \frac{\gamma}{1-\gamma}\|Q_{i+1} - Q_i\|_\infty$. Substituting into the greedy policy bound gives an observable certificate for $\pi_{i+1}$:
> $$\|V^* - V^{\pi_{i+1}}\|_\infty \le \frac{2\gamma}{(1-\gamma)^2}\,\|Q_{i+1} - Q_i\|_\infty$$
> Thus enforcing $\|Q_{i+1} - Q_i\|_\infty \le \delta = \frac{\epsilon(1-\gamma)^2}{2\gamma}$ guarantees an $\epsilon$-optimal policy upon termination.

### 2.8 Off-Manifold Iterates ($Q_t \neq Q^{\pi_t}$) & Literature Context

A crucial distinction of Value Iteration is that while $Q_t$ approaches $Q^*$ and induces a greedy policy $\pi_t(s) = \arg\max_a Q_t(s, a)$, **$Q_t$ is generally NOT equal to $Q^{\pi_t}$ until convergence**:

- **Off-manifold initialization:** An arbitrary initialization $Q_0$ (or intermediate iterate $Q_t$) need not correspond to the action-value function of *any* valid policy in the MDP.
- **Short-horizon bias:** At sweep $t$, $Q_t$ has propagated reward information backward by at most $t$ steps; for states farther from high-reward goals, $Q_t$ can temporarily favor locally greedy actions whose true infinite-horizon return $Q^{\pi_t}(s, a)$ is much worse (demonstrated numerically in Example 5). By contrast, **Policy Iteration** ([Module 05](05-policy-iteration.md)) restricts every iterate to the exact policy-value manifold $Q^{\pi_t}$ via Policy Evaluation before improving $\pi_t$.

**Key References:** Banach (1922), *Sur les opérations dans les ensembles abstraits* (Fixed-Point Theorem); Bellman (1957), *Dynamic Programming* (Bellman Optimality & Value Iteration); Puterman (1994), *Markov Decision Processes* (contraction theory & stopping bounds); Singh & Yee (1994), *An upper bound on the loss from approximate optimal-value functions*, Machine Learning 16(3), 227–233; Wen Sun, *Tabular RL & Dynamic Programming Lecture Notes* (matrix Policy Evaluation formulation).

---

## 3. Worked SO-101 Examples

### Example 1 — SO-101 Problem Formulation (Discretized Obstacle-Avoidance Grid)

We formulate our signature task—**solving a discretized `(shoulder_pan, shoulder_lift, elbow_flex)` obstacle-avoidance reaching grid**—consistent with `SO101SimEnv` in the [SO-101 Guide](../so101-guide.md):

- **State space $\mathcal{S}$:** Discretize the three primary positioning joints into $9 \times 7 \times 7 = 441$ grid bins:
  - $q_0$ (`shoulder_pan`): $9$ uniform bins in $[-0.80, +0.80]\text{ rad}$ ($\Delta q_0 = 0.20\text{ rad}$).
  - $q_1$ (`shoulder_lift`): $7$ uniform bins in $[+0.05, +0.95]\text{ rad}$ ($\Delta q_1 = 0.15\text{ rad}$).
  - $q_2$ (`elbow_flex`): $7$ uniform bins in $[+0.35, +1.25]\text{ rad}$ ($\Delta q_2 = 0.15\text{ rad}$).
  - Distal joints are held at a safe approach configuration: `wrist_flex` $= 0.45\text{ rad}$, `wrist_roll` $= 0.0\text{ rad}$, `gripper` $= 1.20\text{ rad}$.
- **Action space $\mathcal{A}$ ($|\mathcal{A}| = 7$):** $\{ \text{hold},\; +\Delta q_0,\; -\Delta q_0,\; +\Delta q_1,\; -\Delta q_1,\; +\Delta q_2,\; -\Delta q_2 \}$ (each step moves one joint by $\pm 1$ grid bin, clamped at grid boundaries).
- **Stochastic transitions $p(s' \mid s, a)$:** To capture Feetech STS3215 gear backlash, encoder quantization ($\frac{2\pi}{4096} \approx 0.00153\text{ rad/tick}$), and PLA link compliance, non-hold actions transition to the intended neighbor bin $s_{\text{next}}$ with $p_{\text{succ}} = 0.85$ and stall in $s$ with $1 - p_{\text{succ}} = 0.15$.
- **Constraints & rewards $r(s, a) \in [0, 1]$:** Using `so101_forward_kinematics(q)` to compute $p_{\text{ee}} = (x, y, z)$, a state is marked **collision** (absorbing, $r = 0.0$) if $z < 0.015\text{ m}$ (tabletop floor) or if $\|(x, y) - (0.22, 0.00)\| < 0.055\text{ m}$ and $z < 0.15\text{ m}$ (a cylindrical obstacle on the desk). A collision-free state within $0.055\text{ m}$ of target $p_{\text{goal}} = (0.24, 0.14, 0.05)\text{ m}$ is an absorbing **goal** ($r = 1.0$). All other transitions receive normalized distance-shaping reward $r(s, a) \in (0, 0.25]$ (or $0.95$ upon entering a goal state), with $\gamma = 0.90$.

---

### Example 2 — Step-by-Step Numerical Walkthrough

Consider a 4-state sub-grid of `(shoulder_pan, shoulder_lift, elbow_flex)` with $\gamma = 0.90$, fixed `(wrist_flex, wrist_roll, gripper) = (0.45, 0.0, 1.20)`, and a tabletop obstacle centered at $(x, y) = (0.33, 0.00)\text{ m}$ of height $0.18\text{ m}$ and radius $0.04\text{ m}$:

| State | $(q_0, q_1, q_2)\text{ [rad]}$ | Forward-Kinematics $p_{\text{ee}}\text{ [m]}$ | Physical Meaning |
| :--- | :--- | :--- | :--- |
| $s_0$ | $(0.00,\; 0.50,\; 0.80)$ | $(0.318,\; 0.000,\; 0.229)$ | Start pose directly above the obstacle ($z > 0.18\text{ m}$) |
| $s_1$ | $(0.20,\; 0.50,\; 0.80)$ | $(0.311,\; 0.063,\; 0.229)$ | Panned $+0.20\text{ rad}$ right, clear of obstacle |
| $s_2$ | $(0.00,\; 0.75,\; 0.80)$ | $(0.336,\; 0.000,\; 0.147)$ | Lowered into obstacle ($z < 0.18\text{ m}$): absorbing, $r = 0.0$ |
| $s_g$ | $(0.20,\; 0.75,\; 0.80)$ | $(0.329,\; 0.067,\; 0.147)$ | Goal pose beside obstacle: absorbing, $r = 1.0$ |

Available actions are $a_{\text{pan}}$ (`+0.20 rad` on `shoulder_pan`) and $a_{\text{lift}}$ (`+0.25 rad` on `shoulder_lift`) with success probability $0.80$ ($0.20$ stall):
- From $s_0$: $a_{\text{pan}} \to 0.8\,s_1 + 0.2\,s_0$ ($r = 0.20$); $a_{\text{lift}} \to 0.8\,s_2 + 0.2\,s_0$ ($r = 0.00$).
- From $s_1$: $a_{\text{pan}}$ hits the workspace boundary and stays at $s_1$ w.p. $1.0$ ($r = 0.10$); $a_{\text{lift}} \to 0.8\,s_g + 0.2\,s_1$ ($r = 0.50$).

**Iteration 0:** Initialize $V_0 = [0,\; 0,\; 0,\; 0]^\top$.

**Iteration 1 ($Q_1 = \mathcal{B}V_0$, $V_1 = \max_a Q_1$):** Since $V_0 = \mathbf{0}$, every backup reduces to $Q_1(s, a) = r(s, a)$:
- $Q_1(s_0, a_{\text{pan}}) = 0.20$, $Q_1(s_0, a_{\text{lift}}) = 0.00 \implies V_1(s_0) = 0.20$
- $Q_1(s_1, a_{\text{pan}}) = 0.10$, $Q_1(s_1, a_{\text{lift}}) = 0.50 \implies V_1(s_1) = 0.50$
- $V_1(s_2) = 0.00$, $V_1(s_g) = 1.00$. Thus $V_1 = [0.20,\; 0.50,\; 0.00,\; 1.00]^\top$ and $\|V_1 - V_0\|_\infty = 1.0000$.

**Iteration 2 ($Q_2 = \mathcal{B}V_1$):**
- $Q_2(s_0, a_{\text{pan}}) = 0.20 + 0.90\big(0.8(0.50) + 0.2(0.20)\big) = 0.20 + 0.90(0.44) = 0.5960$
- $Q_2(s_0, a_{\text{lift}}) = 0.00 + 0.90\big(0.8(0.00) + 0.2(0.20)\big) = 0.0360 \implies V_2(s_0) = 0.5960$
- $Q_2(s_1, a_{\text{pan}}) = 0.10 + 0.90(0.50) = 0.5500$
- $Q_2(s_1, a_{\text{lift}}) = 0.50 + 0.90\big(0.8(1.00) + 0.2(0.50)\big) = 0.50 + 0.90(0.90) = 1.3100 \implies V_2(s_1) = 1.3100$
- $V_2(s_2) = 0.00$, $V_2(s_g) = 1.00 + 0.90(1.00) = 1.9000$.
- Contraction check: $\|V_2 - V_1\|_\infty = |1.9000 - 1.0000| = 0.9000 = \gamma \|V_1 - V_0\|_\infty$.

**Iteration 3 ($Q_3 = \mathcal{B}V_2$):**
- $Q_3(s_0, a_{\text{pan}}) = 0.20 + 0.90\big(0.8(1.3100) + 0.2(0.5960)\big) = 1.2505$ (vs. $0.1073$ for $a_{\text{lift}}$)
- $Q_3(s_1, a_{\text{lift}}) = 0.50 + 0.90\big(0.8(1.9000) + 0.2(1.3100)\big) = 2.1038$ (vs. $1.2790$ for $a_{\text{pan}}$)
- $V_3 = [1.2505,\; 2.1038,\; 0.00,\; 2.7100]^\top$, and $\|V_3 - V_2\|_\infty = 0.8100 = \gamma^2 \|V_1 - V_0\|_\infty$.

The greedy policy $\pi_3(s_0) = a_{\text{pan}}$, $\pi_3(s_1) = a_{\text{lift}}$ already matches the optimal obstacle-avoidance path ($s_0 \xrightarrow{+\text{pan}} s_1 \xrightarrow{+\text{lift}} s_g$), converging asymptotically toward $V^* = [8.4890,\; 9.3902,\; 0.0000,\; 10.0000]^\top$.

---

### Example 3 — Runnable Python Implementation

Save and run this self-contained NumPy script to build the 441-state SO-101 obstacle-avoidance MDP, run Q-Value Iteration, verify the fixed-point solution against Exact Policy Evaluation $(I - \gamma P^{\pi^*})^{-1} R^{\pi^*}$, and inspect the resulting collision-free joint trajectory.

```python
import time
import numpy as np

LINK_LENGTHS = {
    "base_height": 0.115,
    "upper_arm": 0.116,
    "forearm": 0.135,
    "wrist_to_tip": 0.134,
}


def so101_forward_kinematics(q: np.ndarray) -> np.ndarray:
    """Compute 3D end-effector position (x, y, z) in meters from 6-DOF joint angles q."""
    pan, lift, elbow, wrist_f, _, _ = q
    l1, l2, l3, z0 = (
        LINK_LENGTHS["upper_arm"],
        LINK_LENGTHS["forearm"],
        LINK_LENGTHS["wrist_to_tip"],
        LINK_LENGTHS["base_height"],
    )
    theta1, theta2, theta3 = lift, lift + elbow, lift + elbow + wrist_f
    r = l1 * np.sin(theta1) + l2 * np.sin(theta2) + l3 * np.sin(theta3)
    z = z0 + l1 * np.cos(theta1) + l2 * np.cos(theta2) + l3 * np.cos(theta3)
    return np.array([r * np.cos(pan), r * np.sin(pan), z], dtype=np.float64)


def build_so101_grid_mdp(grid_shape=(9, 7, 7), gamma: float = 0.90, p_success: float = 0.85):
    """Build discretized (shoulder_pan, shoulder_lift, elbow_flex) reaching MDP with obstacle."""
    n_pan, n_lift, n_elbow = grid_shape
    pan_vals = np.linspace(-0.80, 0.80, n_pan)
    lift_vals = np.linspace(0.05, 0.95, n_lift)
    elbow_vals = np.linspace(0.35, 1.25, n_elbow)
    wrist_flex, wrist_roll, gripper = 0.45, 0.0, 1.20

    target_ee = np.array([0.24, 0.14, 0.05], dtype=np.float64)
    obs_xy, obs_radius, obs_height = np.array([0.22, 0.00]), 0.055, 0.15

    n_states = n_pan * n_lift * n_elbow
    action_deltas = np.array(
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.int64,
    )
    n_actions = len(action_deltas)

    def idx_to_tuple(s: int):
        i = s // (n_lift * n_elbow)
        rem = s % (n_lift * n_elbow)
        return i, rem // n_elbow, rem % n_elbow

    def tuple_to_idx(i: int, j: int, k: int) -> int:
        return (i * n_lift + j) * n_elbow + k

    ee_positions = np.zeros((n_states, 3), dtype=np.float64)
    q_table = np.zeros((n_states, 6), dtype=np.float64)
    is_collision = np.zeros(n_states, dtype=bool)
    is_goal = np.zeros(n_states, dtype=bool)

    for s in range(n_states):
        i, j, k = idx_to_tuple(s)
        q = np.array([pan_vals[i], lift_vals[j], elbow_vals[k], wrist_flex, wrist_roll, gripper])
        q_table[s] = q
        ee = so101_forward_kinematics(q)
        ee_positions[s] = ee
        table_hit = ee[2] < 0.015
        obs_hit = (np.linalg.norm(ee[:2] - obs_xy) < obs_radius) and (ee[2] < obs_height)
        is_collision[s] = table_hit or obs_hit
        is_goal[s] = (not is_collision[s]) and (np.linalg.norm(ee - target_ee) < 0.055)

    P = np.zeros((n_states, n_actions, n_states), dtype=np.float64)
    R = np.zeros((n_states, n_actions), dtype=np.float64)
    dists = np.linalg.norm(ee_positions - target_ee, axis=1)
    max_dist = float(np.max(dists)) + 1e-8

    for s in range(n_states):
        if is_goal[s]:
            P[s, :, s], R[s, :] = 1.0, 1.0
            continue
        if is_collision[s]:
            P[s, :, s], R[s, :] = 1.0, 0.0
            continue
        i, j, k = idx_to_tuple(s)
        for a, (di, dj, dk) in enumerate(action_deltas):
            ni = int(np.clip(i + di, 0, n_pan - 1))
            nj = int(np.clip(j + dj, 0, n_lift - 1))
            nk = int(np.clip(k + dk, 0, n_elbow - 1))
            s_next = tuple_to_idx(ni, nj, nk)
            if a == 0:
                P[s, a, s] = 1.0
            else:
                P[s, a, s_next] += p_success
                P[s, a, s] += 1.0 - p_success
            progress = 0.25 * (1.0 - dists[s_next] / max_dist)
            R[s, a] = 0.0 if is_collision[s_next] else (0.95 if is_goal[s_next] else progress)

    return {
        "P": P, "R": R, "gamma": gamma, "q_table": q_table,
        "ee_positions": ee_positions, "is_goal": is_goal, "is_collision": is_collision,
        "tuple_to_idx": tuple_to_idx, "target_ee": target_ee,
    }


def value_iteration(P: np.ndarray, R: np.ndarray, gamma: float = 0.90, tol: float = 1e-7, max_iter: int = 500):
    """Run Q-Value Iteration: Q_{k+1} = B Q_k until ||Q_{k+1} - Q_k||_inf < tol."""
    n_states, n_actions, _ = P.shape
    Q = np.zeros((n_states, n_actions), dtype=np.float64)
    residuals = []
    for _ in range(max_iter):
        V = np.max(Q, axis=1)
        Q_next = R + gamma * np.einsum("sat,t->sa", P, V)
        delta = float(np.max(np.abs(Q_next - Q)))
        residuals.append(delta)
        Q = Q_next
        if delta < tol:
            break
    return Q, np.max(Q, axis=1), np.argmax(Q, axis=1), residuals


def exact_policy_evaluation(P: np.ndarray, R: np.ndarray, pi: np.ndarray, gamma: float = 0.90) -> np.ndarray:
    """Solve (I - gamma * P^pi) V^pi = R^pi in O(|S|^3)."""
    idx = np.arange(P.shape[0])
    return np.linalg.solve(np.eye(P.shape[0]) - gamma * P[idx, pi, :], R[idx, pi])


if __name__ == "__main__":
    mdp = build_so101_grid_mdp(grid_shape=(9, 7, 7), gamma=0.90, p_success=0.85)
    P, R, gamma = mdp["P"], mdp["R"], mdp["gamma"]

    t0 = time.perf_counter()
    Q_star, V_star, pi_star, residuals = value_iteration(P, R, gamma=gamma, tol=1e-7)
    t_vi = (time.perf_counter() - t0) * 1000
    V_exact = exact_policy_evaluation(P, R, pi_star, gamma=gamma)

    print(f"Grid: {P.shape[0]} states, {mdp['is_goal'].sum()} goals, {mdp['is_collision'].sum()} collisions")
    print(f"VI converged in {len(residuals)} iters ({t_vi:.1f} ms); ||V_VI - V_exact||_inf = {np.max(np.abs(V_star - V_exact)):.2e}")

    action_names = ["hold", "+pan", "-pan", "+lift", "-lift", "+elbow", "-elbow"]
    s = mdp["tuple_to_idx"](1, 2, 3)  # Start: shoulder_pan=-0.60, shoulder_lift=0.35, elbow_flex=0.80
    for step in range(20):
        a = int(pi_star[s])
        s_next = int(np.argmax(P[s, a]))
        print(f"step {step:02d}: q[:3]={np.round(mdp['q_table'][s, :3], 2)} -> {action_names[a]:6s} -> ee={np.round(mdp['ee_positions'][s_next], 3)}")
        s = s_next
        if mdp["is_goal"][s]:
            print(f"Reached target {mdp['target_ee']} in {step + 1} steps!")
            break
```

Running this script produces:
- Convergence in **154 iterations** (~83 ms) with contraction ratio $\le 0.9000$ and $\|V_{\text{VI}} - V^{\pi^*}_{\text{exact}}\|_\infty = 8.98 \times 10^{-7}$.
- A **10-step collision-free trajectory** starting at $q[:3] = (-0.60, 0.35, 0.80)\text{ rad}$ (`ee = [0.245, -0.168, 0.275] m`): the arm pans past $y = 0$ at $z \ge 0.229\text{ m}$ (safely clearing the $0.15\text{ m}$ tabletop obstacle), then lowers via `+lift` and `+elbow` to `ee = [0.282, 0.119, 0.058] m`.

---

### Example 4 — Algorithm Comparison & Bridge to LeRobot / `gym_hil`

How do **Exact Policy Evaluation**, **Iterative Policy Evaluation**, and **Value Iteration** scale as we refine the SO-101 joint grid? Below are measured runtimes on the Example 3 environment ($\gamma = 0.90$, tolerance $10^{-6}$):

| Grid `(pan, lift, elbow)` | States $|\mathcal{S}|$ | Exact PE $(I - \gamma P^{\pi^*})^{-1}R^{\pi^*}$ ($O(|\mathcal{S}|^3)$) | Iterative PE $\mathcal{B}^{\pi^*}$ ($O(|\mathcal{S}|^2 \ln\frac{1}{\epsilon})$) | Value Iteration $\mathcal{B}Q$ ($O(|\mathcal{S}|^2 |\mathcal{A}|)$/sweep) |
| :---: | :---: | :---: | :---: | :---: |
| `(5, 5, 5)` | $125$ | $0.39\text{ ms}$ | $0.96\text{ ms}$ (133 iters) | $9.3\text{ ms}$ (133 iters) |
| `(7, 7, 7)` | $343$ | $2.56\text{ ms}$ | $3.04\text{ ms}$ (133 iters) | $39.3\text{ ms}$ (133 iters) |
| `(9, 7, 7)` | $441$ | $2.62\text{ ms}$ | $3.98\text{ ms}$ (133 iters) | $63.2\text{ ms}$ (133 iters) |
| `(11, 9, 9)` | $891$ | $16.88\text{ ms}$ | $13.79\text{ ms}$ (133 iters) | $280.8\text{ ms}$ (133 iters) |

**Key Observations & LeRobot Bridge:**
1. **Cubic vs. Quadratic Crossover:** At $|\mathcal{S}| = 891$, `ExactPE` ($O(|\mathcal{S}|^3)$) already loses to `IterPE` ($O(|\mathcal{S}|^2 \ln(1/\epsilon))$). If you discretized all 6 SO-101 joints (`shoulder_pan` through `gripper`) at 10 bins each ($|\mathcal{S}| = 10^6$), exact matrix inversion would require $\sim 10^{18}$ operations!
2. **Real-World LeRobot Deployment (`gym_hil` & HIL-SERL):** On a physical `so101_follower`, tabular Value Iteration on `(shoulder_pan, shoulder_lift, elbow_flex)` provides a **fast, verified safety-prior planner** (computing $V^*$ offline in $< 0.1\text{ s}$) for collision-free approach corridors, while `lerobot` **HIL-SERL** (Soft Actor-Critic + `so101_leader` human interventions in `gym_hil`) replaces the tabular $Q$-table with neural networks to scale to continuous 6-DOF states and camera pixels—still relying on the same Bellman Optimality contraction intuition for critic targets $r + \gamma \max_{a'} Q_{\text{target}}(s', a')$.

---

### Example 5 — Exact Policy Evaluation vs. Off-Manifold $Q_t \ne Q^{\pi_t}$ on a 20 Hz SO-101 Lift Corridor

Consider a 3-state `shoulder_lift` ($q_1$) corridor executed at **$20\text{ Hz}$** ($\Delta t = 0.05\text{ s}$, step size $\Delta q_1 = +0.05\text{ rad}$), with remaining joints held at `shoulder_pan = 0.00 rad`, `elbow_flex = 0.80 rad`, `wrist_flex = 0.45 rad`, `wrist_roll = 0.00 rad`, and `gripper = 1.20 rad`. Using $\gamma = 0.80$ ($1 - \gamma = 0.20$) and 12V Feetech STS3215 load telemetry $\tau_{\text{load}} \in [0, 1000]$ (where $1000$ equals $30\text{ kg}\cdot\text{cm}$ stall torque):

| State | `shoulder_lift` $q_1\text{ [rad]}$ | 12V STS3215 Load $\tau_{\text{load}}$ | Physical Meaning |
| :--- | :---: | :---: | :--- |
| $s_0$ | $0.20$ | $240$ ($24\%$) | Safe hover pose above jig |
| $s_1$ | $0.25$ | $310$ ($31\%$) | Lower hover pose; safe if held, risky if lowered further |
| $s_2$ | $0.30$ | $840$ ($84\%$) | Fixture contact ($> 80\%$ stall limit): absorbing fault, $r = 0.00$ |

Available actions are $a_{\text{hold}}$ ($\Delta q_1 = 0.00\text{ rad}$) and $a_{\text{step}}$ ($\Delta q_1 = +0.05\text{ rad}$ at $20\text{ Hz}$):
- From $s_0$: $a_{\text{hold}}$ stays at $s_0$ w.p. $1.0$ ($r = 0.40$); $a_{\text{step}}$ moves to $s_1$ w.p. $0.80$ and stalls at $s_0$ w.p. $0.20$ ($r = 0.50$, higher immediate progress shaping).
- From $s_1$: $a_{\text{hold}}$ stays at $s_1$ w.p. $1.0$ ($r = 0.20$); $a_{\text{step}}$ hits $s_2$ w.p. $0.80$ and stalls at $s_1$ w.p. $0.20$ ($r = 0.00$).
- From $s_2$: both actions remain at $s_2$ w.p. $1.0$ ($r = 0.00$).

**1. Early Value Iteration Sweeps ($Q_0 = \mathbf{0}$):**
- **Iteration 1:** $Q_1 = \begin{bmatrix} 0.40 & 0.50 \\ 0.20 & 0.00 \\ 0.00 & 0.00 \end{bmatrix}$, so $\delta_1 = \|Q_1 - Q_0\|_\infty = 0.5000$. The greedy policy is $\pi_1 = [a_{\text{step}},\; a_{\text{hold}},\; a_{\text{hold}}]^\top$ because $0.50 > 0.40$ at $s_0$.
- **Exact Policy Evaluation of $\pi_1$:** What is the *true* infinite-horizon return $V^{\pi_1} = (I - \gamma P^{\pi_1})^{-1} R^{\pi_1}$ of deploying $\pi_1$?
  $$I - 0.80 P^{\pi_1} = \begin{bmatrix} 1 - 0.80(0.20) & -0.80(0.80) & 0 \\ 0 & 1 - 0.80(1.0) & 0 \\ 0 & 0 & 1 - 0.80(1.0) \end{bmatrix} = \begin{bmatrix} 0.84 & -0.64 & 0 \\ 0 & 0.20 & 0 \\ 0 & 0 & 0.20 \end{bmatrix}, \qquad R^{\pi_1} = \begin{bmatrix} 0.50 \\ 0.20 \\ 0.00 \end{bmatrix}$$
  Back-substitution gives $V^{\pi_1}(s_2) = 0.00$, $V^{\pi_1}(s_1) = \frac{0.20}{0.20} = 1.00$, and:
  $$V^{\pi_1}(s_0) = \frac{0.50 + 0.64(1.00)}{0.84} = \frac{1.14}{0.84} = \frac{19}{14} \approx 1.3571$$
  Notice two things: (a) $Q_1(s_0, a_{\text{step}}) = 0.50 \ne Q^{\pi_1}(s_0, a_{\text{step}}) = \frac{19}{14}$, and (b) $\pi_1(s_0) = a_{\text{step}}$ is **suboptimal** because $a_{\text{hold}}$ achieves $V^*(s_0) = \frac{0.40}{1 - 0.80} = 2.00$, leaving a suboptimality gap $\|V^* - V^{\pi_1}\|_\infty = 2.00 - \frac{19}{14} = \frac{9}{14} \approx 0.6429$ (bounded below the conservative a posteriori bound $\frac{2(0.80)}{0.20^2}\delta_1 = 40 \times 0.50 = 20.00$).

- **Iteration 2:** With $V_1 = [0.50,\; 0.20,\; 0.00]^\top$:
  - $Q_2(s_0, a_{\text{hold}}) = 0.40 + 0.80(0.50) = 0.8000$
  - $Q_2(s_0, a_{\text{step}}) = 0.50 + 0.80(0.80 \cdot 0.20 + 0.20 \cdot 0.50) = 0.50 + 0.80(0.26) = 0.7080$
  - $Q_2(s_1, a_{\text{hold}}) = 0.20 + 0.80(0.20) = 0.3600$, $\quad Q_2(s_1, a_{\text{step}}) = 0.00 + 0.80(0.80 \cdot 0.00 + 0.20 \cdot 0.20) = 0.0320$
  Now $\delta_2 = \|Q_2 - Q_1\|_\infty = |0.8000 - 0.4000| = 0.4000 = 0.80\,\delta_1$. The greedy policy switches to $\pi_2 = [a_{\text{hold}},\; a_{\text{hold}},\; a_{\text{hold}}]^\top = \pi^*$ ($V^{\pi_2} = V^* = [2.00,\; 1.00,\; 0.00]^\top$), yet **off-manifold** $Q_2(s_0, a_{\text{hold}}) = 0.8000$ still differs substantially from $Q^{\pi_2}(s_0, a_{\text{hold}}) = Q^*(s_0, a_{\text{hold}}) = 2.0000$.

- **Iteration 3:** $Q_3(s_0, a_{\text{hold}}) = 0.40 + 0.80(0.80) = 1.0400$, $Q_3(s_0, a_{\text{step}}) = 0.50 + 0.80(0.80 \cdot 0.36 + 0.20 \cdot 0.80) = 0.8584$, $Q_3(s_1, a_{\text{hold}}) = 0.4880$, $Q_3(s_1, a_{\text{step}}) = 0.0576$, giving $\delta_3 = 0.2400 < 0.80\,\delta_2 = 0.3200$ as $Q_t$ converges geometrically to $Q^* = \begin{bmatrix} 2.00 & 1.46 \\ 1.00 & 0.16 \\ 0.00 & 0.00 \end{bmatrix}$.

---

### Example 6 — Reward Normalization & $\epsilon$-Optimality Budget for a 20 Hz SO-101 Wrist-Gripper Approach

Suppose we align `wrist_flex` and close `gripper` at **$20\text{ Hz}$** ($\Delta t = 0.05\text{ s}$, $|\Delta q_j| \le 0.05\text{ rad}$) while holding `shoulder_pan`, `shoulder_lift`, `elbow_flex`, and `wrist_roll` fixed. A raw reward penalizes 12V Feetech STS3215 servo load $\tau_{\text{load}} \in [0, 1000]$:

$$r_{\text{raw}}(s, a) = r_{\text{task}}(s, a) - 0.50 \cdot \frac{\tau_{\text{load}}(s, a)}{1000} \in [-0.50,\; +1.50]$$

with $r_{\min} = -0.50$, $r_{\max} = +1.50$ ($\Delta r = r_{\max} - r_{\min} = 2.00$), and $\gamma = 0.90$ (effective horizon $\frac{1}{1-\gamma} = 10$ steps $= 0.50\text{ s}$ at $20\text{ Hz}$).

1. **Affine Normalization to $[0, 1]$:** Consider two states: $s_{\text{approach}}$ (`wrist_flex = 0.40 rad`, `gripper = 1.20 rad`) and absorbing target $s_{\text{grasp}}$ (`wrist_flex = 0.45 rad`, `gripper = 0.35 rad`):
   - From $s_{\text{approach}}$: $a_{\text{hold}}$ keeps $\tau_{\text{load}} = 120$, $r_{\text{task}} = 0.10 \implies r_{\text{raw}} = 0.10 - 0.50(0.12) = 0.04$; $a_{\text{close}}$ ($\Delta q_{\text{wrist\_flex}} = +0.05\text{ rad}$, $\Delta q_{\text{gripper}} = -0.05\text{ rad}$) reaches $s_{\text{grasp}}$ w.p. $0.90$ (stalls w.p. $0.10$) with transient load $\tau_{\text{load}} = 680$, $r_{\text{task}} = 1.40 \implies r_{\text{raw}} = 1.40 - 0.50(0.68) = 1.06$.
   - From $s_{\text{grasp}}$ (absorbing): both actions hold with $\tau_{\text{load}} = 200$, $r_{\text{task}} = 1.50 \implies r_{\text{raw}} = 1.50 - 0.50(0.20) = 1.40$.

   Normalizing via $r(s, a) = \frac{r_{\text{raw}}(s, a) - (-0.50)}{2.00}$ maps $R_{\text{raw}} = \begin{bmatrix} 0.04 & 1.06 \\ 1.40 & 1.40 \end{bmatrix}$ to $R = \begin{bmatrix} 0.27 & 0.78 \\ 0.95 & 0.95 \end{bmatrix} \in [0, 1]^{2 \times 2}$, bounding $V(s) \in [0,\; 10.00]$ (and $V_{\text{raw}}(s) = 2.00\,V(s) - 5.00 \in [-5.00,\; +15.00]$).

2. **Exact Two-Sweep Contraction Check ($Q_0 = \mathbf{0}$):**
   - **Sweep 1:** $Q_1 = \begin{bmatrix} 0.2700 & 0.7800 \\ 0.9500 & 0.9500 \end{bmatrix}$, $\delta_1 = \|Q_1 - Q_0\|_\infty = 0.9500$.
   - **Sweep 2:** With $V_1 = [0.7800,\; 0.9500]^\top$:
     - $Q_2(s_{\text{approach}}, a_{\text{hold}}) = 0.27 + 0.90(0.78) = 0.9720$
     - $Q_2(s_{\text{approach}}, a_{\text{close}}) = 0.78 + 0.90\big(0.90(0.95) + 0.10(0.78)\big) = 0.78 + 0.90(0.933) = 1.6197$
     - $Q_2(s_{\text{grasp}}, \cdot) = 0.95 + 0.90(0.95) = 1.8050$
     Thus $\delta_2 = |1.8050 - 0.9500| = 0.8550$, giving exact contraction ratio $\frac{\delta_2}{\delta_1} = \frac{0.8550}{0.9500} = 0.9000 = \gamma$.
   - **Sweep 3:** $\delta_3 = 0.90 \times 0.8550 = 0.7695$, converging to $V^* = \left[\frac{1695}{182},\; 9.50\right]^\top \approx [9.3132,\; 9.5000]^\top$, which unscales to $V^*_{\text{raw}} = 2.00\,V^* - 5.00 = \left[\frac{1240}{91},\; 14.00\right]^\top \approx [13.6264,\; 14.0000]^\top$.

3. **A Priori vs. A Posteriori Iteration Budget ($\epsilon_{\text{raw}} = 0.04$):**
   A suboptimality tolerance of $\epsilon_{\text{raw}} = 0.04$ corresponds to $\epsilon = \frac{0.04}{2.00} = 0.02$ in normalized units:
   - **A priori sweep count:** $i \ge \frac{\ln\!\big(\frac{2}{0.02 \times 0.10^2}\big)}{\ln(1/0.90)} = \frac{\ln(10{,}000)}{\ln(10/9)} \approx \frac{9.21034}{0.10536} \approx 87.42 \implies i = 88\text{ sweeps}$.
   - **A posteriori residual threshold:** Stopping as soon as $\|Q_{i+1} - Q_i\|_\infty \le \delta = \frac{\epsilon(1-\gamma)^2}{2\gamma} = \frac{0.02 \times 0.01}{1.80} = \frac{1}{9000} \approx 1.111 \times 10^{-4}$ (or $\delta_{\text{raw}} = 2.222 \times 10^{-4}$) certifies $\|V^* - V^{\pi_{i+1}}\|_\infty \le 0.02$ ($\|V^*_{\text{raw}} - V^{\pi_{i+1}}_{\text{raw}}\|_\infty \le 0.04$).

---

### Example 7 — Runnable PyTorch Implementation (Vectorized Value Iteration & Contraction Ratio Verifier on SO-101 Grid)

This self-contained PyTorch script vectorizes the 3-DOF SO-101 forward kinematics and transition tensor across all 6 named joints (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`), runs batched `torch.matmul` Bellman backups, verifies the empirical $\gamma$-contraction ratio, checks the Singh–Yee a posteriori bound against `torch.linalg.solve`, confirms the early off-manifold gap $V_3 \ne V^{\pi_3}$, and subdivides the winning trajectory into $\le 0.05\text{ rad}$ commands at $20\text{ Hz}$.

```python
import time
import torch

JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

LINK_LENGTHS = {
    "base_height": 0.115,
    "upper_arm": 0.116,
    "forearm": 0.135,
    "wrist_to_tip": 0.134,
}


def so101_fk_batch(q: torch.Tensor) -> torch.Tensor:
    """Vectorized 3D end-effector position (x, y, z) [m] for batch q of shape (N, 6)."""
    pan, lift, elbow, wrist_f = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    l1, l2, l3, z0 = (
        LINK_LENGTHS["upper_arm"],
        LINK_LENGTHS["forearm"],
        LINK_LENGTHS["wrist_to_tip"],
        LINK_LENGTHS["base_height"],
    )
    theta1, theta2, theta3 = lift, lift + elbow, lift + elbow + wrist_f
    r = l1 * torch.sin(theta1) + l2 * torch.sin(theta2) + l3 * torch.sin(theta3)
    z = z0 + l1 * torch.cos(theta1) + l2 * torch.cos(theta2) + l3 * torch.cos(theta3)
    return torch.stack((r * torch.cos(pan), r * torch.sin(pan), z), dim=-1)


def build_so101_grid_torch(
    grid_shape=(9, 7, 7),
    gamma: float = 0.90,
    p_success: float = 0.85,
    device: str = "cpu",
):
    """Build vectorized SO-101 reaching MDP tensors (P, R) in PyTorch."""
    dtype = torch.float64
    n_pan, n_lift, n_elbow = grid_shape
    n_states = n_pan * n_lift * n_elbow

    pan_vals = torch.linspace(-0.80, 0.80, n_pan, dtype=dtype, device=device)
    lift_vals = torch.linspace(0.05, 0.95, n_lift, dtype=dtype, device=device)
    elbow_vals = torch.linspace(0.35, 1.25, n_elbow, dtype=dtype, device=device)

    g_pan, g_lift, g_elbow = torch.meshgrid(pan_vals, lift_vals, elbow_vals, indexing="ij")
    q_table = torch.zeros((n_states, 6), dtype=dtype, device=device)
    q_table[:, 0] = g_pan.reshape(-1)   # shoulder_pan
    q_table[:, 1] = g_lift.reshape(-1)  # shoulder_lift
    q_table[:, 2] = g_elbow.reshape(-1) # elbow_flex
    q_table[:, 3] = 0.45                # wrist_flex
    q_table[:, 4] = 0.00                # wrist_roll
    q_table[:, 5] = 1.20                # gripper

    ee_pos = so101_fk_batch(q_table)
    target_ee = torch.tensor([0.24, 0.14, 0.05], dtype=dtype, device=device)
    obs_xy = torch.tensor([0.22, 0.00], dtype=dtype, device=device)

    table_hit = ee_pos[:, 2] < 0.015
    obs_hit = (torch.linalg.norm(ee_pos[:, :2] - obs_xy, dim=-1) < 0.055) & (ee_pos[:, 2] < 0.15)
    is_collision = table_hit | obs_hit
    dists = torch.linalg.norm(ee_pos - target_ee, dim=-1)
    is_goal = (~is_collision) & (dists < 0.055)

    action_deltas = torch.tensor(
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=torch.long,
        device=device,
    )
    n_actions = action_deltas.shape[0]

    idx = torch.arange(n_states, device=device)
    ii = idx // (n_lift * n_elbow)
    jj = (idx % (n_lift * n_elbow)) // n_elbow
    kk = idx % n_elbow

    ni = torch.clamp(ii[:, None] + action_deltas[None, :, 0], 0, n_pan - 1)
    nj = torch.clamp(jj[:, None] + action_deltas[None, :, 1], 0, n_lift - 1)
    nk = torch.clamp(kk[:, None] + action_deltas[None, :, 2], 0, n_elbow - 1)
    s_next = (ni * n_lift + nj) * n_elbow + nk

    P = torch.zeros((n_states, n_actions, n_states), dtype=dtype, device=device)
    s_grid = idx[:, None].expand(n_states, n_actions)
    a_grid = torch.arange(n_actions, device=device)[None, :].expand(n_states, n_actions)

    P[s_grid[:, 1:], a_grid[:, 1:], s_next[:, 1:]] += p_success
    P[s_grid[:, 1:], a_grid[:, 1:], s_grid[:, 1:]] += 1.0 - p_success
    P[idx, 0, idx] = 1.0

    max_dist = dists.max() + 1e-8
    progress = 0.25 * (1.0 - dists[s_next] / max_dist)
    R = torch.where(
        is_collision[s_next],
        torch.zeros_like(progress),
        torch.where(is_goal[s_next], torch.full_like(progress, 0.95), progress),
    )

    absorbing = is_goal | is_collision
    abs_idx = idx[absorbing]
    P[abs_idx] = 0.0
    P[abs_idx, :, abs_idx] = 1.0
    R[is_goal] = 1.0
    R[is_collision] = 0.0
    assert torch.allclose(P.sum(dim=-1), torch.ones((n_states, n_actions), dtype=dtype, device=device))

    return {
        "P": P, "R": R, "gamma": gamma, "q_table": q_table,
        "ee_pos": ee_pos, "is_goal": is_goal, "is_collision": is_collision, "target_ee": target_ee,
    }


def exact_policy_eval_torch(P: torch.Tensor, R: torch.Tensor, pi: torch.Tensor, gamma: float) -> torch.Tensor:
    """Solve (I - gamma * P^pi) V^pi = R^pi using torch.linalg.solve."""
    n_states = P.shape[0]
    idx = torch.arange(n_states, device=P.device)
    eye = torch.eye(n_states, dtype=P.dtype, device=P.device)
    return torch.linalg.solve(eye - gamma * P[idx, pi, :], R[idx, pi])


def vectorized_vi_with_verifier(P: torch.Tensor, R: torch.Tensor, gamma: float = 0.90, tol: float = 1e-7, max_iter: int = 500):
    """Run vectorized PyTorch Value Iteration and verify contraction, stopping bounds, and Q_t vs Q^{pi_t}."""
    n_states, n_actions, _ = P.shape
    Q = torch.zeros((n_states, n_actions), dtype=P.dtype, device=P.device)
    deltas, ratios = [], []
    early_gap = None

    for k in range(1, max_iter + 1):
        V = Q.max(dim=1).values
        Q_next = R + gamma * torch.matmul(P, V)
        delta = float((Q_next - Q).abs().max().item())
        deltas.append(delta)
        if len(deltas) >= 2 and deltas[-2] > 0.0:
            ratios.append(delta / deltas[-2])

        if k == 3:
            pi_3 = Q_next.argmax(dim=1)
            V_pi_3 = exact_policy_eval_torch(P, R, pi_3, gamma)
            early_gap = float((Q_next.max(dim=1).values - V_pi_3).abs().max().item())

        Q = Q_next
        if delta < tol:
            break

    V_vi = Q.max(dim=1).values
    pi_vi = Q.argmax(dim=1)
    V_exact = exact_policy_eval_torch(P, R, pi_vi, gamma)
    fp_residual = float(((R + gamma * torch.matmul(P, V_vi)) - Q).abs().max().item())
    singh_yee_bound = (2.0 * gamma / ((1.0 - gamma) ** 2)) * deltas[-1]
    actual_eval_gap = float((V_exact - V_vi).abs().max().item())

    return {
        "Q": Q, "V_vi": V_vi, "V_exact": V_exact, "pi_vi": pi_vi,
        "deltas": deltas, "max_ratio": max(ratios), "fp_residual": fp_residual,
        "singh_yee_bound": singh_yee_bound, "actual_eval_gap": actual_eval_gap, "early_gap_t3": early_gap,
    }


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mdp = build_so101_grid_torch(grid_shape=(9, 7, 7), gamma=0.90, p_success=0.85, device=device)
    P, R, gamma = mdp["P"], mdp["R"], mdp["gamma"]

    t0 = time.perf_counter()
    res = vectorized_vi_with_verifier(P, R, gamma=gamma, tol=1e-7)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print(f"Device: {device} | States: {P.shape[0]} | Joints: {JOINT_NAMES}")
    print(f"Sweeps: {len(res['deltas'])} in {elapsed_ms:.2f} ms | Max contraction ratio: {res['max_ratio']:.6f} (<= {gamma:.2f})")
    print(f"Fixed-point residual ||BQ - Q||_inf: {res['fp_residual']:.2e}")
    print(f"Early off-manifold gap at t=3 ||V_3 - V^{{pi_3}}||_inf: {res['early_gap_t3']:.4f}")
    print(f"Final ||V_vi - V^{{pi*}}_{{exact}}||_inf: {res['actual_eval_gap']:.2e} (Singh-Yee bound <= {res['singh_yee_bound']:.2e})")

    action_labels = ["hold", "+shoulder_pan", "-shoulder_pan", "+shoulder_lift", "-shoulder_lift", "+elbow_flex", "-elbow_flex"]
    s = (1 * 7 + 2) * 7 + 3  # (-0.60, 0.35, 0.80) rad
    micro_steps = 0
    for step in range(20):
        a = int(res["pi_vi"][s].item())
        s_next = int(P[s, a].argmax().item())
        dq = mdp["q_table"][s_next] - mdp["q_table"][s]
        n_sub = max(1, int(torch.ceil(dq.abs().max() / 0.05 - 1e-9).item()))
        micro_steps += n_sub
        print(
            f"step {step:02d} ({action_labels[a]:14s}, {n_sub}x 20Hz substeps): "
            f"q={mdp['q_table'][s].numpy().round(2)} -> ee={mdp['ee_pos'][s_next].numpy().round(3)}"
        )
        s = s_next
        if mdp["is_goal"][s]:
            print(f"Goal reached in {step + 1} grid steps ({micro_steps} smooth 20 Hz commands = {micro_steps * 0.05:.2f} s)!")
            break
```

Running this PyTorch script on CPU confirms:
- **154 sweeps in ~39 ms** with maximum empirical contraction ratio `0.900000` ($\le \gamma = 0.90$) and fixed-point residual $\|\mathcal{B}Q - Q\|_\infty = 8.98 \times 10^{-8}$.
- **Early off-manifold check ($t = 3$):** $\|V_3 - V^{\pi_3}\|_\infty = 7.2900$, whereas at convergence $\|V_{\text{VI}} - V^{\pi^*}_{\text{exact}}\|_\infty = 8.98 \times 10^{-7}$ (well inside the Singh–Yee a posteriori certificate $\le 1.80 \times 10^{-5}$).
- **Smooth 20 Hz trajectory:** The 10-step obstacle-clearing joint path subdivides into **35 micro-steps** ($\le 0.05\text{ rad}$ each, $1.75\text{ s}$ total execution time at $20\text{ Hz}$).

---

## 4. SO-101 Hardware Safety & Practical Tips

When transferring a Value Iteration policy onto a physical `so101_follower` arm:

1. **Subdivide Coarse Grid Steps for Servo Smoothness:** Our Example 3 grid used $\Delta q_0 = 0.20\text{ rad}$ and $\Delta q_{1,2} = 0.15\text{ rad}$ to keep $|\mathcal{S}|$ compact, whereas real SO-101 safety rules require $|\Delta q_j| \le 0.05\text{ rad}$ ($\approx 2.9^\circ$) per step at $20\text{ Hz}$. Interpolate each grid transition into 3–4 micro-steps of $\le 0.05\text{ rad}$ before sending `q_cmd` to the Feetech STS3215 bus so the arm never jerks or triggers stall current spikes.
2. **Wait for Convergence Before Deploying $\pi_i$:** Because $Q_i \ne Q^{\pi_i}$ before convergence, premature policy extraction can produce oscillatory ("chattering") actions near obstacle boundaries, rapidly heating the `shoulder_lift` and `elbow_flex` STS3215 servos under gravity load. Always enforce the $\epsilon$-suboptimality bound (or $\|Q_{i+1} - Q_i\|_\infty < 10^{-5}$) before running on hardware.
3. **Monitor Telemetry & Enforce Hard Workspace Limits:** Keep the runtime $z \ge 0.015\text{ m}$ tabletop floor and $r \le 0.46\text{ m}$ radial guard active in your follower controller, pause episodes if any STS3215 servo exceeds $60^\circ\text{C}$ or $80\%$ stall torque, and keep a 12V E-stop switch within reach.

---

## 5. Hands-On Exercises

### Exercise 1 — Suboptimality Bound & Iteration Count
Suppose an SO-101 discrete reaching MDP has normalized rewards $r(s, a) \in [0, 1]$ and discount factor $\gamma = 0.90$. Starting from $Q_0 = \mathbf{0}$, what is the minimum number of Value Iteration sweeps $i$ guaranteed by the theoretical bound to achieve $\|V^* - V^{\pi_i}\|_\infty \le \epsilon = 0.05$? How does this change if $\gamma = 0.95$?

<details>
<summary>Solution</summary>

Using the Value Iteration $\epsilon$-suboptimality bound $i \ge \frac{\ln\big(\frac{2}{\epsilon (1-\gamma)^2}\big)}{\ln(1/\gamma)}$:

1. For $\gamma = 0.90$, $(1-\gamma)^2 = 0.01$ and $\epsilon = 0.05$:
   $$i \ge \frac{\ln\big(\frac{2}{0.05 \times 0.01}\big)}{\ln(1/0.90)} = \frac{\ln(4000)}{0.10536} \approx \frac{8.29405}{0.10536} \approx 78.72 \implies i = 79\text{ iterations}.$$
2. For $\gamma = 0.95$, $(1-\gamma)^2 = 0.0025$:
   $$i \ge \frac{\ln\big(\frac{2}{0.05 \times 0.0025}\big)}{\ln(1/0.95)} = \frac{\ln(16000)}{0.05129} \approx \frac{9.68034}{0.05129} \approx 188.73 \implies i = 189\text{ iterations}.$$
Notice how increasing $\gamma$ from $0.90$ to $0.95$ doubles the effective horizon $\frac{1}{1-\gamma}$ and more than doubles the worst-case iteration requirement.

</details>

### Exercise 2 — Hand Backup with a Different Discount Factor
Recompute Iteration 2 of **Example 2** ($s_0, s_1, s_2, s_g$) using $\gamma = 0.50$ instead of $\gamma = 0.90$, starting from $V_0 = \mathbf{0}$. Verify that $\|V_2 - V_1\|_\infty \le 0.50 \|V_1 - V_0\|_\infty$ and check whether $\pi_2(s_0)$ changes.

<details>
<summary>Solution</summary>

1. **Iteration 1:** $V_1 = [0.20,\; 0.50,\; 0.00,\; 1.00]^\top$ (unchanged, since $V_0 = \mathbf{0}$), and $\|V_1 - V_0\|_\infty = 1.00$.
2. **Iteration 2 ($\gamma = 0.50$):**
   - $Q_2(s_0, a_{\text{pan}}) = 0.20 + 0.50(0.8 \cdot 0.50 + 0.2 \cdot 0.20) = 0.20 + 0.22 = 0.42$
   - $Q_2(s_0, a_{\text{lift}}) = 0.00 + 0.50(0.8 \cdot 0.00 + 0.2 \cdot 0.20) = 0.02 \implies V_2(s_0) = 0.42$, $\pi_2(s_0) = a_{\text{pan}}$ (unchanged).
   - $Q_2(s_1, a_{\text{pan}}) = 0.10 + 0.50(0.50) = 0.35$
   - $Q_2(s_1, a_{\text{lift}}) = 0.50 + 0.50(0.8 \cdot 1.00 + 0.2 \cdot 0.50) = 0.95 \implies V_2(s_1) = 0.95$, $\pi_2(s_1) = a_{\text{lift}}$.
   - $V_2(s_2) = 0.00$, $V_2(s_g) = 1.00 + 0.50(1.00) = 1.50$.
3. **Contraction check:** $\|V_2 - V_1\|_\infty = |1.50 - 1.00| = 0.50 = 0.50 \cdot \|V_1 - V_0\|_\infty$.

</details>

### Exercise 3 — Adding an Obstacle-Proximity Buffer in Python
Modify `build_so101_grid_mdp` in **Example 3** to simulate a physical safety margin around the obstacle: if the end-effector is within $0.08\text{ m}$ of `(0.22, 0.00)` (a $2.5\text{ cm}$ buffer outside the $0.055\text{ m}$ cylinder) and $z < 0.17\text{ m}$, halve the intermediate progress reward (`progress *= 0.5`). Re-run `value_iteration` and observe whether the arm takes a wider or higher clearance path.

<details>
<summary>Solution</summary>

Inside the `for a, ...` loop in `build_so101_grid_mdp`, compute the clearance around the obstacle at `ee_next = ee_positions[s_next]`:

```python
near_obs = (np.linalg.norm(ee_positions[s_next, :2] - obs_xy) < 0.08) and (ee_positions[s_next, 2] < 0.17)
progress = 0.25 * (1.0 - dists[s_next] / max_dist)
if near_obs:
    progress *= 0.5
R[s, a] = 0.0 if is_collision[s_next] else (0.95 if is_goal[s_next] else progress)
```

Because transitions grazing the $2.5\text{ cm}$ safety buffer receive half the shaping reward, $\mathcal{B}Q$ propagates lower values along tight-clearance corridors, causing $\pi^*$ to prefer lifting `shoulder_lift` earlier or panning wider in `shoulder_pan` before descending to the target.

</details>

### Exercise 4 — Why $Q_t \ne Q^{\pi_t}$ Matters on Real Hardware
Explain why stopping Value Iteration after 2 sweeps on a 441-state SO-101 grid can produce a greedy policy $\pi_2$ that drives `shoulder_lift` toward an unvisited region—even if $Q_2(s, a)$ looks positive—and why **Exact Policy Evaluation** on $\pi_2$ reveals the discrepancy.

<details>
<summary>Solution</summary>

At iteration $t = 2$, $\mathcal{B}$ has propagated reward information backward by at most 2 steps from the goal states. For states 4+ steps away from the target, $Q_2(s, a)$ reflects only local shaping rewards $r(s, a)$ rather than the true long-horizon return $Q^{\pi_2}(s, a)$ of executing $\pi_2$ indefinitely (which might steer the arm into a dead-end joint limit or hover indefinitely near the obstacle). Evaluating $V^{\pi_2} = (I - \gamma P^{\pi_2})^{-1} R^{\pi_2}$ computes the true infinite-horizon return of following $\pi_2$, which can be strictly lower than $\max_a Q_2(s, a)$ until $Q_t$ converges close to $Q^*$.

</details>

---

## 6. Key Takeaways

- **Exact Policy Evaluation** solves $(I - \gamma P^\pi) V^\pi = R^\pi$ in $O(|\mathcal{S}|^3)$, which is exact but prohibitively expensive for large state spaces or policy enumeration ($O(|\mathcal{A}|^{|\mathcal{S}|} |\mathcal{S}|^3)$).
- Both the **Bellman Expectation operator** $\mathcal{B}^\pi$ and the **Bellman Optimality operator** $\mathcal{B}$ are **$\gamma$-contractions** in the infinity norm $\|\cdot\|_\infty$, guaranteeing unique fixed points $V^\pi = \mathcal{B}^\pi V^\pi$, $V^* = \mathcal{B}V^*$, and $Q^* = \mathcal{B}Q^*$ by Banach's Fixed-Point Theorem.
- **Value Iteration** applies $Q_{i+1} = \mathcal{B}Q_i$ at $O(|\mathcal{S}|^2 |\mathcal{A}|)$ cost per sweep, converging to an $\epsilon$-optimal extracted policy $\pi_i(s) = \arg\max_a Q_i(s, a)$ in $O\!\left(\frac{\ln(1/(\epsilon(1-\gamma)^2))}{\ln(1/\gamma)}\right)$ iterations.
- On the **SO-101 arm**, Value Iteration solves discretized `(shoulder_pan, shoulder_lift, elbow_flex)` obstacle-avoidance reaching in milliseconds, while continuous 6-DOF control motivates **Policy Iteration** ([Module 05](05-policy-iteration.md)) and function-approximation methods in later modules.

---

[← Previous: Module 03](03-mdps.md) · [Course Home](../index.md) · [Next: Module 05 →](05-policy-iteration.md)
