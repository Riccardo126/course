[Course Home](../index.md) · [SO-101 Guide](../so101-guide.md) · [← Previous: Module 04](04-value-iteration.md) · [Next: Module 06 →](06-lqr-ilqr-mpc.md)

# Module 05: Policy Iteration & Linear Programming

> **Source Lecture:** `L05_policy_iteration.pdf` · **Signature SO-101 Task:** Comparing Policy Iteration vs. LP planning on a quantized SO-101 tabletop bin-sorting MDP

> **Interactive Lab:** [Launch Notebook (05_policy_iteration.ipynb)](../notebooks/05_policy_iteration.ipynb ':ignore')

## Learning Objectives

By the end of this module, you will be able to:
- Implement **Policy Iteration (PI)** by alternating exact policy evaluation and greedy policy improvement, and contrast its policy-space trajectory against Value Iteration.
- Prove the **Monotonic Improvement Theorem** and explain why PI converges to the exact optimal policy $\pi^*$ in a finite number of steps.
- Formulate greedy policy improvement using the **Advantage Function** $A^\pi(s,a)$ and derive the **Performance Difference Lemma (PDL)** linking value gaps to expected advantages.
- Cast optimal MDP planning as both a **Primal Linear Program** over $V^*$ and a **Dual Linear Program** over the discounted state-action occupancy measure $d(s,a)$.
- Enforce real-world **Feetech STS3215 servo load constraints** directly inside a Constrained Dual LP for a quantized Hugging Face SO-101 bin-sorting task.

---

## 1. Why This Matters on the Hugging Face SO-101 Arm

In Module 04, **Value Iteration (VI)** computed optimal values $Q^*$ by repeatedly applying the Bellman optimality backup $\mathcal{B}$, extracting a policy only at the end. While conceptually simple, intermediate Value Iteration tables $Q_t$ generally do **not** correspond to the true value of any realizable policy $\pi_t$ ($Q_t \neq Q^{\pi_t}$), and convergence to $Q^*$ is only asymptotic as $t \to \infty$.

When controlling a physical `so101_follower` arm built with **Feetech STS3215** smart serial bus servos across its six LeRobot joints (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, and `gripper`), anytime guarantees and hardware constraints matter:
- **Always-Valid Policies:** Policy Iteration maintains an explicit policy $\pi_t$ at every step, evaluates its exact return $V^{\pi_t}$, and guarantees $V^{\pi_{t+1}}(s) \ge V^{\pi_t}(s)$ for every state—meaning you never regress if you stop early.
- **Safety Budgets via Linear Programming:** Standard Dynamic Programming (VI and PI) optimizes a single scalar reward. By formulating the MDP in **Dual Linear Programming** form over state-action occupancy measures $d(s,a)$, you can directly constrain expected servo load or workspace collisions (e.g., keeping `shoulder_lift` gravity torque below thermal stall thresholds) while solving for the optimal sorting policy in one LP call.
- **Bridge to Deep RL & LeRobot:** The **Advantage Function** and **Performance Difference Lemma** introduced here are the exact mathematical foundation behind modern policy-gradient and trust-region algorithms (TRPO, PPO, and actor-critic updates inside `gym_hil` / LeRobot HIL-SERL).

---

## 2. Core Theory & Mathematics

### 2.1 Dynamic Programming Recap, Contractions & Its Limits

Dynamic Programming (DP; Bellman, 1957) solves sequential decision problems that satisfy two structural properties: **optimal substructure** (any optimal trajectory decomposes into optimal sub-trajectories) and **overlapping subproblems** (value estimates at recurring states can be cached and reused). Finite MDPs $(\mathcal{S}, \mathcal{A}, p, r, \gamma)$ satisfy both through the Bellman equations.

Given a fixed policy $\pi$, **Exact Policy Evaluation** solves the linear Bellman expectation system $V^\pi = R^\pi + \gamma P^\pi V^\pi$:
$$V^\pi = (I - \gamma P^\pi)^{-1} R^\pi$$
where $R^\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s)\, r(s,a)$ and $P^\pi(s, s') = \sum_{a \in \mathcal{A}} \pi(a \mid s)\, p(s' \mid s,a)$. Because $P^\pi$ is row-stochastic ($\|P^\pi\|_\infty = 1$) and $\gamma \in [0, 1)$, the spectral radius satisfies $\rho(\gamma P^\pi) \le \gamma < 1$, so $(I - \gamma P^\pi)$ is strictly diagonally dominant, invertible, and admits the convergent Neumann series $(I - \gamma P^\pi)^{-1} = \sum_{k=0}^\infty (\gamma P^\pi)^k$.

Exact matrix inversion costs $O(|\mathcal{S}|^3)$, whereas **Iterative Policy Evaluation** $V_{k+1} = \mathcal{B}^\pi V_k = R^\pi + \gamma P^\pi V_k$ (initialized in $[0, \frac{1}{1-\gamma}]$, typically $V_0 = \mathbf{0}$ for normalized rewards $r \in [0,1]$) exploits the $\gamma$-contraction property of $\mathcal{B}^\pi$ in the $L_\infty$ norm at $O(|\mathcal{S}|^2)$ per sweep.

**Contrasting Value Iteration vs. Policy Iteration (Why Policies Matter):**
- **Value Iteration (VI)** applies the nonlinear Bellman optimality backup $(\mathcal{B}Q)(s,a) = r(s,a) + \gamma \mathbb{E}_{s' \sim p(\cdot \mid s,a)}[\max_{a'} Q(s',a')]$ from $Q_0 \in [0, \frac{1}{1-\gamma}]^{|\mathcal{S}|\times|\mathcal{A}|}$ to approach the unique fixed point $Q^* = \mathcal{B}Q^*$, extracting $\pi_t(s) = \arg\max_a Q_t(s,a)$. However, before convergence, **$Q_t$ is generally not equal to $Q^{\pi_t}$** (an arbitrary $Q_0$ need not correspond to the return of *any* valid policy), and VI converges only asymptotically as $t \to \infty$.
- **Policy Iteration (PI)** instead iterates directly over realizable policies, computing exact policy action-values $Q^{\pi_t}$ at every step.

**Limits of Classical DP on the SO-101:**
1. **Model-Based Requirement:** Both VI and PI perform *planning*, assuming full knowledge of the transition model $p(s' \mid s,a)$ and reward $r(s,a)$.
2. **Curse of Dimensionality:** Quantizing all 6 SO-101 joints into just $20$ bins each yields $|\mathcal{S}| = 20^6 = 6.4 \times 10^7$ states, making $O(|\mathcal{S}|^3)$ inversion impossible without coarse task-space quantization (e.g., discrete bin locations and clearance heights).

### 2.2 Policy Iteration & Modified Policy Iteration

Introduced by Howard (1960), **Policy Iteration** generates a sequence of actual policies $\{\pi_0, \pi_1, \dots, \pi_T\}$ by alternating two phases from an initial guess $\pi_0$, which **may be either deterministic or stochastic** ($\pi_0(\cdot \mid s) \in \Delta(\mathcal{A})$):

1. **Policy Evaluation:** Compute the exact state value $V^{\pi_t}$ and action-value $Q^{\pi_t}$ of the current policy $\pi_t$:
   $$V^{\pi_t} = (I - \gamma P^{\pi_t})^{-1} R^{\pi_t}, \qquad Q^{\pi_t}(s, a) = r(s, a) + \gamma \sum_{s' \in \mathcal{S}} p(s' \mid s, a)\, V^{\pi_t}(s').$$
2. **Greedy Policy Improvement:** Update the policy deterministically for every $s \in \mathcal{S}$:
   $$\pi_{t+1}(s) \in \arg\max_{a \in \mathcal{A}} Q^{\pi_t}(s, a).$$
   To guarantee termination without cycling among tied actions, break ties in favor of the current action $\pi_t(s)$ whenever $Q^{\pi_t}(s, \pi_t(s)) = \max_a Q^{\pi_t}(s, a)$ (when $\pi_t$ is deterministic). Stop when $\pi_{t+1}(s) = \pi_t(s)$ for all $s \in \mathcal{S}$.

> **Modified & Approximate Policy Iteration (Puterman & Shin, 1978; Bertsekas & Tsitsiklis, 1996):** Exact $O(|\mathcal{S}|^3)$ evaluation can be prohibitive on finer discretizations. **Modified Policy Iteration (MPI)** replaces exact matrix inversion with $k \ge 1$ sweeps of iterative evaluation $V^{(j+1)} = \mathcal{B}^{\pi_t} V^{(j)}$ starting from $V^{(0)} = V_{t-1}$, smoothly interpolating between Value Iteration ($k=1$) and Exact Policy Iteration ($k \to \infty$). More generally, if evaluation incurs worst-case error $\|V_t - V^{\pi_t}\|_\infty \le \epsilon_{\text{eval}}$ and greedy improvement incurs error $\epsilon_{\text{imp}}$, the asymptotic suboptimality is bounded by
> $$\limsup_{t \to \infty} \|V^* - V^{\pi_t}\|_\infty \le \frac{\epsilon_{\text{imp}} + 2\gamma \epsilon_{\text{eval}}}{(1 - \gamma)^2}.$$

```mermaid
flowchart LR
    Init["Initialize Policy pi_0 (det. or stoch.)"] --> Eval["Policy Evaluation: Solve V^pi_t and Q^pi_t(s, a)"]
    Eval --> Imp["Greedy Improvement: pi_{t+1}(s) = argmax_a A^pi_t(s, a)"]
    Imp --> Check{"pi_{t+1} == pi_t for all s?"}
    Check -- "No (strictly improved)" --> Eval
    Check -- "Yes (max A == 0)" --> Done["Exact Optimal Policy pi* and V*"]
```

### 2.3 Monotonic Improvement, Contraction & Convergence Bounds

**Theorem (Monotonic Policy Improvement):** For every iteration $t \ge 0$ of exact Policy Iteration (including a possibly stochastic initial policy $\pi_0$) and every state $s \in \mathcal{S}$,
$$V^{\pi_{t+1}}(s) \ge V^{\pi_t}(s).$$

*Proof via recursive expansion:* By definition of $V^{\pi_t}$ and greedy improvement at state $s$,
$$V^{\pi_t}(s) = \sum_{a \in \mathcal{A}} \pi_t(a \mid s)\, Q^{\pi_t}(s, a) \le \max_{a \in \mathcal{A}} Q^{\pi_t}(s, a) = Q^{\pi_t}(s, \pi_{t+1}(s)).$$
Expanding $Q^{\pi_t}(s, \pi_{t+1}(s))$ one step and applying the same inequality to $V^{\pi_t}(s')$ at every successor state $s'$ gives:
$$\begin{aligned}
V^{\pi_t}(s) &\le r(s, \pi_{t+1}(s)) + \gamma \sum_{s' \in \mathcal{S}} p(s' \mid s, \pi_{t+1}(s))\, V^{\pi_t}(s') \\
&\le r(s, \pi_{t+1}(s)) + \gamma \sum_{s' \in \mathcal{S}} p(s' \mid s, \pi_{t+1}(s))\, Q^{\pi_t}(s', \pi_{t+1}(s')) \\
&= \mathbb{E}_{\pi_{t+1}}\bigl[r(s_0, a_0) + \gamma r(s_1, a_1) + \gamma^2 V^{\pi_t}(s_2) \mid s_0 = s\bigr] \\
&\le \dots \le \mathbb{E}_{\tau \sim \pi_{t+1} \mid s_0=s}\left[\sum_{k=0}^{\infty} \gamma^k r(s_k, a_k)\right] = V^{\pi_{t+1}}(s),
\end{aligned}$$
where the limit uses $\gamma^k \|V^{\pi_t}\|_\infty \to 0$ as $k \to \infty$. $\square$

**Geometric ($\gamma$-Contraction) Convergence Rate:** Notice that the first step of the proof gives $Q^{\pi_t}(s, \pi_{t+1}(s)) = (\mathcal{B} V^{\pi_t})(s) \le V^{\pi_{t+1}}(s) \le V^*(s)$ for all $s \in \mathcal{S}$. Using $V^* = \mathcal{B}V^*$ and the $\gamma$-contraction property of $\mathcal{B}$ in $\|\cdot\|_\infty$:
$$0 \le V^*(s) - V^{\pi_{t+1}}(s) \le (\mathcal{B}V^*)(s) - (\mathcal{B}V^{\pi_t})(s) \le \gamma \|V^* - V^{\pi_t}\|_\infty.$$
Taking $\max_{s \in \mathcal{S}}$ yields $\|V^* - V^{\pi_{t+1}}\|_\infty \le \gamma \|V^* - V^{\pi_t}\|_\infty$, proving that **exact Policy Iteration contracts at least as fast as Value Iteration** per outer step (and typically far faster in practice).

**Finite-Step Exact Convergence & Iteration Bounds:**
- **Optimality at termination:** If $\pi_{t+1} = \pi_t$ (for deterministic $\pi_t$), then $V^{\pi_t}(s) = \max_a \bigl[r(s,a) + \gamma \mathbb{E}_{s'}[V^{\pi_t}(s')]\bigr]$ for all $s$, which is the Bellman optimality equation; by uniqueness of its fixed point, $V^{\pi_t} = V^*$ and $\pi_t = \pi^*$.
- **Strict improvement & tie-breaking edge case:** If $\pi_{t+1} \neq \pi_t$ (with ties broken in favor of the current action $\pi_t(s)$), then $Q^{\pi_t}(s, \pi_{t+1}(s)) > V^{\pi_t}(s)$ at every state where $\pi_{t+1}(s) \neq \pi_t(s)$, forcing $V^{\pi_{t+1}}(s) > V^{\pi_t}(s)$ strictly. **Edge case:** without tie-breaking favoring $\pi_t(s)$, two equally valued actions could swap back and forth across iterations with $V^{\pi_{t+1}} = V^{\pi_t}$, causing infinite cycling.
- **Finite combinatorial bound vs. strongly polynomial bounds:** Because no deterministic policy can appear twice, PI terminates in at most $|\mathcal{A}|^{|\mathcal{S}|}$ iterations (the total number of deterministic policies), with each iteration costing $O(|\mathcal{S}|^3 + |\mathcal{S}|^2 |\mathcal{A}|)$ for exact matrix evaluation and $Q$-table maximization. While exponential in the worst-case counting argument, Mansour & Singh (1999) tightened combinatorial bounds and **Ye (2011)** proved that Howard's PI and Simplex-PI run in **strongly polynomial time** for any fixed discount factor $\gamma$; **Scherrer (2016)** further sharpened the Howard PI bound to $O\!\left(\frac{|\mathcal{S}||\mathcal{A}|}{1-\gamma}\log\left(\frac{1}{1-\gamma}\right)\right)$ iterations.
- **Discount boundary edge cases ($\gamma = 0$ vs. $\gamma \to 1^-$):** At $\gamma = 0$, policy evaluation is trivial ($V^{\pi_0}(s) = \mathbb{E}_{\pi_0}[r(s,a)]$) and PI reaches $\pi^*$ in at most $1$ improvement step. As $\gamma \to 1^-$, the effective horizon $\frac{1}{1-\gamma}$ grows and the linear system $(I - \gamma P^{\pi_t})$ becomes increasingly ill-conditioned (with $\|(I - \gamma P^{\pi_t})^{-1}\|_\infty = \frac{1}{1-\gamma}$).

### 2.4 Advantage Function & Advantage-Form Policy Iteration

The **Advantage Function** of a policy $\pi$ measures how much better action $a$ performs relative to the average value obtained by following $\pi$ at state $s$:
$$A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s).$$
For any policy $\pi$, $\mathbb{E}_{a \sim \pi(\cdot \mid s)}[A^\pi(s, a)] = 0$, and $\max_{a \in \mathcal{A}} A^\pi(s, a) \ge 0$ for every state $s$ (for deterministic $\pi$, $A^\pi(s, \pi(s)) = 0$ identically). Because $V^{\pi_t}(s)$ is independent of $a$, greedy policy improvement is equivalent to picking the action with the largest advantage against $\pi_t$:
$$\pi_{t+1}(s) = \arg\max_{a \in \mathcal{A}} Q^{\pi_t}(s, a) = \arg\max_{a \in \mathcal{A}} A^{\pi_t}(s, a).$$
Exact convergence occurs precisely when $\max_{a \in \mathcal{A}} A^{\pi_t}(s, a) = 0$ for all $s \in \mathcal{S}$.

**Anytime Stopping Certificate (Advantage Residual Bound):** Notice that $\max_{a \in \mathcal{A}} A^{\pi_t}(s,a) = (\mathcal{B}V^{\pi_t})(s) - V^{\pi_t}(s) \ge 0$ is the Bellman optimality residual of $V^{\pi_t}$. By the triangle inequality and the $\gamma$-contraction of $\mathcal{B}$,
$$\|V^* - V^{\pi_t}\|_\infty \le \|V^* - \mathcal{B}V^{\pi_t}\|_\infty + \|\mathcal{B}V^{\pi_t} - V^{\pi_t}\|_\infty \le \gamma \|V^* - V^{\pi_t}\|_\infty + \max_{s,a} A^{\pi_t}(s,a),$$
which rearranges to the computable suboptimality bound:
$$\|V^* - V^{\pi_t}\|_\infty \le \frac{1}{1 - \gamma} \max_{s \in \mathcal{S},\, a \in \mathcal{A}} A^{\pi_t}(s, a).$$

### 2.5 Performance Difference Lemma (PDL)

While Monotonic Improvement guarantees $V^{\pi_{t+1}}(s) \ge V^{\pi_t}(s)$, the **Performance Difference Lemma** (Kakade & Langford, 2002) quantifies the *exact* value gap between **any** two policies $\pi'$ and $\pi$ starting from $s_0$ (or initial distribution $\mu$):
$$V^{\pi'}(s_0) - V^{\pi}(s_0) = \mathbb{E}_{\tau \sim \pi' \mid s_0}\left[\sum_{t=0}^{\infty} \gamma^t A^{\pi}(s_t, a_t)\right] = \frac{1}{1 - \gamma} \sum_{s \in \mathcal{S}} \sum_{a \in \mathcal{A}} d^{\pi'}_{s_0}(s, a)\, A^{\pi}(s, a),$$
where $d^{\pi'}_{s_0}(s, a) = (1 - \gamma) \sum_{t=0}^{\infty} \gamma^t \mathbb{P}_{\pi'}(s_t = s, a_t = a \mid s_0)$ is the normalized discounted state-action occupancy measure induced by the **new** policy $\pi'$ (and analogously $V^{\pi'}(\mu) - V^\pi(\mu) = \frac{1}{1-\gamma}\mathbb{E}_{(s,a) \sim d^{\pi'}_\mu}[A^\pi(s,a)]$). Swapping $\pi$ and $\pi'$ yields the symmetric form $V^{\pi'}(s_0) - V^\pi(s_0) = -\frac{1}{1-\gamma}\mathbb{E}_{(s,a) \sim d^\pi_{s_0}}[A^{\pi'}(s,a)]$.

*Proof Sketch:* Expand $V^{\pi'}(s_0)$ one step under $\pi'$, then add and subtract $\gamma \mathbb{E}_{\pi'}[V^{\pi}(s_1)]$:
$$\begin{aligned}
V^{\pi'}(s_0) - V^{\pi}(s_0) &= \mathbb{E}_{a_0 \sim \pi',\, s_1 \sim p}\bigl[r(s_0, a_0) + \gamma V^{\pi'}(s_1)\bigr] - V^{\pi}(s_0) \\
&= \mathbb{E}_{a_0 \sim \pi'}\bigl[\underbrace{r(s_0, a_0) + \gamma \mathbb{E}_{s_1}[V^{\pi}(s_1)]}_{Q^{\pi}(s_0, a_0)} - V^{\pi}(s_0)\bigr] + \gamma \mathbb{E}_{s_1 \sim p^{\pi'}}\bigl[V^{\pi'}(s_1) - V^{\pi}(s_1)\bigr] \\
&= \mathbb{E}_{a_0 \sim \pi'}\bigl[A^{\pi}(s_0, a_0)\bigr] + \gamma \mathbb{E}_{s_1 \sim p^{\pi'}}\bigl[V^{\pi'}(s_1) - V^{\pi}(s_1)\bigr].
\end{aligned}$$
Unrolling this recursion over $t = 1, 2, \dots$ produces $\mathbb{E}_{\tau \sim \pi' \mid s_0}[\sum_{t=0}^\infty \gamma^t A^\pi(s_t, a_t)]$. Notice how PDL immediately implies monotonic improvement: if $A^\pi(s, \pi'(s)) \ge 0$ everywhere, then $V^{\pi'}(s_0) - V^\pi(s_0) \ge 0$ regardless of how $\pi'$ shifts the state distribution!

**Why PDL Drives Modern RL (Distribution Shift & Surrogate Bounds):** In model-free RL we cannot evaluate expectations under the unknown new visitation distribution $d^{\pi'}_\mu$, so **Conservative Policy Iteration** (Kakade & Langford, 2002) and **TRPO / PPO** (Schulman et al., 2015, 2017) optimize the **local PDL surrogate** $L_\pi(\pi') = V^\pi(\mu) + \frac{1}{1-\gamma}\mathbb{E}_{s \sim d^\pi_\mu,\, a \sim \pi'(\cdot \mid s)}[A^\pi(s,a)]$. Replacing $d^{\pi'}_\mu$ with $d^\pi_\mu$ introduces an approximation error bounded by $O\!\left(\frac{\gamma \epsilon}{(1-\gamma)^2} D_{\text{TV}}^{\max}(\pi', \pi)^2\right)$ (where $\epsilon = \max_{s,a}|A^\pi(s,a)|$), motivating trust-region KL constraints so that every gradient update preserves approximate monotonic improvement.

### 2.6 Primal & Dual Linear Programming Formulations

Introduced by Manne (1960) and systematized in Puterman (1994), we can also solve for $V^*$ or $\pi^*$ directly using **Linear Programming (LP)**.

#### Primal LP (Value Space)
The Bellman optimality equation $V^*(s) = \max_{a} \bigl[r(s,a) + \gamma \sum_{s'} p(s' \mid s,a) V^*(s')\bigr]$ implies that $V^*$ is the component-wise smallest vector satisfying all Bellman inequalities. For any **strictly positive** state weights $\mu(s) > 0$ ($\sum_s \mu(s) = 1$), the **Primal LP** is:
$$\begin{aligned}
\min_{V \in \mathbb{R}^{|\mathcal{S}|}} \quad & \sum_{s \in \mathcal{S}} \mu(s)\, V(s) \\
\text{subject to} \quad & V(s) \ge r(s, a) + \gamma \sum_{s' \in \mathcal{S}} p(s' \mid s, a)\, V(s'), \qquad \forall s \in \mathcal{S},\; a \in \mathcal{A}.
\end{aligned}$$
This has $|\mathcal{S}|$ decision variables and $|\mathcal{S}||\mathcal{A}|$ linear constraints. Once $V^*$ is returned by an LP solver, $\pi^*(s) = \arg\max_a \bigl[r(s,a) + \gamma \sum_{s'} p(s' \mid s,a) V^*(s')\bigr]$.

#### Dual LP (Occupancy Measure / Policy Space)
Taking the Lagrangian dual of the Primal LP yields dual variables $\rho(s,a) \ge 0$ representing the **unnormalized discounted state-action occupancy** $\rho(s,a) = \sum_{t=0}^\infty \gamma^t \mathbb{P}_\pi(s_t=s, a_t=a \mid s_0 \sim \mu)$ (with normalized occupancy $d(s,a) = (1-\gamma)\rho(s,a)$ satisfying $\sum_{s,a} d(s,a) = 1$):
$$\begin{aligned}
\max_{\rho \ge 0} \quad & \sum_{s \in \mathcal{S}} \sum_{a \in \mathcal{A}} \rho(s, a)\, r(s, a) \\
\text{subject to} \quad & \sum_{a \in \mathcal{A}} \rho(s, a) - \gamma \sum_{s' \in \mathcal{S}} \sum_{a' \in \mathcal{A}} p(s \mid s', a')\, \rho(s', a') = \mu(s), \qquad \forall s \in \mathcal{S}.
\end{aligned}$$
By strong LP duality, the Primal optimum $\sum_s \mu(s) V^*(s)$ equals the Dual optimum $\sum_{s,a} \rho^*(s,a) r(s,a)$. We recover the optimal policy directly from the Dual solution without ever computing $V^*$:
$$\pi^*(a \mid s) = \frac{\rho^*(s, a)}{\sum_{a' \in \mathcal{A}} \rho^*(s, a')} = \frac{d^*(s, a)}{\sum_{a' \in \mathcal{A}} d^*(s, a')}.$$

**Key LP Properties, Edge Cases & Constrained MDPs (CMDPs):**
- **Strict Positivity Edge Case ($\mu(s) > 0$):** If $\mu(s_0) = 0$ at some state $s_0$ unreachable from $\operatorname{supp}(\mu)$ under $\pi^*$, then in the Primal LP $V(s_0)$ has zero objective weight and is not uniquely determined (it can increase above $V^*(s_0)$ without penalty), while in the Dual LP $\sum_a \rho^*(s_0, a) = 0$ leaves $\pi^*(a \mid s_0) = 0/0$ undefined. Using $\mu(s) > 0$ everywhere (e.g., uniform or $(1-\alpha)\mu_0 + \alpha\,\text{Unif}$) avoids both degeneracies.
- **Complementary Slackness & Advantage:** At any optimal primal-dual pair $(V^*, \rho^*)$, complementary slackness requires
  $$\rho^*(s, a)\,\Bigl(V^*(s) - r(s, a) - \gamma \sum_{s' \in \mathcal{S}} p(s' \mid s, a)\, V^*(s')\Bigr) = \rho^*(s, a)\,\bigl(-A^*(s, a)\bigr) = 0 \qquad \forall (s, a).$$
  Hence optimal occupancy places positive probability mass **only** on optimal actions with $A^*(s,a) = 0$.
- **Why Unconstrained Dual LP Gives Deterministic Policies, While CMDPs Mix:** An unconstrained Dual LP has $|\mathcal{S}|$ equality constraints, so an optimal basic feasible solution (simplex vertex) has at most $|\mathcal{S}|$ strictly positive variables $\rho^*(s,a) > 0$—forcing **at most one** positive action per state (deterministic $\pi^*$). When we enforce $K$ linear hardware safety constraints $\sum_{s,a} d(s,a)\, c_k(s,a) \le L_k$ (Altman, 1999), the Dual LP has $|\mathcal{S}| + K$ active constraints, so an optimal vertex has at most $|\mathcal{S}| + K$ positive entries and **at most $K$ states randomize between actions**. This is why LP planning—though slower than Howard's PI on unconstrained tabular MDPs—is uniquely powerful for safety-constrained SO-101 control!

---

## 3. Worked SO-101 Examples

### Example 1 — SO-101 Problem Formulation: Quantized Tabletop Bin-Sorting MDP

Consider a `so101_follower` arm sorting grasped tabletop cubes into **Bin A** (`shoulder_pan = -0.65 rad`) and **Bin B** (`shoulder_pan = +0.65 rad`). To apply exact Policy Iteration and Linear Programming, we quantize the workspace into discrete task-space configurations:

- **State Space $\mathcal{S}$ ($24$ states):** Tuple $(p, e, g, \tau)$ where:
  - $p \in \{0, 1, 2\}$: `shoulder_pan` $\in \{-0.65, 0.00, +0.65\}\text{ rad}$ (`Bin A`, `Center`, `Bin B`).
  - $e \in \{0, 1\}$: elevation posture `(shoulder_lift, elbow_flex, wrist_flex)` $\in \{(0.75, 1.05, 0.45)\text{ rad (Low, } z \approx 0.085\text{ m)},\; (0.25, 0.65, 0.65)\text{ rad (High, } z \approx 0.314\text{ m)}\}$.
  - $g \in \{0, 1\}$: `gripper` $\in \{0.25\text{ rad (Holding)},\; 1.20\text{ rad (Open)}\}$.
  - $\tau \in \{0, 1\}$: target bin label (`Bin A` or `Bin B`).
- **Action Space $\mathcal{A}$ ($5$ macro-actions):** `Pan_Left`, `Pan_Right`, `Lift_High`, `Lower_Low`, and `Drop_Or_Pick`.
- **Dynamics & Rewards ($\gamma = 0.9$):** Panning while `Low` ($e=0$) risks snagging on a bin divider ($0.35$ probability of stalling at $s$ with reward $-0.8$), whereas panning while `High` ($e=1$) succeeds deterministically (reward $-0.15$). Dropping a held cube (`Drop_Or_Pick`) in the matching bin while `Low` yields $+10.0$ and respawns a new cube at `Center, Low` with $50/50$ target label; dropping in the wrong bin yields $-5.0$, and dropping mid-air yields $-2.0$.
- **Hardware Load Cost $c_{\text{load}}(s,a) \in [0,1]$:** Normalized STS3215 load increases when holding a cube in an extended `Low` posture (`base = 0.55`) and spikes during low divider-snagging sweeps (`+0.30`).

---

### Example 2 — Step-by-Step Numerical Walkthrough

To inspect every step by hand, consider a 3-state, 2-action subset for sorting into **Bin A** with discount $\gamma = 0.5$:
- **States:** $s_0 = \text{Center\_Low}$ (`shoulder_pan = 0.0 rad, shoulder_lift = 0.75 rad`), $s_1 = \text{Left\_Hover}$ (`shoulder_pan = -0.65 rad, shoulder_lift = 0.35 rad`), $s_2 = \text{Bin\_A\_Sorted}$ (`gripper = 1.20 rad`).
- **Actions ($a_0, a_1$):**
  - At $s_0$: $a_0$ (`Sweep_Low`) transitions $p(\cdot \mid s_0, a_0) = [0.5, 0.5, 0.0]$, $r(s_0, a_0) = -1.0$; $a_1$ (`Lift_Safe`) transitions $[0.0, 1.0, 0.0]$, $r(s_0, a_1) = -0.2$.
  - At $s_1$: $a_0$ (`Fast_Drop`) transitions $[0.0, 0.2, 0.8]$, $r(s_1, a_0) = +4.0$; $a_1$ (`Slow_Align`) transitions $[0.0, 0.0, 1.0]$, $r(s_1, a_1) = +3.0$.
  - At $s_2$: $a_0$ (`Return_Low`) transitions $[1.0, 0.0, 0.0]$, $r(s_2, a_0) = 0.0$; $a_1$ (`Return_High`) transitions $[0.5, 0.5, 0.0]$, $r(s_2, a_1) = -0.5$.

**Iteration 0 ($\pi_0 = [a_0, a_0, a_0]$):**
1. **Exact Policy Evaluation:** Solve $(I - 0.5 P^{\pi_0}) V^{\pi_0} = R^{\pi_0}$:
   $$\begin{bmatrix} 0.75 & -0.25 & 0 \\ 0 & 0.90 & -0.40 \\ -0.50 & 0 & 1.00 \end{bmatrix} \begin{bmatrix} V^{\pi_0}(s_0) \\ V^{\pi_0}(s_1) \\ V^{\pi_0}(s_2) \end{bmatrix} = \begin{bmatrix} -1.0 \\ 4.0 \\ 0.0 \end{bmatrix} \implies V^{\pi_0} = \begin{bmatrix} 0.16 \\ 4.48 \\ 0.08 \end{bmatrix}.$$
   Verify row 2: $0.90(4.48) - 0.40(0.08) = 4.032 - 0.032 = 4.0$.
2. **Compute $Q^{\pi_0}$ and $A^{\pi_0} = Q^{\pi_0} - V^{\pi_0}$:**
   - $Q^{\pi_0}(s_0, a_1) = -0.2 + 0.5(4.48) = 2.04 \implies A^{\pi_0}(s_0, a_1) = 2.04 - 0.16 = +1.88$.
   - $Q^{\pi_0}(s_1, a_1) = 3.0 + 0.5(0.08) = 3.04 \implies A^{\pi_0}(s_1, a_1) = 3.04 - 4.48 = -1.44$.
   - $Q^{\pi_0}(s_2, a_1) = -0.5 + 0.5(0.5 \cdot 0.16 + 0.5 \cdot 4.48) = 0.66 \implies A^{\pi_0}(s_2, a_1) = 0.66 - 0.08 = +0.58$.
3. **Greedy Improvement:** $\pi_1(s) = \arg\max_a A^{\pi_0}(s, a) \implies \pi_1 = [a_1, a_0, a_1]$.

**Iteration 1 ($\pi_1 = [a_1, a_0, a_1]$):**
1. **Exact Policy Evaluation:**
   $$\begin{bmatrix} 1.00 & -0.50 & 0 \\ 0 & 0.90 & -0.40 \\ -0.25 & -0.25 & 1.00 \end{bmatrix} V^{\pi_1} = \begin{bmatrix} -0.2 \\ 4.0 \\ -0.5 \end{bmatrix} \implies V^{\pi_1} = \begin{bmatrix} 2.32 \\ 5.04 \\ 1.34 \end{bmatrix}.$$
2. **Advantage Check:** $A^{\pi_1} = \begin{bmatrix} -1.48 & 0 \\ 0 & -1.37 \\ -0.18 & 0 \end{bmatrix}$. Since $\max_a A^{\pi_1}(s,a) = 0$ for all $s$, $\pi_2 = \pi_1 = \pi^*$ in **just 1 improvement step**!

**Verify Performance Difference Lemma & LP Equivalence:**
- Under $\pi_1$ starting at $s_0$ ($\mu = [1, 0, 0]^\top$), the unnormalized occupancy vector solves $(I - 0.5 (P^{\pi_1})^\top)\rho^{\pi_1}_{s_0} = \mu$, giving $\rho^{\pi_1}_{s_0} = [\frac{16}{15}, \frac{10}{15}, \frac{4}{15}]^\top$. By PDL:
  $$V^{\pi_1}(s_0) - V^{\pi_0}(s_0) = \frac{16}{15}(1.88) + \frac{10}{15}(0) + \frac{4}{15}(0.58) = \frac{32.40}{15} = 2.16 = 2.32 - 0.16.$$
- With uniform $\mu = [\frac{1}{3}, \frac{1}{3}, \frac{1}{3}]^\top$, the Primal LP minimizes $\frac{1}{3}\sum_s V(s)$ to $2.90$, matching the Dual LP optimum $\sum_{s,a} \rho^*(s,a) r(s,a) = 2.90$ at $d^* = (1-\gamma)\rho^* = \begin{bmatrix} 0 & 1/4 \\ 5/12 & 0 \\ 0 & 1/3 \end{bmatrix}$.

---

### Example 3 — Runnable Python Implementation (Pure-NumPy Policy Iteration & PDL)

Save and run this pure-NumPy script to build the 24-state quantized SO-101 bin-sorting MDP, run Policy Iteration using Advantage maximization, and numerically verify Monotonic Improvement and the Performance Difference Lemma:

```python
import numpy as np

# Exact LeRobot SO-101 joint names & link lengths (from so101-guide.md)
JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]
LINK_LENGTHS = {"base_height": 0.115, "upper_arm": 0.116, "forearm": 0.135, "wrist_to_tip": 0.134}
PANS = [-0.65, 0.0, 0.65]  # Bin A, Center, Bin B (rad)
ELEVS = [(0.75, 1.05, 0.45), (0.25, 0.65, 0.65)]  # Low vs High (lift, elbow, wrist_f)
ACTIONS = ["Pan_Left", "Pan_Right", "Lift_High", "Lower_Low", "Drop_Or_Pick"]


def so101_fk(q: np.ndarray) -> np.ndarray:
    pan, lift, elbow, wrist_f, _, _ = q
    l1, l2, l3 = LINK_LENGTHS["upper_arm"], LINK_LENGTHS["forearm"], LINK_LENGTHS["wrist_to_tip"]
    t1, t2, t3 = lift, lift + elbow, lift + elbow + wrist_f
    r = l1 * np.sin(t1) + l2 * np.sin(t2) + l3 * np.sin(t3)
    z = LINK_LENGTHS["base_height"] + l1 * np.cos(t1) + l2 * np.cos(t2) + l3 * np.cos(t3)
    return np.array([r * np.cos(pan), r * np.sin(pan), z])


def encode(p: int, e: int, g: int, t: int) -> int:
    return ((p * 2 + e) * 2 + g) * 2 + t


def decode(s: int) -> tuple[int, int, int, int]:
    t = s % 2; s //= 2
    g = s % 2; s //= 2
    e = s % 2; p = s // 2
    return p, e, g, t


def build_so101_sorting_mdp():
    n_s, n_a = 24, len(ACTIONS)
    P = np.zeros((n_s, n_a, n_s))
    R = np.zeros((n_s, n_a))
    LOAD = np.zeros((n_s, n_a))
    for s in range(n_s):
        p, e, g, t = decode(s)
        for a in range(n_a):
            base_load = 0.55 if (e == 0 and g == 0) else (0.35 if e == 0 else (0.30 if g == 0 else 0.15))
            if a in (0, 1):  # Pan_Left / Pan_Right on shoulder_pan
                np_ = int(np.clip(p + (-1 if a == 0 else 1), 0, 2))
                if e == 0 and np_ != p:
                    P[s, a, encode(np_, e, g, t)] += 0.65
                    P[s, a, s] += 0.35
                    R[s, a], LOAD[s, a] = -0.8, base_load + 0.30
                else:
                    P[s, a, encode(np_, e, g, t)] = 1.0
                    R[s, a] = -0.15 if np_ != p else -0.4
                    LOAD[s, a] = base_load + (0.08 if np_ != p else 0.02)
            elif a == 2:  # Lift_High (shoulder_lift / elbow_flex / wrist_flex)
                P[s, a, encode(p, 1, g, t)] = 1.0
                R[s, a] = -0.20 if e == 0 else -0.40
                LOAD[s, a] = base_load + (0.15 if e == 0 else 0.05)
            elif a == 3:  # Lower_Low
                P[s, a, encode(p, 0, g, t)] = 1.0
                R[s, a] = -0.15 if e == 1 else -0.40
                LOAD[s, a] = base_load + 0.05
            else:  # Drop_Or_Pick on gripper
                if g == 0 and e == 0 and p in (0, 2):
                    correct = (p == 0 and t == 0) or (p == 2 and t == 1)
                    R[s, a], LOAD[s, a] = (10.0 if correct else -5.0), 0.25
                    P[s, a, encode(1, 0, 0, 0)] = 0.5
                    P[s, a, encode(1, 0, 0, 1)] = 0.5
                elif g == 0:
                    P[s, a, encode(p, e, 1, t)] = 0.9
                    P[s, a, s] = 0.1
                    R[s, a], LOAD[s, a] = -2.0, 0.20
                else:
                    P[s, a, encode(1, 0, 0, 0)] = 0.5
                    P[s, a, encode(1, 0, 0, 1)] = 0.5
                    R[s, a], LOAD[s, a] = -0.5, 0.20
    return P, R, LOAD


def policy_evaluation(P: np.ndarray, R: np.ndarray, pi: np.ndarray, gamma: float):
    n_s = P.shape[0]
    P_pi = P[np.arange(n_s), pi]
    R_pi = R[np.arange(n_s), pi]
    V = np.linalg.solve(np.eye(n_s) - gamma * P_pi, R_pi)
    Q = R + gamma * np.einsum("sak,k->sa", P, V)
    A = Q - V[:, None]
    return V, Q, A


def policy_iteration(P: np.ndarray, R: np.ndarray, gamma: float = 0.9):
    n_s = P.shape[0]
    pi = np.full(n_s, 2, dtype=int)  # start with conservative Lift_High everywhere
    history = []
    while True:
        V, Q, A = policy_evaluation(P, R, pi, gamma)
        history.append((pi.copy(), V.copy(), A.copy()))
        best_a = np.argmax(A, axis=1)
        # Break ties in favor of current action pi[s]
        new_pi = np.where(A[np.arange(n_s), pi] >= A.max(axis=1) - 1e-12, pi, best_a)
        if np.array_equal(new_pi, pi):
            return pi, V, Q, A, history
        pi = new_pi


if __name__ == "__main__":
    P, R, _ = build_so101_sorting_mdp()
    gamma = 0.9
    pi_star, V_star, _, A_star, hist = policy_iteration(P, R, gamma)

    print(f"Policy Iteration converged in {len(hist)} evaluations (max |A*| = {A_star.max():.2e})")
    for t, (_, Vt, _) in enumerate(hist):
        print(f"  Iter {t}: mean V = {Vt.mean():.4f}")

    # Verify Performance Difference Lemma between iter 0 and optimal policy
    pi0, V0, A0 = hist[0]
    P_pi_star = P[np.arange(24), pi_star]
    mu = np.ones(24) / 24
    rho_star = np.linalg.solve(np.eye(24) - gamma * P_pi_star.T, mu)
    pdl_gap = float(np.dot(rho_star, A0[np.arange(24), pi_star]))
    print(f"PDL predicted gain: {pdl_gap:.6f} | Actual mean(V* - V0): {np.dot(mu, V_star - V0):.6f}")
```

---

### Example 4 — Algorithm Comparison & Constrained LP for Feetech Servo Limits

Next, we compare **Policy Iteration**, **Value Iteration**, **Primal LP**, **Dual LP**, and a **Load-Constrained Dual LP** on the exact same 24-state SO-101 task. In unconstrained planning, the arm aggressively sweeps low across the divider (`shoulder_pan` at `e=0`), driving average STS3215 load to $0.5867$. Adding one linear occupancy constraint $\sum_{s,a} d(s,a)\, c_{\text{load}}(s,a) \le 0.45$ forces the Dual LP to automatically synthesize the safer `Lift_High -> Pan -> Lower_Low -> Drop` trajectory!

```python
import time
import numpy as np
from scipy.optimize import linprog
# Assumes build_so101_sorting_mdp, policy_iteration, encode, ACTIONS from Example 3


def value_iteration(P: np.ndarray, R: np.ndarray, gamma: float = 0.9, tol: float = 1e-8):
    Q = np.zeros_like(R)
    iters = 0
    while True:
        iters += 1
        Q_next = R + gamma * np.einsum("sak,k->sa", P, Q.max(axis=1))
        if np.max(np.abs(Q_next - Q)) < tol:
            return np.argmax(Q_next, axis=1), Q_next.max(axis=1), iters
        Q = Q_next


def solve_primal_lp(P: np.ndarray, R: np.ndarray, mu: np.ndarray, gamma: float = 0.9):
    n_s, n_a = R.shape
    A_ub = np.zeros((n_s * n_a, n_s))
    for s in range(n_s):
        for a in range(n_a):
            row = gamma * P[s, a].copy()
            row[s] -= 1.0
            A_ub[s * n_a + a] = row
    res = linprog(c=mu, A_ub=A_ub, b_ub=-R.ravel(), bounds=(None, None), method="highs")
    return res.x, res.fun


def solve_dual_lp(P: np.ndarray, R: np.ndarray, mu: np.ndarray, gamma: float = 0.9,
                  load_cost: np.ndarray | None = None, max_load: float | None = None):
    n_s, n_a = R.shape
    A_eq = np.zeros((n_s, n_s * n_a))
    for s in range(n_s):
        for sp in range(n_s):
            for ap in range(n_a):
                idx = sp * n_a + ap
                if sp == s:
                    A_eq[s, idx] += 1.0
                A_eq[s, idx] -= gamma * P[sp, ap, s]
    A_ub = ((1 - gamma) * load_cost.ravel())[None, :] if load_cost is not None else None
    b_ub = [max_load] if load_cost is not None else None
    res = linprog(c=-R.ravel(), A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=mu, bounds=(0, None), method="highs")
    rho = res.x.reshape(n_s, n_a)
    d = (1 - gamma) * rho
    pi_stoch = rho / np.maximum(rho.sum(axis=1, keepdims=True), 1e-12)
    return pi_stoch, d, -res.fun


if __name__ == "__main__":
    P, R, LOAD = build_so101_sorting_mdp()
    gamma, mu = 0.9, np.ones(24) / 24

    t0 = time.perf_counter(); pi_pi, V_pi, _, _, hist = policy_iteration(P, R, gamma); t_pi = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter(); pi_vi, V_vi, vi_it = value_iteration(P, R, gamma); t_vi = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter(); V_lp, obj_p = solve_primal_lp(P, R, mu, gamma); t_p = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter(); _, d_dl, obj_d = solve_dual_lp(P, R, mu, gamma); t_d = (time.perf_counter() - t0) * 1e3
    pi_con, d_con, obj_c = solve_dual_lp(P, R, mu, gamma, load_cost=LOAD, max_load=0.45)

    print(f"Policy Iteration : {len(hist):3d} evals | {t_pi:5.2f} ms | Obj = {np.dot(mu, V_pi):.4f}")
    print(f"Value Iteration  : {vi_it:3d} steps | {t_vi:5.2f} ms | Obj = {np.dot(mu, V_vi):.4f}")
    print(f"Primal LP        :  HiGHS    | {t_p:5.2f} ms | Obj = {obj_p:.4f}")
    print(f"Dual LP (Uncon.) :  HiGHS    | {t_d:5.2f} ms | Obj = {obj_d:.4f} | Avg Load = {(d_dl * LOAD).sum():.4f}")
    print(f"Dual LP (L<=0.45):  HiGHS    |   --     | Obj = {obj_c:.4f} | Avg Load = {(d_con * LOAD).sum():.4f}")

    s_start = encode(1, 0, 0, 0)  # Center, Low, Holding, Target=Bin A
    print("At (Center, Low, Holding, Bin A):")
    print(f"  Unconstrained PI  -> {ACTIONS[pi_pi[s_start]]}")
    print(f"  Constrained Dual  -> {ACTIONS[int(np.argmax(pi_con[s_start]))]} (probs={np.round(pi_con[s_start], 2)})")
```

| Method | Iterations / Solver | Typical Runtime | Mean Value $\mu^\top V$ | Avg Servo Load | Can Enforce $\mathbb{E}[\text{Load}] \le L_{\max}$? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Policy Iteration** | $4$ evaluations | $\approx 0.3\text{ ms}$ | $29.9263$ | $0.5867$ | No (unconstrained only) |
| **Value Iteration** | $188$ backups | $\approx 1.9\text{ ms}$ | $29.9263$ | $0.5867$ | No (unconstrained only) |
| **Primal LP** | HiGHS Simplex | $\approx 3.0\text{ ms}$ | $29.9263$ | $0.5867$ | No (solves in $V$-space) |
| **Dual LP (Unconstrained)** | HiGHS Simplex | $\approx 3.3\text{ ms}$ | $29.9263$ | $0.5867$ | Yes (baseline) |
| **Constrained Dual LP ($L_{\max}=0.45$)** | HiGHS Simplex | $\approx 3.3\text{ ms}$ | $21.7971$ | $0.4500$ | **Yes** (switches to `Lift_High`) |

In practice, once a quantized high-level sorting policy $\pi^*$ is computed via Policy Iteration or Constrained Dual LP, a LeRobot `so101_follower` controller translates each macro-action into smooth, step-clamped joint deltas ($\|\Delta q\|_\infty \le 0.05\text{ rad}$ at $20\text{ Hz}$) inside `SO101SimEnv` or `gym_hil` before executing on hardware.

---

### Example 5 — Hand Calculation: Stochastic $\pi_0$, Advantage Residual Bound & Contraction

To verify **stochastic initialization**, the **Advantage Residual Bound**, **$\gamma$-contraction of PI**, and the **Performance Difference Lemma** with exact arithmetic, consider a 2-state, 2-action SO-101 pick-and-clear subtask operating at $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$) with $\gamma = 0.8$:

- **States:**
  - $s_0 = \text{Approach\_Low}$ (`shoulder_pan = 0.00 rad`, `shoulder_lift = 0.80 rad`, `elbow_flex = 1.00 rad`, `gripper = 1.20 rad`; 12V STS3215 load $= 0.60$).
  - $s_1 = \text{Clear\_High}$ (`shoulder_pan = 0.00 rad`, `shoulder_lift = 0.30 rad`, `elbow_flex = 0.60 rad`, `gripper = 0.25 rad`; 12V STS3215 load $= 0.32$).
- **Actions ($a_0, a_1$):**
  - At $s_0$: $a_0$ (`Creep_Low`, $\Delta\text{shoulder\_lift} = 0.00\text{ rad}$) transitions $[0.5, 0.5]$ with $r(s_0, a_0) = 0.0$; $a_1$ (`Lift_Safe`, $\Delta\text{shoulder\_lift} = -0.05\text{ rad/step}$) transitions $[0.0, 1.0]$ with $r(s_0, a_1) = +1.0$.
  - At $s_1$: $a_0$ (`Hold_Pose`) transitions $[0.0, 1.0]$ with $r(s_1, a_0) = +2.0$; $a_1$ (`Drop_Low`) transitions $[0.5, 0.5]$ with $r(s_1, a_1) = +0.5$.

1. **Exact Evaluation of Uniform Stochastic $\pi_0$ ($\pi_0(\cdot \mid s) = [0.5, 0.5]$ at both states):**
   - Expected reward and transition matrix under $\pi_0$:
     $$R^{\pi_0} = \begin{bmatrix} 0.5(0.0) + 0.5(1.0) \\ 0.5(2.0) + 0.5(0.5) \end{bmatrix} = \begin{bmatrix} 0.50 \\ 1.25 \end{bmatrix}, \qquad P^{\pi_0} = \begin{bmatrix} 0.25 & 0.75 \\ 0.25 & 0.75 \end{bmatrix}.$$
   - Solving $(I - 0.8 P^{\pi_0}) V^{\pi_0} = R^{\pi_0}$, i.e., $\begin{bmatrix} 0.80 & -0.60 \\ -0.20 & 0.40 \end{bmatrix} V^{\pi_0} = \begin{bmatrix} 0.50 \\ 1.25 \end{bmatrix}$:
     $$0.80(4.75) - 0.60(5.50) = 3.80 - 3.30 = 0.50, \qquad -0.20(4.75) + 0.40(5.50) = -0.95 + 2.20 = 1.25 \implies V^{\pi_0} = \begin{bmatrix} 4.75 \\ 5.50 \end{bmatrix}.$$
2. **Compute $Q^{\pi_0}$ and $A^{\pi_0}$:**
   - $Q^{\pi_0}(s_0, a_0) = 0.0 + 0.8(0.5 \cdot 4.75 + 0.5 \cdot 5.50) = 4.10$, and $Q^{\pi_0}(s_0, a_1) = 1.0 + 0.8(5.50) = 5.40$.
   - $Q^{\pi_0}(s_1, a_0) = 2.0 + 0.8(5.50) = 6.40$, and $Q^{\pi_0}(s_1, a_1) = 0.5 + 0.8(0.5 \cdot 4.75 + 0.5 \cdot 5.50) = 4.60$.
   - Subtracting $V^{\pi_0}$ gives $A^{\pi_0} = \begin{bmatrix} -0.65 & +0.65 \\ +0.90 & -0.90 \end{bmatrix}$, confirming $\mathbb{E}_{a \sim \pi_0}[A^{\pi_0}(s,a)] = 0$ at both states!
3. **Advantage Residual Bound & Greedy Improvement:**
   - Before evaluating $\pi_1$, the stopping certificate predicts:
     $$\|V^* - V^{\pi_0}\|_\infty \le \frac{1}{1 - 0.8} \max_{s,a} A^{\pi_0}(s,a) = \frac{0.90}{0.20} = 4.50.$$
   - Greedy improvement sets $\pi_1 = [a_1, a_0]$ (`Lift_Safe` at $s_0$, `Hold_Pose` at $s_1$), which solves $V^{\pi_1}(s_1) = \frac{2.0}{1 - 0.8} = 10.00$ and $V^{\pi_1}(s_0) = 1.0 + 0.8(10.00) = 9.00$:
     $$V^{\pi_1} = \begin{bmatrix} 9.00 \\ 10.00 \end{bmatrix} = V^*, \qquad A^{\pi_1} = \begin{bmatrix} -1.40 & 0 \\ 0 & -1.90 \end{bmatrix}.$$
   - Notice $\|V^* - V^{\pi_0}\|_\infty = \max(9.00 - 4.75,\; 10.00 - 5.50) = 4.50$ (**the Advantage Residual Bound holds with exact equality!**), and $\gamma$-contraction $\|V^* - V^{\pi_1}\|_\infty = 0 \le 0.8(4.50) = 3.60$ holds trivially.
   - **PDL Exact Check from $s_0$:** Under $\pi_1$, starting from $s_0$, the arm visits $s_0$ once ($\rho^{\pi_1}_{s_0}(s_0, a_1) = 1$) and remains in $s_1$ forever ($\rho^{\pi_1}_{s_0}(s_1, a_0) = \frac{0.8}{1 - 0.8} = 4$). Hence:
     $$V^{\pi_1}(s_0) - V^{\pi_0}(s_0) = 1\,(+0.65) + 4\,(+0.90) = 0.65 + 3.60 = 4.25 = 9.00 - 4.75.$$

---

### Example 6 — Hand Calculation: Constrained Dual LP & Complementary Slackness for 12V STS3215 Servo Limits

Now solve a 2-state, 2-action SO-101 **12V Feetech STS3215 thermal duty-cycle** MDP ($\gamma = 0.5$, uniform weights $\mu = [0.5, 0.5]^\top$, $20\text{ Hz}$ control steps) by hand to see **Complementary Slackness** and **Altman's $K=1$ randomization bound** in action:

- **States:** $s_0 = \text{Extended\_Table}$ (`shoulder_lift = 0.85 rad`, `elbow_flex = 1.05 rad`), $s_1 = \text{Tucked\_Home}$ (`shoulder_lift = 0.25 rad`, `elbow_flex = 0.65 rad`).
- **Actions & 12V STS3215 Normalized Loads $c_{\text{load}}(s,a)$** (fraction of $30\text{ kg}\cdot\text{cm}$ stall torque):
  - At $s_0$: $a_0$ (`Fast_Sweep`, $\Delta\text{shoulder\_pan} = +0.05\text{ rad}$) stays at $s_0$ with $r = 4.0$, $c_{\text{load}} = 0.80$; $a_1$ (`Retract_Arm`, $\Delta\text{shoulder\_lift} = -0.05\text{ rad}$) transitions to $s_1$ with $r = 1.0$, $c_{\text{load}} = 0.30$.
  - At $s_1$: $a_0$ (`Extend_Out`) transitions to $s_0$ with $r = 2.0$, $c_{\text{load}} = 0.40$; $a_1$ (`Idle_Tucked`) stays at $s_1$ with $r = 2.0$, $c_{\text{load}} = 0.20$.

1. **Unconstrained Optimal Solution & Complementary Slackness:**
   - Standard PI gives $\pi^*_{\text{unc}} = [a_0, a_0]$ with $V^*(s_0) = \frac{4.0}{1-0.5} = 8.00$, $V^*(s_1) = 2.0 + 0.5(8.00) = 6.00$, and Primal objective $\mu^\top V^* = 0.5(8.00 + 6.00) = 7.00$.
   - The action advantages are $A^* = \begin{bmatrix} 0.0 & -4.0 \\ 0.0 & -1.0 \end{bmatrix}$. Solving Dual flow conservation $(I - 0.5(P^{\pi^*})^\top)\rho^* = \mu$ yields $\rho^*(s_1, a_0) = 0.5$ and $\rho^*(s_0, a_0) = \frac{0.5 + 0.5(0.5)}{0.5} = 1.5$ (only $2 = |\mathcal{S}|$ positive entries, deterministic policy!):
     $$d^*_{\text{unc}} = (1 - 0.5)\rho^* = \begin{bmatrix} 0.75 & 0 \\ 0.25 & 0 \end{bmatrix}, \qquad \sum_{s,a} d^*_{\text{unc}}(s,a)\, c_{\text{load}}(s,a) = 0.75(0.80) + 0.25(0.40) = 0.70.$$
   - **Complementary Slackness Check:** $\rho^*(s,a)\cdot\bigl(-A^*(s,a)\bigr) = 0$ for every $(s,a)$ ($1.5 \cdot 0 = 0$, $0 \cdot 4.0 = 0$, $0.5 \cdot 0 = 0$, $0 \cdot 1.0 = 0$).
2. **Constrained Dual LP with 12V Thermal Limit $\sum_{s,a} d(s,a)\, c_{\text{load}}(s,a) \le L_{\max} = 0.45$:**
   - Because $0.70 > 0.45$, the unconstrained policy violates the continuous servo load cap. Setting $\rho(s_1, a_0) = 0$ (switching $s_1$ to low-load `Idle_Tucked` $a_1$) and solving the flow-conservation equations together with the binding load constraint $\frac{1}{2}\bigl[0.80\,\rho(s_0,a_0) + 0.30\,\rho(s_0,a_1) + 0.20\,\rho(s_1,a_1)\bigr] = 0.45$:
     - Flow at $s_0$: $0.5\,\rho(s_0,a_0) + \rho(s_0,a_1) = 0.5 \implies \rho(s_0,a_0) = 1 - 2\rho(s_0,a_1)$.
     - Flow at $s_1$: $0.5\,\rho(s_1,a_1) - 0.5\,\rho(s_0,a_1) = 0.5 \implies \rho(s_1,a_1) = 1 + \rho(s_0,a_1)$.
     - Substitute into the load constraint:
       $$0.80(1 - 2\rho(s_0,a_1)) + 0.30\,\rho(s_0,a_1) + 0.20(1 + \rho(s_0,a_1)) = 0.90 \implies 1.00 - 1.10\,\rho(s_0,a_1) = 0.90 \implies \rho^*(s_0,a_1) = \frac{1}{11}.$$
   - Hence the exact Constrained Dual LP optimum is:
     $$\rho^*_{\text{con}} = \begin{bmatrix} 9/11 & 1/11 \\ 0 & 12/11 \end{bmatrix}, \qquad d^*_{\text{con}} = \begin{bmatrix} 9/22 & 1/22 \\ 0 & 6/11 \end{bmatrix} \approx \begin{bmatrix} 0.4091 & 0.0455 \\ 0 & 0.5455 \end{bmatrix}.$$
   - **Recovered Policy & Exact Trade-off:**
     $$\pi^*_{\text{con}}(\cdot \mid s_0) = \left[\frac{9/11}{10/11},\; \frac{1/11}{10/11}\right] = [0.90,\; 0.10], \qquad \pi^*_{\text{con}}(\cdot \mid s_1) = [0.00,\; 1.00].$$
     The Dual objective drops cleanly from $7.0000$ to $\frac{9}{11}(4.0) + \frac{1}{11}(1.0) + \frac{12}{11}(2.0) = \frac{61}{11} \approx 5.5455$ while hitting the exact load budget $\frac{9}{22}(0.80) + \frac{1}{22}(0.30) + \frac{12}{22}(0.20) = \frac{9.9}{22} = 0.4500$. As predicted by Altman (1999), with $K=1$ safety constraint, at most $|\mathcal{S}|+K = 3$ dual variables are positive and **only one state ($s_0$) mixes stochastically**.

---

### Example 7 — Runnable PyTorch Implementation (Policy Iteration, Advantage & PDL Surrogate on SO-101)

Save and run this self-contained PyTorch script (`so101_policy_iteration_torch.py`) to:
1. Validate workspace safety ($z \ge 0.015\text{ m}$, $r \le 0.46\text{ m}$) for all 24 SO-101 postures using exact joint names (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`) in PyTorch.
2. Run **Exact Policy Iteration** (starting from a uniform stochastic $\pi_0$) and **Modified Policy Iteration ($k=5$ sweeps)** using `torch.linalg.solve`, verifying **monotonicity**, **$\gamma$-contraction**, the **Advantage Residual Bound**, and the **Performance Difference Lemma**.
3. Optimize a differentiable PyTorch softmax policy $\pi_\theta$ directly via the **PDL local surrogate** $L_\pi(\pi') = \mu^\top V^\pi + \sum_{s,a}\rho^\pi(s)\pi'(a\mid s)A^\pi(s,a)$ using `torch.optim.Adam`.

```python
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
torch.manual_seed(42)

# Exact LeRobot SO-101 joint names & link lengths (from so101-guide.md)
JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]
LINK_LENGTHS = {"base_height": 0.115, "upper_arm": 0.116, "forearm": 0.135, "wrist_to_tip": 0.134}
PANS = [-0.65, 0.0, 0.65]
ELEVS = [(0.75, 1.05, 0.45), (0.25, 0.65, 0.65)]
GRIPS = [0.25, 1.20]
ACTIONS = ["Pan_Left", "Pan_Right", "Lift_High", "Lower_Low", "Drop_Or_Pick"]


def so101_fk_torch(q: torch.Tensor) -> torch.Tensor:
    """Compute 3D SO-101 end-effector coordinates (x, y, z) in meters using PyTorch."""
    pan, lift, elbow, wrist_f = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    l1, l2, l3 = LINK_LENGTHS["upper_arm"], LINK_LENGTHS["forearm"], LINK_LENGTHS["wrist_to_tip"]
    t1, t2, t3 = lift, lift + elbow, lift + elbow + wrist_f
    r = l1 * torch.sin(t1) + l2 * torch.sin(t2) + l3 * torch.sin(t3)
    z = LINK_LENGTHS["base_height"] + l1 * torch.cos(t1) + l2 * torch.cos(t2) + l3 * torch.cos(t3)
    return torch.stack([r * torch.cos(pan), r * torch.sin(pan), z], dim=-1)


def encode(p: int, e: int, g: int, t: int) -> int:
    return ((p * 2 + e) * 2 + g) * 2 + t


def decode(s: int) -> tuple[int, int, int, int]:
    t = s % 2; s //= 2
    g = s % 2; s //= 2
    e = s % 2; p = s // 2
    return p, e, g, t


def build_so101_mdp_torch():
    """Construct the 24-state SO-101 sorting MDP tensors and verify FK safety bounds."""
    n_s, n_a = 24, len(ACTIONS)
    P = torch.zeros((n_s, n_a, n_s))
    R = torch.zeros((n_s, n_a))
    LOAD = torch.zeros((n_s, n_a))
    q_states = torch.zeros((n_s, len(JOINT_NAMES)))

    for s in range(n_s):
        p, e, g, t = decode(s)
        lift, elbow, wrist_f = ELEVS[e]
        q_states[s] = torch.tensor([PANS[p], lift, elbow, wrist_f, 0.0, GRIPS[g]])
        for a in range(n_a):
            base_load = 0.55 if (e == 0 and g == 0) else (0.35 if e == 0 else (0.30 if g == 0 else 0.15))
            if a in (0, 1):
                np_ = max(0, min(2, p + (-1 if a == 0 else 1)))
                if e == 0 and np_ != p:
                    P[s, a, encode(np_, e, g, t)] += 0.65
                    P[s, a, s] += 0.35
                    R[s, a], LOAD[s, a] = -0.8, base_load + 0.30
                else:
                    P[s, a, encode(np_, e, g, t)] = 1.0
                    R[s, a] = -0.15 if np_ != p else -0.4
                    LOAD[s, a] = base_load + (0.08 if np_ != p else 0.02)
            elif a == 2:
                P[s, a, encode(p, 1, g, t)] = 1.0
                R[s, a] = -0.20 if e == 0 else -0.40
                LOAD[s, a] = base_load + (0.15 if e == 0 else 0.05)
            elif a == 3:
                P[s, a, encode(p, 0, g, t)] = 1.0
                R[s, a] = -0.15 if e == 1 else -0.40
                LOAD[s, a] = base_load + 0.05
            else:
                if g == 0 and e == 0 and p in (0, 2):
                    correct = (p == 0 and t == 0) or (p == 2 and t == 1)
                    R[s, a], LOAD[s, a] = (10.0 if correct else -5.0), 0.25
                    P[s, a, encode(1, 0, 0, 0)] = 0.5
                    P[s, a, encode(1, 0, 0, 1)] = 0.5
                elif g == 0:
                    P[s, a, encode(p, e, 1, t)] = 0.9
                    P[s, a, s] = 0.1
                    R[s, a], LOAD[s, a] = -2.0, 0.20
                else:
                    P[s, a, encode(1, 0, 0, 0)] = 0.5
                    P[s, a, encode(1, 0, 0, 1)] = 0.5
                    R[s, a], LOAD[s, a] = -0.5, 0.20

    ee = so101_fk_torch(q_states)
    r_reach = torch.linalg.norm(ee[:, :2], dim=-1)
    assert torch.all(ee[:, 2] >= 0.015) and torch.all(r_reach <= 0.46)
    return P, R, LOAD, ee


def eval_policy_torch(P: torch.Tensor, R: torch.Tensor, pi_probs: torch.Tensor, gamma: float = 0.9):
    """Exact Bellman expectation evaluation in PyTorch."""
    n_s = P.shape[0]
    P_pi = torch.einsum("sa,sak->sk", pi_probs, P)
    R_pi = torch.einsum("sa,sa->s", pi_probs, R)
    eye = torch.eye(n_s, dtype=P.dtype, device=P.device)
    V = torch.linalg.solve(eye - gamma * P_pi, R_pi)
    Q = R + gamma * torch.einsum("sak,k->sa", P, V)
    A = Q - V.unsqueeze(-1)
    return V, Q, A, P_pi


def policy_iteration_torch(P: torch.Tensor, R: torch.Tensor, gamma: float = 0.9, eval_sweeps: int | None = None):
    """Exact PI (eval_sweeps=None) or Modified PI (eval_sweeps=k) starting from uniform stochastic pi_0."""
    n_s, n_a = R.shape
    pi_probs = torch.full((n_s, n_a), 1.0 / n_a)
    V_est = torch.zeros(n_s)
    history = []

    for _ in range(50):
        if eval_sweeps is None:
            V, Q, A, _ = eval_policy_torch(P, R, pi_probs, gamma)
        else:
            P_pi = torch.einsum("sa,sak->sk", pi_probs, P)
            R_pi = torch.einsum("sa,sa->s", pi_probs, R)
            for _ in range(eval_sweeps):
                V_est = R_pi + gamma * (P_pi @ V_est)
            V = V_est.clone()
            Q = R + gamma * torch.einsum("sak,k->sa", P, V)
            A = Q - V.unsqueeze(-1)

        history.append((pi_probs.clone(), V.clone(), A.clone()))
        best_a = torch.argmax(A, dim=-1)
        max_A = A.max(dim=-1).values
        cur_a = torch.argmax(pi_probs, dim=-1)
        is_det = torch.allclose(pi_probs.max(dim=-1).values, torch.ones(n_s))
        if is_det:
            keep = A[torch.arange(n_s), cur_a] >= max_A - 1e-12
            next_a = torch.where(keep, cur_a, best_a)
        else:
            next_a = best_a

        new_pi = F.one_hot(next_a, num_classes=n_a).to(P.dtype)
        if torch.allclose(new_pi, pi_probs):
            return new_pi, V, Q, A, history
        pi_probs = new_pi
    return pi_probs, V, Q, A, history


def train_pdl_surrogate_torch(P: torch.Tensor, R: torch.Tensor, mu: torch.Tensor, gamma: float = 0.9, steps: int = 80):
    """Optimize a differentiable PyTorch softmax policy using the PDL local surrogate."""
    logits = torch.zeros(R.shape, requires_grad=True)
    opt = torch.optim.Adam([logits], lr=0.25)
    eye = torch.eye(P.shape[0], dtype=P.dtype)
    logs = []

    for step in range(steps):
        opt.zero_grad()
        pi_theta = F.softmax(logits, dim=-1)
        with torch.no_grad():
            V, _, A, P_pi = eval_policy_torch(P, R, pi_theta, gamma)
            rho = torch.linalg.solve(eye - gamma * P_pi.T, mu)
        loss = -torch.sum(rho.unsqueeze(-1) * pi_theta * A)
        loss.backward()
        opt.step()
        if step in (0, 19, 39, steps - 1):
            logs.append((step + 1, float(torch.dot(mu, V)), float(A.max())))
    return F.softmax(logits.detach(), dim=-1), logs


if __name__ == "__main__":
    P, R, _, ee = build_so101_mdp_torch()
    gamma = 0.9
    mu = torch.full((24,), 1.0 / 24.0)
    print(f"Verified {len(JOINT_NAMES)} SO-101 joints FK: min z = {ee[:, 2].min():.3f} m")

    pi_star, V_star, _, _, hist = policy_iteration_torch(P, R, gamma)
    print(f"Exact PI converged in {len(hist)} evals from uniform stochastic pi_0")
    for t, (_, Vt, At) in enumerate(hist):
        err_inf = float((V_star - Vt).abs().max())
        res_bound = float(At.max()) / (1.0 - gamma)
        print(f"  Iter {t}: mean V = {Vt.mean():.4f} | ||V*-Vt||_inf = {err_inf:.4f} <= bound {res_bound:.4f}")

    # Verify Performance Difference Lemma (pi_0 -> pi*)
    _, V0, A0 = hist[0]
    P_pi_star = torch.einsum("sa,sak->sk", pi_star, P)
    rho_star = torch.linalg.solve(torch.eye(24) - gamma * P_pi_star.T, mu)
    pdl_gap = float(torch.sum(rho_star.unsqueeze(-1) * pi_star * A0))
    actual_gap = float(torch.dot(mu, V_star - V0))
    print(f"PDL gap (pi_0 -> pi*): predicted = {pdl_gap:.6f} | actual = {actual_gap:.6f}")

    # Compare Modified PI (k=5 sweeps)
    pi_mpi, _, _, _, hist_mpi = policy_iteration_torch(P, R, gamma, eval_sweeps=5)
    V_mpi, _, _, _ = eval_policy_torch(P, R, pi_mpi, gamma)
    print(f"Modified PI (k=5): {len(hist_mpi)} outer steps | ||V* - V^pi_mpi||_inf = {(V_star - V_mpi).abs().max():.2e}")

    # Differentiable PDL Surrogate Policy Gradient
    _, pdl_logs = train_pdl_surrogate_torch(P, R, mu, gamma, steps=80)
    for st, mv, ma in pdl_logs:
        print(f"  PDL-PG step {st:2d}: mean V = {mv:7.4f} | max A = {ma:.4f}")
```

---

## 4. SO-101 Hardware Safety & Practical Tips

- **Protect `shoulder_lift` & `elbow_flex` from Thermal Throttling:** Unconstrained RL policies often exploit low-clearance sweeps because lifting costs extra time steps. Using a **Constrained Dual LP** with an empirical Feetech STS3215 load table $c_{\text{load}}(s,a)$ keeps continuous duty cycle below $50\%$ and avoids servo temperatures exceeding $60^\circ\text{C}$.
- **Monotonicity Prevents Mid-Training Collisions:** Because Policy Iteration guarantees $V^{\pi_{t+1}} \ge V^{\pi_t}$ everywhere (unlike Value Iteration's non-policy $Q_t$ estimates), pausing early to test $\pi_t$ on `SO101SimEnv` or `so101_follower` will never deploy a worse intermediate policy than $\pi_0$.
- **Watch Stochastic Mixing in Constrained Dual LPs:** When a budget constraint $L_{\max}$ is active (e.g., $L_{\max} = 0.55$), the optimal Dual LP policy $\pi^*(a \mid s) = \rho^*(s,a)/\sum_{a'} \rho^*(s,a')$ can become **stochastic** at one or more states. On physical hardware, sample macro-actions only at state transitions (not at $20\text{ Hz}$ sub-steps) so the arm does not jitter between `Pan_Left` and `Lift_High`.
- **Quantization Fidelity & Workspace Z-Floor:** Always verify every discrete state in your MDP grid via forward kinematics (`so101_forward_kinematics`) to confirm $z \ge 0.015\text{ m}$ and radial reach $r \le 0.46\text{ m}$ before running any planner on the physical arm.

---

## 5. Hands-On Exercises

1. **Hand-Check Policy Evaluation & Tie-Breaking:**
   In Example 2, suppose we initialize Policy Iteration at $\pi_0 = [a_1, a_1, a_0]$ instead of $[a_0, a_0, a_0]$ (with $\gamma = 0.5$). Compute $V^{\pi_0}$, $Q^{\pi_0}$, and $A^{\pi_0}$, and find $\pi_1$. How many improvement steps does PI take from this initialization?
   <details><summary>Solution</summary>
   Under $\pi_0 = [a_1, a_1, a_0]$, $P^{\pi_0} = \begin{bmatrix}0 & 1 & 0 \\ 0 & 0 & 1 \\ 1 & 0 & 0\end{bmatrix}$ and $R^{\pi_0} = [-0.2, 3.0, 0.0]^\top$.
   Solving $(I - 0.5 P^{\pi_0}) V^{\pi_0} = R^{\pi_0}$ yields:
   $$V^{\pi_0}(s_2) = 0.5 V^{\pi_0}(s_0), \quad V^{\pi_0}(s_1) = 3.0 + 0.25 V^{\pi_0}(s_0), \quad V^{\pi_0}(s_0) = -0.2 + 0.5(3.0 + 0.25 V^{\pi_0}(s_0)) \implies 0.875 V^{\pi_0}(s_0) = 1.3.$$
   Hence $V^{\pi_0} = [1.4857,\; 3.3714,\; 0.7429]^\top$. Evaluating $Q^{\pi_0}$:
   - At $s_0$: $Q(s_0,a_0) = -1.0 + 0.5(0.5\cdot 1.4857 + 0.5\cdot 3.3714) = 0.2143 < 1.4857 = Q(s_0,a_1)$ (keep $a_1$).
   - At $s_1$: $Q(s_1,a_0) = 4.0 + 0.5(0.2\cdot 3.3714 + 0.8\cdot 0.7429) = 4.6343 > 3.3714 = Q(s_1,a_1)$ (switch to $a_0$).
   - At $s_2$: $Q(s_2,a_1) = -0.5 + 0.5(0.5\cdot 1.4857 + 0.5\cdot 3.3714) = 0.7143 < 0.7429 = Q(s_2,a_0)$ (keep $a_0$).
   Thus $\pi_1 = [a_1, a_0, a_0]$. One more evaluation gives $V^{\pi_1} = [2.2750,\; 4.9500,\; 1.1375]^\top$, where $Q^{\pi_1}(s_2,a_1) = -0.5 + 0.5(0.5 \cdot 2.2750 + 0.5 \cdot 4.9500) = 1.3063 > 1.1375$, yielding $\pi_2 = [a_1, a_0, a_1] = \pi^*$ in **2 improvement steps**.
   </details>

2. **Scaling & Curse of Dimensionality:**
   Suppose you increase the Example 3 SO-101 grid to $5$ `shoulder_pan` bins, $4$ `shoulder_lift`/`elbow_flex` elevations, $3$ `wrist_roll` orientations, $2$ `gripper` states, and $2$ target bins, with $|\mathcal{A}| = 7$ actions. Calculate $|\mathcal{S}|$ and compare the number of constraints vs. variables in the Primal LP and Dual LP.
   <details><summary>Solution</summary>
   $|\mathcal{S}| = 5 \times 4 \times 3 \times 2 \times 2 = 240$ states.
   - **Primal LP:** $240$ variables ($V(s)$) and $240 \times 7 = 1{,}680$ inequality constraints.
   - **Dual LP:** $240 \times 7 = 1{,}680$ nonnegative variables ($\rho(s,a)$) and $240$ equality flow-conservation constraints (plus $1$ row per hardware safety constraint).
   - **Exact PI cost:** $O(|\mathcal{S}|^3 + |\mathcal{S}|^2 |\mathcal{A}|) \approx 240^3 + 240^2 \cdot 7 \approx 1.42 \times 10^7$ flops per iteration—still fast in NumPy, whereas adding just 3 more 10-bin joints would multiply $|\mathcal{S}|$ by $10^3$ and break exact DP.
   </details>

3. **Stochastic Mixing in Constrained Dual LP:**
   Modify Example 4 to run `solve_dual_lp` with `max_load = 0.55`. Print `pi_con[encode(1, 0, 0, 0)]` and explain mathematically why a Linear Program with one extra inequality constraint can produce a randomized action at a single state.
   <details><summary>Solution</summary>
   Running `solve_dual_lp(..., max_load=0.55)` yields `pi_con[s_start] = [0.82, 0.0, 0.18, 0.0, 0.0]` (`Pan_Left` $82\%$, `Lift_High` $18\%$) with average load $0.5500$ and objective $28.104$. In a Constrained MDP with $K$ linear resource constraints, an optimal policy needs at most $K$ randomized decisions across all states because the optimal basic feasible solution of the Dual LP has at most $|\mathcal{S}| + K$ positive variables $\rho^*(s,a)$—so at most $K=1$ state splits its occupancy across two actions!
   </details>

4. **PDL & Trust-Region Connection:**
   Suppose you update an SO-101 sorting policy from $\pi$ to $\pi'$ such that $\pi'(a \mid s) = \pi(a \mid s)$ everywhere except at a single state $\bar{s}$, where $A^\pi(\bar{s}, \pi'(\bar{s})) = -0.2$ and $d^{\pi'}_{s_0}(\bar{s}) = 0.15$. Under what condition on the remaining states can $V^{\pi'}(s_0) > V^\pi(s_0)$ still hold?
   <details><summary>Solution</summary>
   By the Performance Difference Lemma,
   $$V^{\pi'}(s_0) - V^\pi(s_0) = \frac{1}{1-\gamma} \sum_{s,a} d^{\pi'}_{s_0}(s,a)\, A^\pi(s,a).$$
   Since $\pi'$ matches $\pi$ at all $s \neq \bar{s}$ and $\mathbb{E}_{a \sim \pi}[A^\pi(s,a)] = 0$, every other state contributes $0$ to the sum! Therefore $V^{\pi'}(s_0) - V^\pi(s_0) = \frac{1}{1-\gamma} (0.15)(-0.2) = \frac{-0.03}{1-\gamma} < 0$: it is **impossible** for $V^{\pi'}(s_0) > V^\pi(s_0)$ unless $\pi'$ also chooses strictly positive-advantage actions ($A^\pi(s,a) > 0$) at other states to outweigh the $-0.03$ occupancy-weighted advantage deficit.
   </details>

---

## 6. Key Takeaways

- **Policy Iteration** evaluates real policies $V^{\pi_t}$ and updates via $\pi_{t+1}(s) = \arg\max_a Q^{\pi_t}(s,a) = \arg\max_a A^{\pi_t}(s,a)$, guaranteeing **monotonic improvement** and **exact finite-step convergence** (at most $|\mathcal{A}|^{|\mathcal{S}|}$ steps, costing $O(|\mathcal{S}|^3 + |\mathcal{S}|^2|\mathcal{A}|)$ per iteration).
- The **Advantage Function** $A^\pi(s,a) = Q^\pi(s,a) - V^\pi(s)$ and **Performance Difference Lemma** $V^{\pi'}(s_0) - V^\pi(s_0) = \frac{1}{1-\gamma}\mathbb{E}_{(s,a)\sim d^{\pi'}_{s_0}}[A^\pi(s,a)]$ connect classical DP directly to modern policy-gradient algorithms.
- **Primal LP** minimizes $\mu^\top V$ subject to Bellman inequalities to find $V^*$, while **Dual LP** maximizes expected return over discounted occupancy measures $d(s,a)$—unlocking **linear hardware safety constraints** (like Feetech STS3215 servo load budgets) that standard VI and PI cannot express.

[← Previous: Module 04](04-value-iteration.md) · [Course Home](../index.md) · [Next: Module 06 →](06-lqr-ilqr-mpc.md)
