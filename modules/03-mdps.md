[Course Home](../index.md) · [SO-101 Guide](../so101-guide.md) · [← Previous: Module 02](02-contextual-bayesian-bandits.md) · [Next: Module 04 →](04-value-iteration.md)

# Module 03: Markov Decision Processes (MDPs)

> **Source Lecture:** `L03_mdps.pdf` · **Signature SO-101 Task:** Formalizing SO-101 tabletop reach-and-pick as deterministic and stochastic MDPs

> **Interactive Lab:** [Launch Notebook (03_mdps.ipynb)](../notebooks/03_mdps.ipynb ':ignore')

## Learning Objectives

By the end of this module, you will be able to:

1. Distinguish **sequential decision making** from multi-armed and contextual bandits by modeling how actions change future robot states and long-term returns.
2. Formulate continuous and discretized SO-101 manipulation tasks as an **MDP tuple** $(\mathcal{S}, \mathcal{A}, P, R, \gamma, \mu_0)$ and evaluate when the **Markov assumption** holds or breaks on physical hardware.
3. Compute **trajectory probabilities** $P^\pi(\tau)$, **state visitation probabilities** $d_t^\pi$, and the **discounted state-action distribution** $d^\pi(s, a)$ under deterministic and stochastic policies.
4. Derive and solve the **Bellman Expectation Equations** for $V^\pi(s)$ and $Q^\pi(s, a)$ and explain the role of the discount factor $\gamma \in [0, 1)$.
5. State and apply the **Bellman Optimality Equations** and **Bellman Optimality Theorems 1 & 2** to extract and verify an optimal deterministic policy $\pi^*$.

---

## 1. Why This Matters on the Hugging Face SO-101 Arm

In Modules 01 and 02, choosing a single `gripper` closing force or `wrist_roll` angle was a **one-step bandit** problem: the camera showed a fresh object context $x_t$, the arm executed a preset, observed a reward, and reset. Real manipulation on the **Hugging Face SO-101** is fundamentally **sequential**. Reaching a tabletop block requires a coordinated chain of small joint deltas across `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, and `gripper` at $10\text{–}30\text{ Hz}$ (`fps: 20` in LeRobot).

Every command sent over the USB-to-Serial BusLinker to the **Feetech STS3215** servos changes the arm's future configuration $q_{t+1}$, which determines both what the wrist camera sees next and whether the gripper clears the tabletop safely. Even when executing the same joint delta $\Delta q_t$, gear backlash, PLA/PETG link compliance, and tabletop object friction introduce **stochastic transitions**—the core setting of **gym_hil** and **HIL-SERL** workflows on `so101_follower`. Before running Value Iteration (Module 04), Q-Learning (Module 08), or SAC/HIL-SERL (Module 15), we must formalize this closed-loop interaction mathematically as a **Markov Decision Process (MDP)**.

---

## 2. Core Theory & Mathematics

### 2.1 From Contextual & Bayesian Bandits to Sequential Decision Making

In Modules 01 and 02, **Contextual Bandits** extended multi-armed bandits with i.i.d. contexts $x_t \sim \mu$ over $t = 0, \dots, T-1$: the agent selects $a_t = \pi_t(x_t) \in \mathcal{A}$ and observes reward $r(x_t, a_t)$ (evaluated via regret against a stationary benchmark $\pi^*$, even though the learned sequence $\{\pi_t\}$ changes every step). Algorithms such as **Explore & Commit**, **$\epsilon$-greedy** ($a_t \sim p_t = (1-\epsilon)\delta(\pi_t(x_t)) + \epsilon\,\text{Unif}(\mathcal{A})$), and **Bayesian Bandits** (Gaussian UCB and Thompson Sampling drawing from posteriors $\mathcal{N}(\mu_{t-1}(i), \sigma_{t-1}^2(i))$) all assume contexts arrive independently of prior actions. Crucially, Bayesian Bandits estimate a posterior distribution over rewards $r(x, a)$—an idea that generalizes directly to MDPs by maintaining an epistemic distribution over the **action-value function $Q(s, a)$** (e.g., Posterior Sampling for RL and Bootstrapped/Distributional DQN).

In **sequential decision making**, actions *do* alter future contexts. At discrete timesteps $t = 0, 1, 2, \dots$, the agent receives an observation $o_t$ and scalar reward $r_t$, takes an action $a_t$, and generates a **history** (trajectory prefix):

$$h_t = (o_0, a_0, r_0, o_1, a_1, r_1, \dots, o_t)$$

In general, the true environment state is **hidden or unknown**, so the agent must construct an internal state representation $s_t = f(h_t)$. Using the raw history $s_t = h_t$ suffers from the **curse of history growth** ($|h_t|$ grows linearly with $t$). To obtain compact, fixed-dimensional representations, MDPs invoke the **Markov Assumption**:

> **Markov Property:** A state $S_t$ is Markovian if and only if the future is independent of the past given the present:
> $$P(S_{t+1} = s', R_t = r \mid S_t = s, A_t = a, S_{t-1}, A_{t-1}, \dots, S_0, A_0) = P(S_{t+1} = s', R_t = r \mid S_t = s, A_t = a)$$

Two boundary cases clarify when an MDP model applies:
- **Trivial Markovianization ($s_t = h_t$):** Any sequential problem can always be made Markovian by setting the state equal to the entire history $h_t$, because $h_t$ retains all past information—at the cost of unbounded memory.
- **Full Observability vs. POMDPs:** The practical ideal is when the current state equals (or is a **sufficient statistic** of) the latest observation $o_t$, in which case the environment is **fully observable** (an MDP). If $o_t$ omits latent variables needed to predict $S_{t+1}$ or $R_t$ (e.g., a single static SO-101 wrist-camera frame lacking link velocity $\dot{q}_t$ or grasped object mass), the problem is a **Partially Observable MDP (POMDP)** and requires augmenting $o_t$ with velocity, servo-load telemetry, or frame/action stacking.

```mermaid
flowchart LR
    S0["State s_t (e.g., q_t, q_dot_t, cube pose)"] -->|"Policy pi(a_t | s_t)"| A0["Action a_t (Delta q_t)"]
    A0 -->|"Transition P(s_{t+1} | s_t, a_t)"| S1["Next State s_{t+1}"]
    A0 -->|"Reward R(s_t, a_t)"| R0["Scalar Reward r_t"]
    S1 -->|"Closed-Loop Feedback"| S0
```

### 2.2 The MDP Tuple, Dynamics & Classic Examples

An infinite-horizon discounted **Markov Decision Process** (Bellman, 1957; Puterman, 1994) is defined by the 6-tuple $(\mathcal{S}, \mathcal{A}, P, R, \gamma, \mu_0)$:

- $\mathcal{S}$: **State space** (discrete or continuous configurations, e.g., SO-101 joint positions, velocities, and object pose).
- $\mathcal{A}$: **Action space** (discrete motion primitives or continuous joint deltas $\Delta q_t \in \mathbb{R}^6$).
- $P(s' \mid s, a)$ (also written $p(s' \mid s, a)$ or $s' \sim P(\cdot \mid s, a)$): **Transition dynamics kernel** satisfying $P(s' \mid s, a) \ge 0$ and $\sum_{s' \in \mathcal{S}} P(s' \mid s, a) = 1$ (or $\int_{\mathcal{S}} p(s' \mid s, a)\,ds' = 1$ for continuous $\mathcal{S}$).
- $R(s, a)$ (or $r(s, a)$, and sometimes outcome-dependent $r(s', a, s)$): **Reward function**, a scalar feedback signal indicating immediate task quality (**cost** is simply the negative reward, $c = -r$). When rewards depend on the realized next state $s'$, the expected immediate reward is obtained by marginalizing over transitions:
  $$R(s, a) = \mathbb{E}[R_t \mid S_t = s, A_t = a] = \sum_{s' \in \mathcal{S}} P(s' \mid s, a)\, r(s', a, s)$$
  Under the **Reward Hypothesis** (Sutton & Barto, 2018; Silver et al., 2021), all intelligent goals can be framed as maximizing expected cumulative numerical reward—though **Bowling et al. (2023)** showed this holds *if and only if* an agent's goal preferences satisfy the Von Neumann–Morgenstern axioms (completeness, transitivity, continuity, and independence), leaving non-scalar objectives (like strict lexicographic safety) outside pure scalarization.
- $\gamma \in [0, 1)$: **Discount factor** balancing immediate versus long-term rewards.
- $\mu_0$: **Initial state distribution**, $s_0 \sim \mu_0(\cdot)$ with $\sum_{s \in \mathcal{S}} \mu_0(s) = 1$.

**Deterministic vs. Stochastic MDPs:**
- **Deterministic MDP:** For each $(s, a)$, there exists a unique next state $s' = f(s, a)$ with $P(s' \mid s, a) = 1$. Example: idealized kinematic grid moves on the SO-101 (`q_{t+1} = clip(q_t + Δq_t)`).
- **Stochastic MDP — Recycling Robot (Sutton & Barto, 2018):** A canonical finite stochastic MDP with $\mathcal{S} = \{\text{high}, \text{low}\}$ battery states and actions $\{\text{search}, \text{wait}, \text{recharge}\}$. Searching in `high` yields reward $r_{\text{search}}$ and stays `high` w.p. $\alpha$ (drops to `low` w.p. $1-\alpha$); searching in `low` succeeds w.p. $\beta$ with reward $r_{\text{search}}$, or depletes the battery w.p. $1-\beta$, triggering a human rescue penalty $r = -3$ and resetting to `high`. Waiting yields $r_{\text{wait}} < r_{\text{search}}$ deterministically, and recharging returns to `high` with $r = 0$. Stochasticity creates a trade-off between risky reward seeking and preventive recharging.
- **Stochastic MDP — Robotic Arm & Ball:** Continuous state (arm/finger joint angles and ball position), action (torques on arm and finger joints), transition (rigid-body physics plus contact/actuator noise), policy (mapping state to joint torques), and cost (torque magnitude plus distance to goal).

### 2.3 Policies, Trajectory Probability & State Visitation

A **policy** $\pi$ maps **all** states to actions and dictates agent behavior:
- **Deterministic policy:** $a = \pi(s)$.
- **Stochastic policy:** $\pi(a \mid s) = P(A_t = a \mid S_t = s)$, written $a \sim \pi(\cdot \mid s)$ with $\sum_{a \in \mathcal{A}} \pi(a \mid s) = 1$.

Unlike finite-horizon contextual bandits where policies $\pi_t$ vary with $t$, in infinite-horizon discounted MDPs we focus on **stationary** (time-homogeneous) policies $\pi$ whose action probabilities depend only on the current state $s_t$.

Consider a trajectory of length $t$, $\tau = (s_0, a_0, s_1, a_1, \dots, s_t, a_t)$. Using the Markov property and chain rule of probability, the **trajectory probability** under policy $\pi$ starting from $\mu_0$ is:

$$P^\pi(\tau) = \mu_0(s_0) \, \pi(a_0 \mid s_0) \prod_{k=0}^{t-1} P(s_{k+1} \mid s_k, a_k) \, \pi(a_{k+1} \mid s_{k+1})$$

Marginalizing over all earlier states and actions yields the **state visitation probability** $d_t^\pi(s)$ (and state-action visitation $d_t^\pi(s, a) = d_t^\pi(s)\pi(a \mid s)$) at timestep $t$:

$$d_0^\pi(s) = \mu_0(s), \qquad d_{t+1}^\pi(s') = \sum_{s \in \mathcal{S}} d_t^\pi(s) \sum_{a \in \mathcal{A}} \pi(a \mid s) P(s' \mid s, a)$$

Defining the policy-induced Markov transition matrix $P^\pi(s' \mid s) = \sum_{a \in \mathcal{A}} \pi(a \mid s) P(s' \mid s, a)$, this evolution is simply the linear Markov chain push-forward $d_{t+1}^\pi = (P^\pi)^\top d_t^\pi$, so $d_t^\pi = ((P^\pi)^\top)^t \mu_0$. In stochastic MDPs (such as an arm moving toward a goal with $10\%$ actuator slip), probability mass in $d_t^\pi(s)$ diffuses around the nominal path, whereas a uniform random policy spreads $d_t^\pi$ broadly across the workspace. Note that the undiscounted limit $\lim_{t \to \infty} d_t^\pi$ may fail to exist in periodic chains or depend on $\mu_0$ in reducible/absorbing MDPs—one reason Section 2.5 introduces the *discounted* visitation distribution $d^\pi$.

### 2.4 Infinite-Horizon Discounted Setting, Bounds & Value Functions

To evaluate long-term consequences over an indefinite horizon, we define the **infinite-horizon discounted return** from timestep $t$:

$$G_t = \sum_{h=0}^{\infty} \gamma^h r_{t+h} = r_t + \gamma r_{t+1} + \gamma^2 r_{t+2} + \cdots, \qquad \gamma \in [0, 1)$$

Why forbid $\gamma = 1$ in continuing infinite tasks? Because if rewards are bounded ($|r| \le R_{\max}$), an undiscounted infinite sum can diverge ($\infty$). For $\gamma \in [0, 1)$, the geometric series converges and establishes three fundamental bounds:

1. **Uniform Return & Value Bound:**
   $$\sum_{h=0}^{\infty} \gamma^h = \frac{1}{1 - \gamma} \implies |G_t| \le \frac{R_{\max}}{1 - \gamma}, \qquad |V^\pi(s)| \le \frac{R_{\max}}{1 - \gamma}, \qquad |Q^\pi(s, a)| \le \frac{R_{\max}}{1 - \gamma}$$
2. **Horizon Truncation Bound:** Truncating an infinite rollout at finite horizon $H$ drops tail rewards of magnitude at most:
   $$\left| \sum_{h=H}^{\infty} \gamma^h r_{t+h} \right| \le \frac{\gamma^H}{1 - \gamma} R_{\max}$$
   Thus, achieving truncation error $\le \varepsilon$ requires $H \ge \left\lceil \frac{\ln((1-\gamma)\varepsilon / R_{\max})}{\ln \gamma} \right\rceil$ steps.
3. **Episodic $\gamma = 1$ Edge Case:** Undiscounted returns ($\gamma = 1$) are well-defined *only* in finite-horizon tasks or **Stochastic Shortest Path (absorbing-goal) MDPs** where an absorbing zero-reward terminal state is reached with probability $1$ in finite expected time (Puterman, 1994; Bertsekas & Tsitsiklis, 1996); in general continuing tasks, $\gamma = 1$ breaks contraction and causes divergence.

- **$\gamma = 0$**: Purely **myopic** agent—only immediate reward $r_t$ matters (reduces toward contextual bandit reasoning).
- **$\gamma \to 1$**: Far-sighted planning—the effective lookahead horizon is approximately $\frac{1}{1-\gamma}$ steps (at $h = \frac{1}{1-\gamma}$, the discount weight decays to $\gamma^h \le e^{-1} \approx 0.368$; e.g., $\gamma = 0.99 \implies \approx 100$ timesteps ahead, or $\approx 5\text{ s}$ at $20\text{ Hz}$ on SO-101).

We measure the goodness of states and state-action pairs under policy $\pi$ using two **value functions**:

$$V^\pi(s) = \mathbb{E}_\pi \left[ \sum_{h=0}^{\infty} \gamma^h r_{t+h} \,\middle|\, S_t = s \right], \qquad Q^\pi(s, a) = \mathbb{E}_\pi \left[ \sum_{h=0}^{\infty} \gamma^h r_{t+h} \,\middle|\, S_t = s, A_t = a \right]$$

They are linked directly by taking the expectation over the policy's action choice: $V^\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s) Q^\pi(s, a)$.

### 2.5 Bellman Expectation Equations, Operators & Discounted Occupancy $d^\pi$

Splitting off the $h=0$ term from the infinite sum reveals a recursive identity—the **Bellman Expectation Equations** for $V^\pi$ and $Q^\pi$:

$$V^\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s) \left[ R(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) V^\pi(s') \right]$$

$$Q^\pi(s, a) = R(s, a) + \gamma \, \mathbb{E}_{s' \sim P(\cdot \mid s, a)} \left[ V^\pi(s') \right] = R(s, a) + \gamma \sum_{s' \in \mathcal{S}} P(s' \mid s, a) \sum_{a' \in \mathcal{A}} \pi(a' \mid s') Q^\pi(s', a')$$

For a deterministic policy $a = \pi(s)$, the outer sum simplifies to $V^\pi(s) = R(s, \pi(s)) + \gamma \mathbb{E}_{s' \sim P(\cdot \mid s, \pi(s))}[V^\pi(s')]$. In tabular finite MDPs, defining $P^\pi(s' \mid s) = \sum_a \pi(a \mid s) P(s' \mid s, a)$ and $R^\pi(s) = \sum_a \pi(a \mid s) R(s, a)$ defines the **Bellman Expectation Operator** $\mathcal{T}^\pi$:

$$(\mathcal{T}^\pi V)(s) = R^\pi(s) + \gamma \sum_{s' \in \mathcal{S}} P^\pi(s' \mid s) V(s')$$

Because $P^\pi$ is row-stochastic ($\|P^\pi\|_\infty = 1$), $\mathcal{T}^\pi$ is a **$\gamma$-contraction** in the sup-norm $\|f\|_\infty = \max_s |f(s)|$:

$$\|\mathcal{T}^\pi V_1 - \mathcal{T}^\pi V_2\|_\infty = \gamma \|P^\pi(V_1 - V_2)\|_\infty \le \gamma \|V_1 - V_2\|_\infty$$

Consequently, $(I - \gamma P^\pi) V^\pi = R^\pi$ has spectral radius $\rho(\gamma P^\pi) \le \gamma < 1$, guaranteeing that $(I - \gamma P^\pi)$ is invertible with convergent **Neumann series** $(I - \gamma P^\pi)^{-1} = \sum_{t=0}^{\infty} \gamma^t (P^\pi)^t$ and unique solution $V^\pi = (I - \gamma P^\pi)^{-1} R^\pi$.

Because $\sum_{t=0}^\infty \gamma^t = \frac{1}{1-\gamma}$, normalizing the discounted visitation probabilities always yields a valid probability distribution—the **discounted state-action distribution** $d^\pi$:

$$d^\pi(s, a) = (1 - \gamma) \sum_{t=0}^{\infty} \gamma^t d_t^\pi(s, a), \qquad d^\pi(s) = \sum_{a \in \mathcal{A}} d^\pi(s, a), \qquad \sum_{s \in \mathcal{S}} \sum_{a \in \mathcal{A}} d^\pi(s, a) = 1$$

Applying $(I - \gamma (P^\pi)^\top)$ to $d^\pi(s) = (1-\gamma)\sum_{t=0}^\infty \gamma^t ((P^\pi)^\top)^t \mu_0$ yields the **Bellman Flow Conservation Equation** (foundational to LP formulations of MDPs and occupancy-matching methods):

$$d^\pi(s') = (1 - \gamma)\mu_0(s') + \gamma \sum_{s \in \mathcal{S}} \sum_{a \in \mathcal{A}} d^\pi(s, a) P(s' \mid s, a)$$

Using the Neumann series, the expected discounted return of policy $\pi$ from $\mu_0$ admits the dual expectation identity:

$$J(\pi) = \mu_0^\top V^\pi = \mu_0^\top (I - \gamma P^\pi)^{-1} R^\pi = \sum_{t=0}^{\infty} \gamma^t \big(((P^\pi)^\top)^t \mu_0\big)^\top R^\pi = \frac{1}{1 - \gamma} \, \mathbb{E}_{(s, a) \sim d^\pi}\big[R(s, a)\big]$$

### 2.6 Optimal Policy, Bellman Optimality Theorems 1 & 2, and Error Bounds

A policy $\pi^*$ is **optimal** if it achieves the highest possible value in **every** state simultaneously: $V^{\pi^*}(s) \ge V^\pi(s)$ for all $s \in \mathcal{S}$ and all policies $\pi$. Notice that componentwise dominance across $\mathbb{R}^{|\mathcal{S}|}$ is a partial order, so the existence of a single universally dominating policy is non-trivial; **Bellman (1957)**, **Howard (1960)**, and **Puterman (1994)** proved that for infinite-horizon discounted MDPs, **there always exists at least one stationary deterministic optimal policy** $\pi^*$. Denote $V^*(s) = \max_\pi V^\pi(s)$ and $Q^*(s, a) = \max_\pi Q^\pi(s, a)$.

The **Bellman Optimality Equations** replace the policy expectation with a $\max$ over actions, defining the **Bellman Optimality Operator** $\mathcal{T}^*$:

$$(\mathcal{T}^* V)(s) = \max_{a \in \mathcal{A}} \left[ R(s, a) + \gamma \, \mathbb{E}_{s' \sim P(\cdot \mid s, a)} \big[V(s')\big] \right]$$

$$V^*(s) = (\mathcal{T}^* V^*)(s), \qquad Q^*(s, a) = R(s, a) + \gamma \, \mathbb{E}_{s' \sim P(\cdot \mid s, a)} \left[ \max_{a' \in \mathcal{A}} Q^*(s', a') \right]$$

Two foundational theorems justify solving MDPs via one-step Bellman optimality backups:

- **Bellman Optimality Theorem 1 (Greedy Policy Extraction):** If $V^*(s)$ satisfies the Bellman Optimality Equation and we define the greedy deterministic policy $\hat{\pi}(s) \in \arg\max_{a \in \mathcal{A}} Q^*(s, a)$, then $V^{\hat{\pi}}(s) = V^*(s)$ for all $s \in \mathcal{S}$.  
  *Proof:* First, by definition of $V^*(s) = \sup_\pi V^\pi(s)$, we immediately have $V^*(s) \ge V^{\hat{\pi}}(s)$ for all $s$. Conversely, because $\hat{\pi}(s)$ attains the maximum in $V^*(s) = \max_a Q^*(s, a)$ at every state, $V^*$ satisfies the Bellman *expectation* equation of $\hat{\pi}$: $V^* = \mathcal{T}^{\hat{\pi}} V^*$. Meanwhile, $V^{\hat{\pi}} = \mathcal{T}^{\hat{\pi}} V^{\hat{\pi}}$. Subtracting and applying the $\gamma$-contraction of $\mathcal{T}^{\hat{\pi}}$ over $T$ steps gives:
  $$\|V^* - V^{\hat{\pi}}\|_\infty = \|(\mathcal{T}^{\hat{\pi}})^T V^* - (\mathcal{T}^{\hat{\pi}})^T V^{\hat{\pi}}\|_\infty \le \gamma^T \|V^* - V^{\hat{\pi}}\|_\infty \xrightarrow{T \to \infty} 0$$
  Hence $V^{\hat{\pi}} \ge V^*$ and $V^* \ge V^{\hat{\pi}}$, proving $V^{\hat{\pi}} = V^*$ everywhere. *(Tie-breaking edge case: if multiple actions tie for $\max_a Q^*(s, a)$, **any** deterministic or stochastic policy supported solely on $\arg\max_a Q^*(s, a)$ achieves $V^*$.)*

- **Bellman Optimality Theorem 2 (Uniqueness of Fixed Point):** For **any** bounded value function $V$, if $V = \mathcal{T}^* V$ (i.e., $V(s) = \max_{a \in \mathcal{A}} [R(s, a) + \gamma \mathbb{E}_{s' \sim P(\cdot \mid s, a)} V(s')]$ for all $s \in \mathcal{S}$), then $V(s) = V^*(s)$ for all $s \in \mathcal{S}$.  
  *Proof:* Using the elementary identity $|\max_a f(a) - \max_a g(a)| \le \max_a |f(a) - g(a)|$, for any bounded $V_1, V_2$ and every $s \in \mathcal{S}$:
  $$|(\mathcal{T}^* V_1)(s) - (\mathcal{T}^* V_2)(s)| \le \max_{a \in \mathcal{A}} \gamma \left| \sum_{s' \in \mathcal{S}} P(s' \mid s, a) \big(V_1(s') - V_2(s')\big) \right| \le \gamma \|V_1 - V_2\|_\infty$$
  Thus $\mathcal{T}^*$ is a $\gamma$-contraction on the complete normed space $(\mathbb{R}^{|\mathcal{S}|}, \|\cdot\|_\infty)$ (or bounded functions $\mathcal{B}(\mathcal{S})$). By the **Banach Fixed-Point Theorem**, $\mathcal{T}^*$ admits a **unique** fixed point. Comparing any fixed point $V = \mathcal{T}^* V$ against $V^* = \mathcal{T}^* V^*$ yields $\|V - V^*\|_\infty \le \gamma^T \|V - V^*\|_\infty \to 0$ as $T \to \infty$, so $V = V^*$ identically.

**Approximation Bounds & Reward Shaping Invariance (Practical Edge Cases):**
- **Bellman Residual & Greedy Policy Suboptimality Bounds (Williams & Baird, 1993; Singh & Yee, 1994):** When an algorithm learns an approximate value function $\hat{V}$ with Bellman residual $\|\mathcal{T}^* \hat{V} - \hat{V}\|_\infty$, the contraction property bounds its distance to $V^*$, and acting greedily ($\hat{\pi}(s) = \arg\max_a [R(s,a) + \gamma \mathbb{E}_{s'}\hat{V}(s')]$) satisfies:
  $$\|\hat{V} - V^*\|_\infty \le \frac{\|\mathcal{T}^* \hat{V} - \hat{V}\|_\infty}{1 - \gamma}, \qquad \|V^* - V^{\hat{\pi}}\|_\infty \le \frac{2\gamma}{1 - \gamma} \|\hat{V} - V^*\|_\infty$$
  (Similarly, for an approximate action-value $\hat{Q}$, $\|V^* - V^{\hat{\pi}}\|_\infty \le \frac{2}{1-\gamma}\|\hat{Q} - Q^*\|_\infty$.) Notice how $\gamma = 0.99$ amplifies a small value-approximation error by $\frac{2\gamma}{1-\gamma} = 198\times$!
- **Potential-Based Reward Shaping (Ng, Harada & Russell, 1999):** Adding a constant $c$ to every reward shifts $V^\pi$ by $\frac{c}{1-\gamma}$ without changing $\pi^*$; more generally, shaping rewards as $R'(s, a, s') = R(s, a, s') + \gamma \Phi(s') - \Phi(s)$ for any bounded potential $\Phi: \mathcal{S} \to \mathbb{R}$ preserves the exact optimal policy set $\pi^*$. By contrast, arbitrary non-potential intermediate rewards (e.g., `+5.0` per gripper close without `-5.0` on open) alter $\pi^*$ and induce reward-hacking cycles.

---

## 3. Worked SO-101 Examples

### Example 1 — SO-101 Problem Formulation (Reach-and-Pick MDP)

We formalize a tabletop reach-and-pick task on the `so101_follower` arm (6 Feetech STS3215 servos) as an MDP $(\mathcal{S}, \mathcal{A}, P, R, \gamma, \mu_0)$:

- **State space $\mathcal{S}$:** Joint positions $q_t = [\text{shoulder\_pan}, \text{shoulder\_lift}, \text{elbow\_flex}, \text{wrist\_flex}, \text{wrist\_roll}, \text{gripper}]^\top \in \mathbb{R}^6$, joint velocities $\dot{q}_t \in \mathbb{R}^6$, end-effector position $p_{\text{ee}}(q_t) = (x, y, z)$, object position $p_{\text{obj}}$, and normalized gripper load $\tau_{\text{load}, 5} \in [0, 1000]$ (the 18-D `SO101SimEnv` state augmented with object/load telemetry so contact dynamics remain Markovian).
- **Action space $\mathcal{A}$:** Clamped joint-position deltas $a_t = \Delta q_t \in [-0.05, +0.05]^6\text{ rad}$ at $20\text{ Hz}$ (or discrete motion primitives in tabular approximations).
- **Transition dynamics $P(s' \mid s, a)$:**
  - *Deterministic approximation:* $q_{t+1} = \text{clip}(q_t + \Delta q_t, q_{\text{low}}, q_{\text{high}})$ with tabletop Z-floor blocking downward pitch (`shoulder_lift`, `elbow_flex`, `wrist_flex`) whenever $z_{\text{ee}} < 0.015\text{ m}$.
  - *Stochastic physical MDP:* Servo command tracking suffers encoder/gear noise and cube slip when closing `gripper`, modeled as $s_{t+1} \sim P(\cdot \mid s_t, a_t)$.
- **Reward $R(s, a)$ & Constraints:** $R(s, a) = -\|p_{\text{ee}} - p_{\text{obj}}\|_2 - 0.02\|a\|_2^2 - \mathbb{I}(z_{\text{ee}} < 0.015) + 10.0\,\mathbb{I}(\text{lifted})$.
- **Discount & Start:** $\gamma = 0.95$ ($\approx 20$-step / $1\text{ s}$ lookahead at $20\text{ Hz}$); $\mu_0$ initializes the arm near `q = [0.0, 0.35, 0.75, 0.45, 0.0, 1.20]` rad.

---

### Example 2 — Step-by-Step Numerical Walkthrough

Consider a 4-state SO-101 pick-and-lift MDP with $\gamma = 0.8$ and $\mu_0(s_{\text{home}}) = 1$:
- $s_{\text{home}}$ (`shoulder_lift=0.35`, `elbow_flex=0.75`, `gripper=1.20`): Action $a_{\text{descend}}$ reaches $s_{\text{hover}}$ deterministically ($P=1.0$), $R(s_{\text{home}}, a_{\text{descend}}) = -0.2$.
- $s_{\text{hover}}$ (`shoulder_lift=0.65`, `elbow_flex=0.90`, `gripper=1.20`):
  - Action $a_{\text{pick}}$ (`Δgripper = -1.05 rad`): reaches $s_{\text{grasp}}$ w.p. $0.75$, or slips and remains in $s_{\text{hover}}$ w.p. $0.25$; $R(s_{\text{hover}}, a_{\text{pick}}) = -0.2$.
  - Action $a_{\text{hold}}$ (`Δq = 0`): stays in $s_{\text{hover}}$ w.p. $1.0$; $R(s_{\text{hover}}, a_{\text{hold}}) = -0.1$.
- $s_{\text{grasp}}$ (`shoulder_lift=0.80`, `elbow_flex=1.00`, `gripper=0.15`): Action $a_{\text{lift}}$ (`Δshoulder_lift=-0.35`) transitions deterministically to $s_{\text{done}}$ with $R(s_{\text{grasp}}, a_{\text{lift}}) = +10.0$.
- $s_{\text{done}}$: Absorbing goal ($P(s_{\text{done}} \mid s_{\text{done}}, a) = 1$, $R = 0$), so $V^\pi(s_{\text{done}}) = 0$.

**Step 1 — Evaluate a suboptimal stochastic policy $\pi_{\text{cautious}}$:** At $s_{\text{hover}}$, $\pi_{\text{cautious}}$ selects $a_{\text{pick}}$ w.p. $0.5$ and $a_{\text{hold}}$ w.p. $0.5$ (and takes $a_{\text{descend}}$ at $s_{\text{home}}$, $a_{\text{lift}}$ at $s_{\text{grasp}}$).
- $V^{\pi}(s_{\text{grasp}}) = 10.0 + 0.8(0) = 10.0$.
- At $s_{\text{hover}}$, $R^\pi(s_{\text{hover}}) = 0.5(-0.2) + 0.5(-0.1) = -0.15$, $P^\pi(s_{\text{grasp}} \mid s_{\text{hover}}) = 0.5(0.75) = 0.375$, and $P^\pi(s_{\text{hover}} \mid s_{\text{hover}}) = 0.5(0.25) + 0.5(1.0) = 0.625$. Applying the Bellman Expectation Equation:
  $$V^\pi(s_{\text{hover}}) = -0.15 + 0.8\big(0.375(10.0) + 0.625\,V^\pi(s_{\text{hover}})\big) = 2.85 + 0.5\,V^\pi(s_{\text{hover}}) \implies V^\pi(s_{\text{hover}}) = 5.70$$
- $V^\pi(s_{\text{home}}) = -0.2 + 0.8(5.70) = 4.36$.

**Step 2 — Trajectory Probability $P^\pi(\tau)$:** For $\tau = (s_{\text{home}}, a_{\text{descend}}, s_{\text{hover}}, a_{\text{pick}}, s_{\text{grasp}}, a_{\text{lift}}, s_{\text{done}})$:
$$P^{\pi_{\text{cautious}}}(\tau) = \underbrace{1}_{\mu_0} \cdot \underbrace{1 \cdot 1}_{s_{\text{home}}} \cdot \underbrace{0.5 \cdot 0.75}_{s_{\text{hover}}} \cdot \underbrace{1 \cdot 1}_{s_{\text{grasp}}} = 0.375$$

**Step 3 — Solve Bellman Optimality for $V^*$ and $\pi^*$:** At $s_{\text{hover}}$, taking $a_{\text{pick}}$ with probability $1$ solves:
$$V^*(s_{\text{hover}}) = -0.2 + 0.8\big(0.75(10.0) + 0.25\,V^*(s_{\text{hover}})\big) = 5.8 + 0.2\,V^*(s_{\text{hover}}) \implies 0.8\,V^*(s_{\text{hover}}) = 5.8 \implies V^*(s_{\text{hover}}) = 7.25$$
Then $V^*(s_{\text{home}}) = -0.2 + 0.8(7.25) = 5.60 > 4.36$. Checking action values at $s_{\text{hover}}$:
$$Q^*(s_{\text{hover}}, a_{\text{pick}}) = 7.25 \quad \text{vs.} \quad Q^*(s_{\text{hover}}, a_{\text{hold}}) = -0.1 + 0.8(7.25) = 5.70$$
By **Bellman Optimality Theorem 1**, $\pi^*(s_{\text{hover}}) = \arg\max_a Q^*(s_{\text{hover}}, a) = a_{\text{pick}}$ is optimal, lifting $P^{\pi^*}(\tau)$ to $0.75$.

---

### Example 3 — Runnable Python Implementation (Pure NumPy SO-101 MDP Solver)

Save and run this standalone script to build a discretized SO-101 tabletop reach-and-pick MDP using exact `JOINT_NAMES` and `so101_forward_kinematics`, solve the Bellman Expectation system $(I - \gamma P^\pi)V^\pi = R^\pi$, verify **Bellman Optimality Theorems 1 & 2**, check $d^\pi$, and compare discount factors $\gamma \in \{0.0, 0.50, 0.90, 0.99\}$.

```python
import numpy as np

JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]
LINK_LENGTHS = {"base_height": 0.115, "upper_arm": 0.116, "forearm": 0.135, "wrist_to_tip": 0.134}


def so101_forward_kinematics(q: np.ndarray) -> np.ndarray:
    """Compute 3D end-effector position (x, y, z) in meters from joint vector q (6,)."""
    pan, lift, elbow, wrist_f, _, _ = q
    t1, t2, t3 = lift, lift + elbow, lift + elbow + wrist_f
    r = (LINK_LENGTHS["upper_arm"] * np.sin(t1)
         + LINK_LENGTHS["forearm"] * np.sin(t2)
         + LINK_LENGTHS["wrist_to_tip"] * np.sin(t3))
    z = (LINK_LENGTHS["base_height"]
         + LINK_LENGTHS["upper_arm"] * np.cos(t1)
         + LINK_LENGTHS["forearm"] * np.cos(t2)
         + LINK_LENGTHS["wrist_to_tip"] * np.cos(t3))
    return np.array([r * np.cos(pan), r * np.sin(pan), z], dtype=np.float64)


def build_so101_pick_mdp(p_slip: float = 0.15):
    """Build finite stochastic MDP (S, A, P, R, mu0) over SO-101 tabletop states."""
    pan_grid = np.array([-0.30, 0.00, 0.30])   # shoulder_pan (rad)
    lift_grid = np.array([0.35, 0.60, 0.85])   # shoulder_lift (rad)
    grip_grid = np.array([1.20, 0.15])         # gripper: open=1.20, closed=0.15
    target_idx = (2, 2)                        # block at pan=+0.30, lift=0.85

    n_pan, n_lift, n_grip = len(pan_grid), len(lift_grid), len(grip_grid)
    n_phys = n_pan * n_lift * n_grip
    done_state = n_phys
    n_states = n_phys + 1
    actions = ["pan-", "pan+", "lift-", "lift+", "close_gripper", "lift_cube"]

    encode = lambda ip, il, ig: (ip * n_lift + il) * n_grip + ig
    decode = lambda s: (s // (n_lift * n_grip), (s // n_grip) % n_lift, s % n_grip)

    P = np.zeros((n_states, len(actions), n_states), dtype=np.float64)
    R = np.zeros((n_states, len(actions)), dtype=np.float64)
    P[done_state, :, done_state] = 1.0

    for s in range(n_phys):
        ip, il, ig = decode(s)
        at_cube = (ip, il) == target_idx
        for a_idx, a_name in enumerate(actions):
            if a_name == "lift_cube":
                if at_cube and ig == 1:
                    P[s, a_idx, done_state] = 1.0 - p_slip
                    P[s, a_idx, encode(ip, il, 0)] = p_slip
                    R[s, a_idx] = 10.0 * (1.0 - p_slip) - 0.5 * p_slip
                else:
                    P[s, a_idx, s] = 1.0
                    R[s, a_idx] = -0.3
                continue

            nip, nil, nig = ip, il, ig
            if a_name == "pan-": nip = max(0, ip - 1)
            elif a_name == "pan+": nip = min(n_pan - 1, ip + 1)
            elif a_name == "lift-": nil = max(0, il - 1)
            elif a_name == "lift+": nil = min(n_lift - 1, il + 1)
            elif a_name == "close_gripper": nig = 1 if at_cube else 0

            s_next = encode(nip, nil, nig)
            q_next = np.array([pan_grid[nip], lift_grid[nil], 0.85, 0.45, 0.0, grip_grid[nig]])
            table_hit = so101_forward_kinematics(q_next)[2] < 0.015
            if table_hit:
                s_next = s

            if s_next != s:
                P[s, a_idx, s_next], P[s, a_idx, s] = 1.0 - p_slip, p_slip
            else:
                P[s, a_idx, s] = 1.0

            safety_pen = 1.5 if table_hit else (0.4 if a_name == "close_gripper" and not at_cube else 0.0)
            R[s, a_idx] = -(0.15 + safety_pen)

    mu0 = np.zeros(n_states, dtype=np.float64)
    mu0[encode(0, 0, 0)] = 1.0
    return P, R, mu0, actions, encode


def evaluate_policy_exact(P: np.ndarray, R: np.ndarray, pi: np.ndarray, gamma: float):
    """Solve Bellman Expectation equation (I - gamma P^pi) V^pi = R^pi and compute Q^pi."""
    P_pi = np.einsum("sa,sat->st", pi, P)
    R_pi = np.einsum("sa,sa->s", pi, R)
    V_pi = np.linalg.solve(np.eye(P.shape[0]) - gamma * P_pi, R_pi)
    Q_pi = R + gamma * np.einsum("sat,t->sa", P, V_pi)
    return V_pi, Q_pi, P_pi


def solve_bellman_optimality(P: np.ndarray, R: np.ndarray, gamma: float, tol: float = 1e-12):
    """Compute Bellman Optimality fixed point V* and verify Theorems 1 & 2."""
    V = np.zeros(P.shape[0], dtype=np.float64)
    for _ in range(5000):
        V_new = np.max(R + gamma * np.einsum("sat,t->sa", P, V), axis=1)
        if np.max(np.abs(V_new - V)) < tol:
            V = V_new
            break
        V = V_new
    Q_star = R + gamma * np.einsum("sat,t->sa", P, V)
    pi_star = np.eye(P.shape[1])[np.argmax(Q_star, axis=1)]
    V_pi_star, _, P_pi_star = evaluate_policy_exact(P, R, pi_star, gamma)
    thm1_err = float(np.max(np.abs(V_pi_star - V)))
    thm2_res = float(np.max(np.abs(V - np.max(Q_star, axis=1))))
    return V, Q_star, pi_star, P_pi_star, thm1_err, thm2_res


def discounted_occupancy(P_pi: np.ndarray, pi: np.ndarray, mu0: np.ndarray, gamma: float, horizon: int = 400):
    """Compute d^pi(s, a) = (1 - gamma) * sum_{t>=0} gamma^t d_t^pi(s) pi(a|s)."""
    d_t, d_s = mu0.copy(), np.zeros_like(mu0)
    for t in range(horizon):
        d_s += (gamma ** t) * d_t
        d_t = d_t @ P_pi
    return (1.0 - gamma) * d_s[:, None] * pi


if __name__ == "__main__":
    P, R, mu0, actions, encode = build_so101_pick_mdp(p_slip=0.15)
    s0 = encode(0, 0, 0)
    gamma = 0.90

    pi_rand = np.full((P.shape[0], P.shape[1]), 1.0 / P.shape[1])
    V_rand, _, _ = evaluate_policy_exact(P, R, pi_rand, gamma)
    V_star, _, pi_star, P_star, thm1_err, thm2_res = solve_bellman_optimality(P, R, gamma)
    d_sa = discounted_occupancy(P_star, pi_star, mu0, gamma)

    print(f"Start s0={s0} | V^rand(s0)={V_rand[s0]:.4f} | V*(s0)={V_star[s0]:.4f}")
    print(f"Theorem 1 max|V^(pi*) - V*| = {thm1_err:.2e} | Theorem 2 residual = {thm2_res:.2e}")
    print(f"sum d*(s,a) = {np.sum(d_sa):.6f} | mu0^T V* = {mu0 @ V_star:.4f} | E_d[R]/(1-g) = {np.sum(d_sa * R)/(1-gamma):.4f}")

    for g in [0.0, 0.50, 0.90, 0.99]:
        V_g, _, pi_g, _, _, _ = solve_bellman_optimality(P, R, g)
        print(f"gamma={g:4.2f} -> horizon~{1/(1-g):5.1f} | V*(s0)={V_g[s0]:6.3f} | first action={actions[int(np.argmax(pi_g[s0]))]}")
```

**Observed Output:**
```text
Start s0=0 | V^rand(s0)=-2.2756 | V*(s0)=4.4734
Theorem 1 max|V^(pi*) - V*| = 6.08e-13 | Theorem 2 residual = 3.66e-13
sum d*(s,a) = 1.000000 | mu0^T V* = 4.4734 | E_d[R]/(1-g) = 4.4734
gamma=0.00 -> horizon~  1.0 | V*(s0)=-0.150 | first action=pan-
gamma=0.50 -> horizon~  2.0 | V*(s0)=-0.115 | first action=pan+
gamma=0.90 -> horizon~ 10.0 | V*(s0)= 4.473 | first action=pan+
gamma=0.99 -> horizon~100.0 | V*(s0)= 8.418 | first action=pan+
```

---

### Example 4 — Real-World LeRobot Case: Markov State Design & $\gamma$ Selection

When deploying RL with `gym_hil` / `HIL-SERL` on a physical `so101_follower`, **two MDP design choices** determine whether policies learn smoothly or fail mysteriously:

| Design Choice | Naive Formulation | Markov-Compliant SO-101 Formulation | Impact on Hardware Policy |
| :--- | :--- | :--- | :--- |
| **State $s_t$** | Joint positions $q_t \in \mathbb{R}^6$ only | $[q_t, \dot{q}_t, \tau_{\text{load}}, \text{wrist RGB}]$ | Joint angles alone cannot tell if a cable slipped out of `gripper` or how fast links are moving—violating the Markov assumption. Adding velocity $\dot{q}_t$ and servo load $\tau_{\text{load}}$ restores full observability. |
| **Discount $\gamma$** | $\gamma = 0.0$ or $\gamma = 0.50$ at $20\text{ Hz}$ | $\gamma = 0.95\text{–}0.99$ at $20\text{ Hz}$ | With $\gamma = 0.50$ (horizon $\approx 2$ steps $= 0.1\text{ s}$), the arm optimizes only immediate step costs instead of completing a $1.5\text{–}3.0\text{ s}$ reach-grasp-lift. Choosing $\gamma = 0.97$ gives $\frac{1}{1-\gamma} \approx 33\text{–}100$ steps ($\approx 1.7\text{–}5\text{ s}$). |

---

### Example 5 — Worked Numerical Example: 20 Hz Precision Grasp, Flow Conservation for $d^\pi$, & Horizon Truncation Bound

Suppose the `so101_follower` arm executes a $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$) precision grasp at `wrist_flex = 0.45 rad`, `wrist_roll = 0.00 rad` with discount $\gamma = 0.80$ (effective horizon $\frac{1}{1-\gamma} = 5$ steps $= 0.25\text{ s}$). Consider the 3-state MDP $\mathcal{S} = \{s_{\text{align}}, s_{\text{seat}}, s_{\text{thermal}}\}$ starting at $\mu_0(s_{\text{align}}) = 1.0$:
- **$s_{\text{align}}$** (`elbow_flex = 0.88 rad`, `gripper = 0.35 rad`, $12\text{ V}$ Feetech STS3215 load $\tau_{\text{load}} = 220/1000$):
  - Action $a_{\text{fine}}$ (`Δelbow_flex = +0.02 rad`, `Δgripper = -0.05 rad` per $20\text{ Hz}$ step): seats the grasp in $s_{\text{seat}}$ (`gripper = 0.15 rad`, $\tau_{\text{load}} = 380/1000$) w.p. $0.65$ with transition reward $r(s_{\text{seat}}, a_{\text{fine}}, s_{\text{align}}) = +10.0$; slips back to $s_{\text{align}}$ w.p. $0.25$ with $r = -0.80$; or over-torques into $s_{\text{thermal}}$ ($\tau_{\text{load}} = 850/1000 > 800$ safety cap) w.p. $0.10$ with $r = -15.0$.
  - Action $a_{\text{force}}$ (`Δelbow_flex = +0.05 rad` max step, `Δgripper = -0.15 rad`): transitions to $s_{\text{seat}}$ w.p. $0.75$ with $r = +9.0$ (includes `-1.0` current-spike penalty), or into $s_{\text{thermal}}$ w.p. $0.25$ with $r = -15.0$.
- **$s_{\text{seat}}$ and $s_{\text{thermal}}$** are absorbing terminal states ($P(s \mid s, a) = 1$, $R = 0$).

**Step 1 — Marginalize $r(s', a, s)$ into $R(s, a)$:**
$$R(s_{\text{align}}, a_{\text{fine}}) = 0.65(+10.0) + 0.25(-0.80) + 0.10(-15.0) = 6.50 - 0.20 - 1.50 = 4.80$$
$$R(s_{\text{align}}, a_{\text{force}}) = 0.75(+9.0) + 0.25(-15.0) = 6.75 - 3.75 = 3.00$$

**Step 2 — Evaluate $\pi_{\text{fine}}(s_{\text{align}}) = a_{\text{fine}}$ and solve Bellman Flow Conservation for $d^\pi$:**
Since $V^{\pi_{\text{fine}}}(s_{\text{seat}}) = V^{\pi_{\text{fine}}}(s_{\text{thermal}}) = 0$:
$$V^{\pi_{\text{fine}}}(s_{\text{align}}) = 4.80 + 0.80\big(0.25\, V^{\pi_{\text{fine}}}(s_{\text{align}})\big) = 4.80 + 0.20\, V^{\pi_{\text{fine}}}(s_{\text{align}}) \implies V^{\pi_{\text{fine}}}(s_{\text{align}}) = \frac{4.80}{0.80} = 6.00$$
By contrast, choosing $a_{\text{force}}$ gives $Q^*(s_{\text{align}}, a_{\text{force}}) = 3.00 < 6.00$, so $\pi_{\text{fine}}$ is optimal. Now compute $d^{\pi_{\text{fine}}}$ directly from the flow equation $d^\pi(s') = (1-\gamma)\mu_0(s') + \gamma \sum_{s,a} d^\pi(s,a) P(s'\mid s,a)$:
- At $s_{\text{align}}$: $d^\pi(s_{\text{align}}) = 0.20(1) + 0.80\big(0.25\,d^\pi(s_{\text{align}})\big) \implies 0.80\,d^\pi(s_{\text{align}}) = 0.20 \implies d^\pi(s_{\text{align}}, a_{\text{fine}}) = 0.25$.
- At $s_{\text{seat}}$: $d^\pi(s_{\text{seat}}) = 0 + 0.80\big(0.25(0.65) + d^\pi(s_{\text{seat}})\big) \implies 0.20\,d^\pi(s_{\text{seat}}) = 0.13 \implies d^\pi(s_{\text{seat}}) = 0.65$.
- At $s_{\text{thermal}}$: $d^\pi(s_{\text{thermal}}) = 0 + 0.80\big(0.25(0.10) + d^\pi(s_{\text{thermal}})\big) \implies 0.20\,d^\pi(s_{\text{thermal}}) = 0.02 \implies d^\pi(s_{\text{thermal}}) = 0.10$.
Check normalization and dual return: $0.25 + 0.65 + 0.10 = 1.00$, and:
$$J(\pi_{\text{fine}}) = \frac{1}{1 - 0.80}\big(0.25 \times 4.80 + 0.65 \times 0 + 0.10 \times 0\big) = 5 \times 1.20 = 6.00 = V^{\pi_{\text{fine}}}(s_{\text{align}})$$

**Step 3 — Horizon Truncation Bound at $20\text{ Hz}$:** Using $R_{\max} = \max_{s,a}|R(s,a)| = 4.80$, truncating rollouts at $H = 20$ steps ($1.0\text{ s}$ at $20\text{ Hz}$) incurs error at most $\frac{0.80^{20}}{0.20}(4.80) \approx 0.2767$; at $H = 40$ steps ($2.0\text{ s}$), the bound tightens to $\frac{0.80^{40}}{0.20}(4.80) \approx 0.0032$.

---

### Example 6 — Worked Numerical Example: 12V STS3215 Thermal-Load MDP, Optimality Theorems, & Suboptimality Bound

Analogous to the classic **Recycling Robot** MDP, model thermal management on `so101_follower` at $20\text{ Hz}$ with $\gamma = 0.80$ over two states:
- **$s_{\text{cool}}$**: STS3215 servos at $38^\circ\text{C}$, `shoulder_lift = 0.45 rad`, $12\text{ V}$ load $\tau_{\text{load}} = 300/1000$.
- **$s_{\text{warm}}$**: STS3215 servos at $56^\circ\text{C}$ (near $60^\circ\text{C}$ thermal limit), `shoulder_lift = 0.78 rad`, $\tau_{\text{load}} = 760/1000$.

Available actions:
- $a_{\text{pick}}$ (continue pick at $|\Delta q| \le 0.05\text{ rad/step}$): from $s_{\text{cool}}$, stays $s_{\text{cool}}$ w.p. $\alpha = 0.75$ and heats to $s_{\text{warm}}$ w.p. $0.25$ with $R(s_{\text{cool}}, a_{\text{pick}}) = +2.40$. From $s_{\text{warm}}$, succeeds w.p. $\beta = 0.50$ ($r=+2.00$) or hits a $60^\circ\text{C}$ fault resetting to $s_{\text{cool}}$ w.p. $0.50$ ($r=-6.00$), giving $R(s_{\text{warm}}, a_{\text{pick}}) = 0.50(2.00) + 0.50(-6.00) = -2.00$.
- $a_{\text{rest}}$ (hold $\Delta q = 0\text{ rad}$): stays in current state w.p. $1.0$ with $R(s, a_{\text{rest}}) = +0.50$.
- $a_{\text{cooldown}}$ (retract `shoulder_lift` by $-0.33\text{ rad}$ to offload gravity): transitions deterministically to $s_{\text{cool}}$ with $R(s, a_{\text{cooldown}}) = 0.00$.

**Step 1 — Verify $V^*$ and $\pi^*$ via Bellman Optimality Theorems 1 & 2:**
Under candidate policy $\pi^*(s_{\text{cool}}) = a_{\text{pick}}$, $\pi^*(s_{\text{warm}}) = a_{\text{cooldown}}$:
$$V^\pi(s_{\text{warm}}) = 0.00 + 0.80\,V^\pi(s_{\text{cool}})$$
$$V^\pi(s_{\text{cool}}) = 2.40 + 0.80\big(0.75\,V^\pi(s_{\text{cool}}) + 0.25(0.80\,V^\pi(s_{\text{cool}}))\big) = 2.40 + 0.76\,V^\pi(s_{\text{cool}}) \implies V^\pi(s_{\text{cool}}) = \frac{2.40}{0.24} = 10.00, \quad V^\pi(s_{\text{warm}}) = 8.00$$
Checking every action at both states confirms $V = [10.00, 8.00]^\top$ satisfies $V = \mathcal{T}^* V$:
- At $s_{\text{cool}}$: $Q^*(s_{\text{cool}}, a_{\text{pick}}) = 2.40 + 0.80(0.75 \times 10.00 + 0.25 \times 8.00) = 10.00$, $Q^*(s_{\text{cool}}, a_{\text{rest}}) = 0.50 + 0.80(10.00) = 8.50$, $Q^*(s_{\text{cool}}, a_{\text{cooldown}}) = 8.00 \implies \max_a Q^* = 10.00$.
- At $s_{\text{warm}}$: $Q^*(s_{\text{warm}}, a_{\text{cooldown}}) = 0.00 + 0.80(10.00) = 8.00$, $Q^*(s_{\text{warm}}, a_{\text{rest}}) = 0.50 + 0.80(8.00) = 6.90$, $Q^*(s_{\text{warm}}, a_{\text{pick}}) = -2.00 + 0.80(0.50 \times 8.00 + 0.50 \times 10.00) = 5.20 \implies \max_a Q^* = 8.00$.

By **Theorem 2**, $[10.00, 8.00]^\top$ is uniquely $V^*$, and by **Theorem 1**, $\pi^* = (a_{\text{pick}}, a_{\text{cooldown}})$ is globally optimal.

**Step 2 — Check the Approximate Value & Suboptimality Bounds:**
Suppose an imperfect critic overestimates the warm state and predicts $\hat{V} = [9.20, 9.60]^\top$:
- At $s_{\text{cool}}$: $Q^{\hat{V}}(s_{\text{cool}}, a_{\text{pick}}) = 2.40 + 0.80(0.75 \times 9.20 + 0.25 \times 9.60) = 9.84$ (beats $7.86$ for $a_{\text{rest}}$ and $7.36$ for $a_{\text{cooldown}}$).
- At $s_{\text{warm}}$: $Q^{\hat{V}}(s_{\text{warm}}, a_{\text{rest}}) = 0.50 + 0.80(9.60) = 8.18$ beats $Q^{\hat{V}}(s_{\text{warm}}, a_{\text{cooldown}}) = 7.36$ and $Q^{\hat{V}}(s_{\text{warm}}, a_{\text{pick}}) = 5.52$, so greedy $\hat{\pi}$ switches to $a_{\text{rest}}$ at $s_{\text{warm}}$!
- True value of $\hat{\pi}$: $V^{\hat{\pi}}(s_{\text{warm}}) = \frac{0.50}{1 - 0.80} = 2.50$ and $V^{\hat{\pi}}(s_{\text{cool}}) = \frac{2.40 + 0.80(0.25 \times 2.50)}{1 - 0.80 \times 0.75} = \frac{2.90}{0.40} = 7.25$.
- Verifying the bounds: $\|\hat{V} - V^*\|_\infty = \max(0.80, 1.60) = 1.60 \le \frac{\|\mathcal{T}^*\hat{V} - \hat{V}\|_\infty}{1 - \gamma} = \frac{1.42}{0.20} = 7.10$, and greedy suboptimality is:
  $$\|V^* - V^{\hat{\pi}}\|_\infty = \max(10.00 - 7.25,\; 8.00 - 2.50) = 5.50 \le \frac{2\gamma}{1 - \gamma}\|\hat{V} - V^*\|_\infty = 8 \times 1.60 = 12.80$$

---

### Example 7 — Runnable PyTorch Implementation: Tensorized Bellman Expectation & Optimality Fixed-Point Solver for 6-DOF SO-101 MDP

This standalone PyTorch script models all 6 `so101_follower` joints (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`) at $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$) with batched forward kinematics, $12\text{ V}$ Feetech STS3215 gravity/grasp load estimation, exact linear solves for $(I - \gamma P^\pi)V^\pi = R^\pi$ and Bellman flow occupancy $(I - \gamma (P^\pi)^\top)d_s^\pi = (1 - \gamma)\mu_0$, contraction tracking of $\mathcal{T}^*$, and verification of Theorems 1 & 2 plus the greedy suboptimality bound.

```python
import math
import torch

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]
LINK_LENGTHS = {
    "base_height": 0.115,
    "upper_arm": 0.116,
    "forearm": 0.135,
    "wrist_to_tip": 0.134,
}


def so101_fk_and_load(q: torch.Tensor):
    """Batched PyTorch FK & 12V Feetech STS3215 load proxy for 6-DOF SO-101."""
    pan, lift, elbow, wrist_f, wrist_r, grip = q.unbind(dim=-1)
    t1 = lift
    t2 = lift + elbow
    t3 = lift + elbow + wrist_f

    r = (
        LINK_LENGTHS["upper_arm"] * torch.sin(t1)
        + LINK_LENGTHS["forearm"] * torch.sin(t2)
        + LINK_LENGTHS["wrist_to_tip"] * torch.sin(t3)
    )
    z = (
        LINK_LENGTHS["base_height"]
        + LINK_LENGTHS["upper_arm"] * torch.cos(t1)
        + LINK_LENGTHS["forearm"] * torch.cos(t2)
        + LINK_LENGTHS["wrist_to_tip"] * torch.cos(t3)
    )
    pos = torch.stack([r * torch.cos(pan), r * torch.sin(pan), z], dim=-1)

    # Gravity torque proxy on shoulder_lift/elbow_flex + grasp load on gripper (0..1000 at 12V)
    gravity_load = 260.0 * torch.abs(torch.sin(t1)) + 140.0 * torch.abs(torch.sin(t2))
    grip_load = torch.where(grip < 0.30, 280.0, 40.0)
    tau_load = torch.clamp(gravity_load + grip_load, 0.0, 1000.0)
    return pos, torch.abs(wrist_r), tau_load


def build_so101_torch_mdp(
    p_slip: float = 0.12,
    dt: float = 0.05,
    dtype: torch.dtype = torch.float64,
):
    """Build tensorized SO-101 6-DOF reach-align-grasp-lift MDP at 20 Hz (dt=0.05 s)."""
    pan_vals = torch.tensor([-0.25, 0.00, 0.25], dtype=dtype)   # shoulder_pan (rad)
    lift_vals = torch.tensor([0.40, 0.65, 0.90], dtype=dtype)   # shoulder_lift (rad)
    elbow_vals = torch.tensor([0.75, 0.95], dtype=dtype)        # elbow_flex (rad)
    wrist_vals = torch.tensor([0.25, 0.45], dtype=dtype)        # wrist_flex (rad)
    roll_vals = torch.tensor([-0.40, 0.00], dtype=dtype)        # wrist_roll (rad)
    grip_vals = torch.tensor([1.20, 0.15], dtype=dtype)         # gripper: open=1.20, closed=0.15

    dims = (
        len(pan_vals), len(lift_vals), len(elbow_vals),
        len(wrist_vals), len(roll_vals), len(grip_vals),
    )
    n_phys = math.prod(dims)
    done_state = n_phys
    n_states = n_phys + 1

    actions = [
        "pan-", "pan+", "lift-", "lift+",
        "elbow+", "wrist_flex+", "roll_zero", "close_gripper", "lift_cube",
    ]
    n_actions = len(actions)
    target_cfg = (2, 2, 1, 1, 1)  # pan=+0.25, lift=0.90, elbow=0.95, wrist_flex=0.45, wrist_roll=0.00

    idx_grid = torch.cartesian_prod(*(torch.arange(d) for d in dims))
    q_all = torch.stack([
        pan_vals[idx_grid[:, 0]],
        lift_vals[idx_grid[:, 1]],
        elbow_vals[idx_grid[:, 2]],
        wrist_vals[idx_grid[:, 3]],
        roll_vals[idx_grid[:, 4]],
        grip_vals[idx_grid[:, 5]],
    ], dim=-1)
    pos_all, _, load_all = so101_fk_and_load(q_all)

    strides = []
    stride = 1
    for d in reversed(dims):
        strides.append(stride)
        stride *= d
    strides = list(reversed(strides))

    def encode(ip, il, ie, iw, ir, ig):
        return (
            ip * strides[0] + il * strides[1] + ie * strides[2]
            + iw * strides[3] + ir * strides[4] + ig * strides[5]
        )

    P = torch.zeros((n_states, n_actions, n_states), dtype=dtype)
    R = torch.zeros((n_states, n_actions), dtype=dtype)
    P[done_state, :, done_state] = 1.0

    for s in range(n_phys):
        ip, il, ie, iw, ir, ig = [int(v) for v in idx_grid[s]]
        at_pose = (ip, il, ie, iw, ir) == target_cfg
        for a_idx, a_name in enumerate(actions):
            if a_name == "lift_cube":
                if at_pose and ig == 1:
                    P[s, a_idx, done_state] = 1.0 - p_slip
                    P[s, a_idx, encode(ip, il, ie, iw, ir, 0)] = p_slip
                    R[s, a_idx] = 12.0 * (1.0 - p_slip) - 0.6 * p_slip
                else:
                    P[s, a_idx, s] = 1.0
                    R[s, a_idx] = -0.35
                continue

            nip, nil, nie, niw, nir, nig = ip, il, ie, iw, ir, ig
            if a_name == "pan-":
                nip = max(0, ip - 1)
            elif a_name == "pan+":
                nip = min(dims[0] - 1, ip + 1)
            elif a_name == "lift-":
                nil = max(0, il - 1)
            elif a_name == "lift+":
                nil = min(dims[1] - 1, il + 1)
            elif a_name == "elbow+":
                nie = min(dims[2] - 1, ie + 1)
            elif a_name == "wrist_flex+":
                niw = min(dims[3] - 1, iw + 1)
            elif a_name == "roll_zero":
                nir = 1
            elif a_name == "close_gripper":
                nig = 1 if at_pose else 0

            s_next = encode(nip, nil, nie, niw, nir, nig)
            z_next = float(pos_all[s_next, 2])
            r_next = float(torch.linalg.norm(pos_all[s_next, :2]))
            table_hit = (z_next < 0.015) or (r_next > 0.46)
            if table_hit:
                s_next = s

            dq_norm = float(torch.linalg.norm(q_all[s_next] - q_all[s]))
            load_cost = 0.0002 * float(load_all[s_next])
            step_cost = dt * 2.0 + 0.15 * dq_norm + load_cost
            if table_hit:
                step_cost += 1.5
            elif a_name == "close_gripper" and not at_pose:
                step_cost += 0.4

            if s_next != s:
                P[s, a_idx, s_next] = 1.0 - p_slip
                P[s, a_idx, s] = p_slip
            else:
                P[s, a_idx, s] = 1.0
            R[s, a_idx] = -step_cost

    mu0 = torch.zeros(n_states, dtype=dtype)
    mu0[encode(0, 0, 0, 0, 0, 0)] = 1.0
    return P, R, mu0, actions, q_all, encode


def bellman_expectation_solve(P: torch.Tensor, R: torch.Tensor, pi: torch.Tensor, gamma: float):
    """Exact linear solve for (I - gamma P^pi) V^pi = R^pi."""
    S = P.shape[0]
    eye = torch.eye(S, dtype=P.dtype, device=P.device)
    P_pi = torch.einsum("sa,sat->st", pi, P)
    R_pi = torch.einsum("sa,sa->s", pi, R)
    V_pi = torch.linalg.solve(eye - gamma * P_pi, R_pi)
    Q_pi = R + gamma * torch.einsum("sat,t->sa", P, V_pi)
    return V_pi, Q_pi, P_pi


def discounted_occupancy_exact(P_pi: torch.Tensor, pi: torch.Tensor, mu0: torch.Tensor, gamma: float):
    """Exact discounted occupancy d^pi(s, a) via Bellman flow conservation."""
    S = P_pi.shape[0]
    eye = torch.eye(S, dtype=P_pi.dtype, device=P_pi.device)
    d_s = torch.linalg.solve(eye - gamma * P_pi.T, (1.0 - gamma) * mu0)
    return d_s[:, None] * pi


def bellman_optimality_fixed_point(P: torch.Tensor, R: torch.Tensor, gamma: float, tol: float = 1e-12):
    """Solve V* = T*(V*) via Banach fixed-point iteration and verify Theorems 1 & 2."""
    V = torch.zeros(P.shape[0], dtype=P.dtype, device=P.device)
    contractions = []
    prev_diff = None
    iters = 0
    for k in range(5000):
        Q = R + gamma * torch.einsum("sat,t->sa", P, V)
        V_next = torch.max(Q, dim=1).values
        diff = float(torch.max(torch.abs(V_next - V)))
        if prev_diff is not None and prev_diff > 1e-14:
            contractions.append(diff / prev_diff)
        prev_diff = diff
        V = V_next
        iters = k + 1
        if diff < tol:
            break

    Q_star = R + gamma * torch.einsum("sat,t->sa", P, V)
    pi_star = torch.eye(P.shape[1], dtype=P.dtype)[torch.argmax(Q_star, dim=1)]
    V_pi_star, _, P_pi_star = bellman_expectation_solve(P, R, pi_star, gamma)
    thm1_err = float(torch.max(torch.abs(V_pi_star - V)))
    thm2_res = float(torch.max(torch.abs(V - torch.max(Q_star, dim=1).values)))
    max_contr = max(contractions) if contractions else 0.0
    return V, Q_star, pi_star, P_pi_star, iters, max_contr, thm1_err, thm2_res


if __name__ == "__main__":
    P, R, mu0, actions, q_all, encode = build_so101_torch_mdp(p_slip=0.12)
    s0 = encode(0, 0, 0, 0, 0, 0)
    gamma = 0.92

    pi_unif = torch.full((P.shape[0], P.shape[1]), 1.0 / P.shape[1], dtype=P.dtype)
    V_unif, _, _ = bellman_expectation_solve(P, R, pi_unif, gamma)
    V_star, Q_star, pi_star, P_star, iters, max_contr, thm1_err, thm2_res = (
        bellman_optimality_fixed_point(P, R, gamma)
    )
    d_star = discounted_occupancy_exact(P_star, pi_star, mu0, gamma)

    torch.manual_seed(7)
    V_hat = V_star + 0.15 * torch.randn_like(V_star)
    Q_hat = R + gamma * torch.einsum("sat,t->sa", P, V_hat)
    pi_hat = torch.eye(P.shape[1], dtype=P.dtype)[torch.argmax(Q_hat, dim=1)]
    V_pi_hat, _, _ = bellman_expectation_solve(P, R, pi_hat, gamma)
    eps_val = float(torch.max(torch.abs(V_hat - V_star)))
    subopt_actual = float(torch.max(V_star - V_pi_hat))
    subopt_bound = (2.0 * gamma / (1.0 - gamma)) * eps_val

    print(f"Joints: {JOINT_NAMES} | States={P.shape[0]} | Actions={P.shape[1]}")
    print(f"Start s0={s0} | q0={q_all[s0].tolist()}")
    print(f"V^unif(s0)={V_unif[s0]:.4f} | V*(s0)={V_star[s0]:.4f} | iters={iters} | max contraction={max_contr:.4f} <= gamma={gamma:.2f}")
    print(f"Theorem 1 ||V^(pi*) - V*||_inf={thm1_err:.2e} | Theorem 2 ||T*V* - V*||_inf={thm2_res:.2e}")
    print(f"sum d*(s,a)={float(d_star.sum()):.6f} | mu0^T V*={float(mu0 @ V_star):.4f} | E_d[R]/(1-g)={float((d_star * R).sum() / (1.0 - gamma)):.4f}")
    print(f"Noisy critic: ||V_hat - V*||_inf={eps_val:.4f} | ||V* - V^pi_hat||_inf={subopt_actual:.4f} <= bound={subopt_bound:.4f}")

    s_curr = s0
    traj_acts = []
    for _ in range(12):
        a_i = int(torch.argmax(pi_star[s_curr]))
        traj_acts.append(actions[a_i])
        s_curr = int(torch.argmax(P[s_curr, a_i]))
        if s_curr == P.shape[0] - 1:
            break
    print("Greedy rollout from s0:", " -> ".join(traj_acts))
```

**Observed Output:**
```text
Joints: ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper'] | States=145 | Actions=9
Start s0=0 | q0=[-0.25, 0.4, 0.75, 0.25, -0.4, 1.2]
V^unif(s0)=-2.9754 | V*(s0)=4.0562 | iters=39 | max contraction=0.8981 <= gamma=0.92
Theorem 1 ||V^(pi*) - V*||_inf=3.72e-13 | Theorem 2 ||T*V* - V*||_inf=2.38e-13
sum d*(s,a)=1.000000 | mu0^T V*=4.0562 | E_d[R]/(1-g)=4.0562
Noisy critic: ||V_hat - V*||_inf=0.4737 | ||V* - V^pi_hat||_inf=0.0616 <= bound=10.8949
Greedy rollout from s0: wrist_flex+ -> pan+ -> pan+ -> elbow+ -> roll_zero -> lift+ -> lift+ -> close_gripper -> lift_cube
```

---

## 4. SO-101 Hardware Safety & Practical Tips

- **Preventing Stall & Overheating via Step Costs:** Feetech STS3215 servos deliver up to $30\text{ kg}\cdot\text{cm}$ stall torque at $12\text{ V}$ but overheat rapidly above $60^\circ\text{C}$. If your MDP uses $\gamma \to 1$ with **zero step penalty**, the policy has no urgency and may hover or press into the table, spiking sustained servo load ($>80\%$). Always include a small negative step/control cost $-c\|a_t\|_2^2 - c_{\text{step}}$ so shortest safe paths strictly dominate stalling.
- **Clamping Deltas & Table Z-Floor inside $P(s' \mid s, a)$:** Encode physical safety limits directly into the transition boundary: clamp $|\Delta q_i| \le 0.05\text{ rad}$ per step at $20\text{ Hz}$, block pitch joints (`shoulder_lift`, `elbow_flex`, `wrist_flex`) if forward kinematics predicts $z_{\text{ee}} < 0.015\text{ m}$ or reach $r > 0.46\text{ m}$, and keep a $12\text{ V}$ kill switch accessible during exploration.
- **Avoid Reward-Hacking Loops in $R(s, a)$:** Never assign large positive rewards to *intermediate* non-terminal actions (e.g., `+5.0` every time `gripper` closes) without an equal penalty for re-opening; otherwise $V^\pi$ can grow by repeatedly opening and closing on the block instead of lifting!

---

## 5. Hands-On Exercises

1. **Markov Property in Physical Manipulation:** Suppose your SO-101 policy receives only encoder angles $q_t \in \mathbb{R}^6$ while lifting two visually identical cubes ($40\text{ g}$ vs. $350\text{ g}$). Explain why $s_t = q_t$ violates the Markov assumption, and identify two telemetry channels from `so101_follower` that restore Markovian dynamics.

<details><summary>Solution</summary>

With $s_t = q_t$ alone, two histories—one holding a $40\text{ g}$ cube and one holding a $350\text{ g}$ cube—produce the same $q_t$ while stationary, yet applying the same `shoulder_lift` command yields very different next states $q_{t+1}$ (sagging/slipping under $350\text{ g}$), violating $P(S_{t+1} \mid S_t, A_t) = P(S_{t+1} \mid H_t, A_t)$. Adding **joint velocities** $\dot{q}_t$ and **Feetech STS3215 servo load** $\tau_{\text{load}}$ (plus a short frame/action history if needed) lets the state reflect gravitational load and momentum, making $s_t$ a sufficient statistic of the history.

</details>

2. **Trajectory & State Visitation Probabilities:** A 3-state SO-101 chain $\mathcal{S} = \{s_0, s_1, s_2\}$ ($s_2$ absorbing) starts at $\mu_0(s_0) = 1$. Under deterministic policy $\pi(s_0) = a_{\text{reach}}$, $\pi(s_1) = a_{\text{grasp}}$, transitions are $P(s_1 \mid s_0, a_{\text{reach}}) = 0.8$ ($0.2$ stay at $s_0$) and $P(s_2 \mid s_1, a_{\text{grasp}}) = 0.9$ ($0.1$ stay at $s_1$). Compute $P^\pi(\tau)$ for $\tau = (s_0, a_{\text{reach}}, s_1, a_{\text{grasp}}, s_2)$ and compute $d_2^\pi(s)$ for all $s \in \mathcal{S}$.

<details><summary>Solution</summary>

- **Trajectory probability:**
  $$P^\pi(\tau) = \mu_0(s_0)\,\pi(a_{\text{reach}}\mid s_0)\,P(s_1\mid s_0, a_{\text{reach}})\,\pi(a_{\text{grasp}}\mid s_1)\,P(s_2\mid s_1, a_{\text{grasp}}) = 1 \cdot 1 \cdot 0.8 \cdot 1 \cdot 0.9 = 0.72$$
- **State visitation distributions:**
  - $t=0$: $d_0^\pi = [1.0,\; 0.0,\; 0.0]$.
  - $t=1$: $d_1^\pi = [0.2,\; 0.8,\; 0.0]$.
  - $t=2$: $d_2^\pi(s_0) = 0.2(0.2) = 0.04$, $d_2^\pi(s_1) = 0.2(0.8) + 0.8(0.1) = 0.24$, $d_2^\pi(s_2) = 0.8(0.9) = 0.72$. Check: $0.04 + 0.24 + 0.72 = 1.00$.

</details>

3. **Bellman Expectation & Discounted Occupancy $d^\pi$:** An SO-101 thermal-aware loop has states $\{s_A, s_B\}$, $\gamma = 0.8$, $\mu_0(s_A) = 1$, and deterministic policy $\pi$. From $s_A$, $P^\pi(s_A \mid s_A) = 0.5$, $P^\pi(s_B \mid s_A) = 0.5$, and $R(s_A, \pi(s_A)) = 2$; $s_B$ is absorbing with $R(s_B, \pi(s_B)) = 0$. Solve for $V^\pi(s_A)$, compute $d^\pi(s_A, \pi(s_A))$ and $d^\pi(s_B, \pi(s_B))$, and verify $V^\pi(s_A) = \frac{1}{1-\gamma}\sum_s d^\pi(s, \pi(s)) R(s, \pi(s))$.

<details><summary>Solution</summary>

1. **Bellman Expectation:** $V^\pi(s_B) = 0$. For $s_A$:
   $$V^\pi(s_A) = 2 + 0.8\big(0.5\,V^\pi(s_A) + 0.5(0)\big) = 2 + 0.4\,V^\pi(s_A) \implies 0.6\,V^\pi(s_A) = 2 \implies V^\pi(s_A) = \frac{10}{3} \approx 3.3333$$
2. **Discounted Occupancy:** Since $d_t^\pi(s_A) = 0.5^t$,
   $$d^\pi(s_A, \pi(s_A)) = (1 - 0.8)\sum_{t=0}^\infty (0.8 \cdot 0.5)^t = \frac{0.2}{1 - 0.4} = \frac{1}{3}, \qquad d^\pi(s_B, \pi(s_B)) = 1 - \frac{1}{3} = \frac{2}{3}$$
3. **Return Verification:** $\frac{1}{1 - 0.8}\left(\frac{1}{3}\cdot 2 + \frac{2}{3}\cdot 0\right) = 5 \cdot \frac{2}{3} = \frac{10}{3} = V^\pi(s_A)$.

</details>

4. **Bellman Optimality Action Selection (Theorem 1):** In Example 2 ($\gamma = 0.8$, $V^*(s_{\text{grasp}}) = 10.0$, $V^*(s_{\text{hover}}) = 7.25$), suppose we add a fast high-torque action $a_{\text{slam}}$ at $s_{\text{hover}}$ that reaches $s_{\text{grasp}}$ with probability $1.0$ but incurs a servo-load penalty yielding $R(s_{\text{hover}}, a_{\text{slam}}) = -1.5$. Compute $Q^*(s_{\text{hover}}, a_{\text{slam}})$ and state whether $\pi^*(s_{\text{hover}})$ changes.

<details><summary>Solution</summary>

$$Q^*(s_{\text{hover}}, a_{\text{slam}}) = -1.5 + 0.8\big(1.0 \cdot V^*(s_{\text{grasp}})\big) = -1.5 + 0.8(10.0) = 6.50$$
Because $Q^*(s_{\text{hover}}, a_{\text{slam}}) = 6.50 < 7.25 = Q^*(s_{\text{hover}}, a_{\text{pick}})$, by Bellman Optimality Theorem 1 the optimal policy $\pi^*(s_{\text{hover}}) = \arg\max_a Q^*(s_{\text{hover}}, a)$ **does not change** and still selects the safer $a_{\text{pick}}$ action.

</details>

---

## 6. Key Takeaways

- MDPs extend contextual bandits to **sequential control** where actions alter future states; choosing telemetry ($q_t, \dot{q}_t, \tau_{\text{load}}$, camera) that satisfies the **Markov assumption** is essential on physical hardware.
- The **discount factor** $\gamma \in [0, 1)$ guarantees bounded infinite-horizon returns ($\le R_{\max}/(1-\gamma)$) and sets an effective planning horizon of $\approx \frac{1}{1-\gamma}$ steps.
- **Bellman Expectation Equations** turn policy evaluation into a linear system $(I - \gamma P^\pi) V^\pi = R^\pi$ and link state values directly to the **discounted state-action distribution** $d^\pi$.
- By **Bellman Optimality Theorems 1 & 2**, the Bellman Optimality Equation admits a **unique** fixed point $V^*$, and any greedy deterministic policy $\pi^*(s) = \arg\max_a Q^*(s, a)$ is globally optimal—setting the stage for **Value Iteration** in Module 04.

[← Previous: Module 02](02-contextual-bayesian-bandits.md) · [Course Home](../index.md) · [Next: Module 04 →](04-value-iteration.md)
