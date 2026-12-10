[Course Home](../index.md) · [SO-101 Guide](../so101-guide.md) · [← Previous: Module 07](07-approximate-policy-iteration.md) · [Next: Module 09 →](09-n-step-bootstrapping.md)

# Module 08: Q-Learning & SARSA

> **Source Lecture:** `L08_q_learning_sarsa.pdf` · **Signature SO-101 Task:** Safe vs. risky tabletop navigation around a fragile coffee mug (cliff-walking on SO-101)

> **Interactive Lab:** [Launch Notebook (08_q_learning_sarsa.ipynb)](../notebooks/08_q_learning_sarsa.ipynb ':ignore')

---

## Learning Objectives

By the end of this module, you will be able to:

1. Explain how **model-free** agents estimate $Q^\pi(s,a)$ directly from sampled episodes or transitions without knowing $P(s' \mid s,a)$ or $R(s,a)$.
2. Derive the **Monte-Carlo (MC)** and **Temporal Difference TD(0)** updates from moving averages, and contrast their bias, variance, and Markov assumptions.
3. Prove intuitively why **$\epsilon$-greedy policy improvement** and **GLIE** schedules guarantee coverage while converging toward greedy optimality.
4. Distinguish **on-policy** control (**SARSA**) from **off-policy** control (**Q-Learning**) mathematically and behaviorally in risky environments like cliff-walking around a fragile mug.
5. State the **Robbins-Monro** step-size and exploration conditions required for tabular convergence of SARSA and Q-Learning to $Q^*$.

---

## 1. Why This Matters on the Hugging Face SO-101 Arm

In earlier modules, Dynamic Programming assumed exact transition probabilities $P(s' \mid s, a)$, and Approximate Policy Iteration still leaned on repeated roll-out evaluation phases. On a real **Hugging Face SO-101 (`so101_follower`)** powered by six **Feetech STS3215** serial servos (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`), you rarely have a perfect analytical dynamics model: 3D-printed PLA/PETG link flex, cable drag on the USB BusLinker, servo backlash, and tabletop friction cannot be written down cleanly in closed form.

Worse, exploration has physical stakes. Imagine commanding the SO-101 to carry a small component from the left side of a desk to a bin on the right while a **fragile ceramic coffee mug** sits directly along the shortest path:

- Should the policy learn a **high-speed, mug-skimming trajectory** assuming zero future execution noise (optimal under a deterministic greedy policy)?
- Or should it learn a **wider, higher-clearance arc** via `shoulder_pan` and `shoulder_lift` because $\epsilon$-greedy exploration might occasionally inject a random command during live training?

That exact tension is the heart of **Q-Learning vs. SARSA**—and why off-policy Q-Learning also underpins modern LeRobot replay-buffer pipelines where the robot learns from `so101_leader` teleoperation demos stored alongside online trials.

---

## 2. Core Theory & Mathematics

### 2.1 From Approximate Policy Iteration to Model-Free Data Generation

Recall from Module 07 that exact **Policy Iteration** outputs a sequence of policies $\{\pi_0, \pi_1, \dots, \pi_T\}$ with guaranteed monotonic improvement using $Q^\pi(s,a) = r(s,a) + \gamma \mathbb{E}_{s' \sim P(\cdot \mid s,a)}[V^\pi(s')]$. When $\mathcal{S}$ is large or continuous, **Approximate Policy Iteration** replaces exact evaluation with a function approximator (linear, neural network, or non-parametric) trained via least-squares regression directly on $Q: \mathcal{S} \times \mathcal{A} \to [0, \frac{1}{1-\gamma}]$ (for bounded rewards $r \in [0,1]$). Directly approximating $Q$ allows us to drop knowledge of the MDP transition and reward models $(P, R)$ completely, provided we still discretize or enumerate actions for $\arg\max_a \hat{Q}(s,a)$.

#### Distribution Shift & Oscillation (Wen Sun)
In standard supervised regression over a fixed distribution $D$, observing noisy labels $y_i = f(x_i) + \epsilon_i$ ($\mathbb{E}[\epsilon_i] = 0$, $|\epsilon_i| \le c$) lets Empirical Risk Minimization (ERM) generalize under $D$. However, in RL, updating the policy from $\pi$ to $\pi'$ shifts the induced state-action occupancy from $D = d_{\mu_0}^\pi$ to $D' = d_{\mu_0}^{\pi'} \neq D$:
- Because the regression fit is only accurate under $d_{\mu_0}^\pi$, **monotonic policy improvement is no longer guaranteed**, and policies can oscillate across iterations.
- Avoiding oscillation requires a **strong state-action coverage assumption**—every relevant $(s,a)$ must remain sufficiently visited (motivating $\epsilon$-greedy exploration in Section 2.5).

#### Roll-In & Roll-Out Data Generation
When $(P, R)$ is unknown, we estimate $Q^\pi(s,a)$ from sampled trajectories in two phases:

1. **Roll-in:** Sample a random horizon $h \sim (1-\gamma)\gamma^h$, start from $s_0 \sim \mu_0$, and follow $\pi$ for $h$ steps to visit $(s_h, a_h)$ under the discounted occupancy distribution $\mathbb{P}_h^\pi(s,a; s_0)$.
2. **Roll-out & target computation:** Execute $a$ from $s$, observe $r(s,a)$, and generate subsequent transitions to form a supervision target $y_k$.

Different ways of constructing $y_k$ separate **Monte-Carlo** methods from **Temporal Difference** methods. *(Edge case for infinite-horizon tasks: true episodic MC cannot terminate naturally, so we adapt roll-outs via a geometric random-termination trick—at each step, terminate with probability $1-\gamma$ and return the undiscounted sum $y = \sum r_h$, whose expectation equals the discounted return.)*

### 2.2 Monte-Carlo (MC) Updates & Moving Averages

**Monte-Carlo** waits until an episode terminates at step $T$ and sets the supervision target to the full observed discounted return:
$$y_k = G_t = \sum_{h=0}^{T-t-1} \gamma^h r_{t+h}.$$

With a function approximator $\hat{Q}_\theta$, least-squares regression $\min_\theta \mathbb{E}[(G_t - \hat{Q}_\theta(s_t, a_t))^2]$ converges to the conditional mean $\mathbb{E}_\pi[G_t \mid s_t, a_t] = Q^\pi(s_t, a_t)$ (either via batch regression over stored episodes or online updates per sample, though online updates are less stable). When the state-action space is small enough for a table, we derive tabular updates from the incremental definition of an arithmetic mean over $k$ samples:
$$\mu_k = \frac{1}{k}\sum_{j=1}^k x_j = \frac{1}{k}\Bigl(x_k + (k-1)\mu_{k-1}\Bigr) = \mu_{k-1} + \frac{1}{k}\bigl(x_k - \mu_{k-1}\bigr).$$

In RL control, policies evolve over time (**non-stationarity**), so older returns become stale. Replacing $\frac{1}{k}$ with a constant step size $\alpha \in (0, 1]$ yields an **exponential recency-weighted average**:
$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \Bigl( G_t - Q(s_t, a_t) \Bigr), \qquad \mu_k = (1-\alpha)^k \mu_0 + \sum_{i=1}^k \alpha(1-\alpha)^{k-i} x_i,$$
where the weights $(1-\alpha)^k + \sum_{i=1}^k \alpha(1-\alpha)^{k-i} = 1$ decay past samples geometrically.

| Method | Bias | Variance | Episode Requirement | Function Approx. & Init Sensitivity |
| :--- | :--- | :--- | :--- | :--- |
| **Monte-Carlo (MC)** | **Zero bias** ($\mathbb{E}[G_t] = Q^\pi$) | **High** (depends on entire random sequence of actions, transitions, rewards) | **Episodic only** (needs termination or $(1-\gamma)$ trick) | Good convergence even with function approx.; low sensitivity to $Q_0$ |
| **Temporal Difference TD(0)** | **Biased initially** (uses estimate $Q$, not true $Q^\pi$) | **Low** (depends on one transition & next action) | **Online / continuing** (updates at every step) | Higher sensitivity to $Q_0$; **not always convergent** with function approx. |

### 2.3 Temporal Difference TD(0) & Bootstrapping

Instead of waiting for termination, **Temporal Difference (TD)** updates at *every timestep* after a single transition $(s_t, a_t, r_t, s_{t+1})$ using **bootstrapping**—substituting our current estimate $Q(s_{t+1}, a')$ for the true remaining value:
$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \underbrace{\Bigl[ r_t + \gamma Q(s_{t+1}, a') - Q(s_t, a_t) \Bigr]}_{\text{TD error } \delta_t}.$$

Key properties and edge cases of TD(0):
- **Why TD is biased (and when it wouldn't be):** The true Bellman target $r_t + \gamma Q^\pi(s_{t+1}, a')$ has expectation $\mathbb{E}_\pi[r_t + \gamma Q^\pi(s_{t+1}, a') \mid s_t, a_t] = Q^\pi(s_t, a_t)$ (unbiased). Because TD plugs in the current running estimate $Q \neq Q^\pi$, the target is biased early in training; that bias vanishes as $Q \to Q^\pi$.
- **Markov vs. Non-Markov environments:** TD exploits the **Markov property** (that $s_{t+1}$ summarizes the entire past), producing many more learning updates from the same experience and converging faster than MC in Markov tasks. **Conversely, in non-Markov (partially observable) environments, MC can outperform TD** because MC does not bootstrap from an incomplete state representation.
- **Function approximation & terminal edge case:** While TD updates can be run online or in batches with function approximators, combining bootstrapping, off-policy updates, and function approximation does *not* always converge (the Deadly Triad). In tabular implementations, terminal states must satisfy $Q(s_{\text{terminal}}, \cdot) \equiv 0$ so the TD target at termination reduces cleanly to $r_t$.

### 2.4 "Driving Home" Intuition on SO-101 & MC vs. TD vs. DP

In the classic *Driving Home* example (Sutton & Barto; David Silver), a commuter updates their predicted remaining drive time at every checkpoint rather than waiting until reaching the garage. Translating this to an SO-101 arm executing a 4-stage tabletop pick-and-place route (`home` $\to$ `mug_clearance` $\to$ `pre_grasp` $\to$ `drop_tray`):

- Suppose the arm clears the mug cleanly, then encounters unexpected servo load slowdown between `pre_grasp` and `drop_tray` (e.g., payload friction spikes from $3\text{ s}$ predicted to $8\text{ s}$).
- **MC** learns nothing until `drop_tray` is reached at episode end, then adjusts every prior state estimate toward the final total time.
- **TD(0)** updates the estimate at `mug_clearance` **immediately** upon observing the slow `pre_grasp` transition—no need to wait for the episode to finish!

```mermaid
flowchart TD
    Root["Backup Strategy for Value Estimation"]
    Root --> Full["Full-Width Expectation (Needs P, R)"]
    Root --> Sample["Sample Transitions (Model-Free)"]
    Full --> DP["Dynamic Programming (Bootstraps + Full Width)"]
    Full --> Exh["Exhaustive Search (No Bootstrapping + Full Width)"]
    Sample --> MC["Monte-Carlo (No Bootstrapping, Full Episode)"]
    Sample --> TD["TD / SARSA / Q-Learning (Bootstraps + Sampled)"]
```

### 2.5 Exploration, $\epsilon$-Greedy Policy Improvement & GLIE

To avoid distribution-shift collapse and satisfy state-action coverage, we maintain exploration with an **$\epsilon$-greedy policy** over $m = |\mathcal{A}|$ actions:
$$\pi(a \mid s) = \begin{cases} 1 - \epsilon + \dfrac{\epsilon}{m}, & \text{if } a = \arg\max_{a' \in \mathcal{A}} Q(s, a') \\ \dfrac{\epsilon}{m}, & \text{otherwise.} \end{cases}$$

**Theorem ($\epsilon$-Greedy Policy Improvement):** *For any $\epsilon$-greedy policy $\pi$, the new $\epsilon$-greedy policy $\pi'$ constructed with respect to $Q^\pi$ satisfies $V^{\pi'}(s) \ge V^\pi(s)$ for all $s \in \mathcal{S}$.*

**Proof:** For any state $s \in \mathcal{S}$ and $\epsilon \in [0, 1)$, expand the expected action-value under $\pi'$:
$$Q^\pi(s, \pi'(s)) = \sum_{a \in \mathcal{A}} \pi'(a \mid s) Q^\pi(s, a) = \frac{\epsilon}{m} \sum_{a \in \mathcal{A}} Q^\pi(s, a) + (1 - \epsilon) \max_{a \in \mathcal{A}} Q^\pi(s, a).$$
Because $\pi$ is itself $\epsilon$-greedy, every action satisfies $\pi(a \mid s) \ge \frac{\epsilon}{m}$, so the normalized weights $w(a) = \frac{\pi(a \mid s) - \epsilon/m}{1 - \epsilon}$ satisfy $w(a) \ge 0$ and $\sum_{a \in \mathcal{A}} w(a) = \frac{1 - m(\epsilon/m)}{1 - \epsilon} = 1$. Since the maximum of a set dominates any convex combination over that set:
$$\max_{a \in \mathcal{A}} Q^\pi(s, a) \ge \sum_{a \in \mathcal{A}} \frac{\pi(a \mid s) - \epsilon/m}{1 - \epsilon} Q^\pi(s, a).$$
Substituting this bound back gives:
$$Q^\pi(s, \pi'(s)) \ge \frac{\epsilon}{m} \sum_{a \in \mathcal{A}} Q^\pi(s, a) + (1 - \epsilon) \sum_{a \in \mathcal{A}} \frac{\pi(a \mid s) - \epsilon/m}{1 - \epsilon} Q^\pi(s, a) = \sum_{a \in \mathcal{A}} \pi(a \mid s) Q^\pi(s, a) = V^\pi(s).$$
By the Policy Improvement Theorem, $Q^\pi(s, \pi'(s)) \ge V^\pi(s)$ for all $s \in \mathcal{S}$ implies $V^{\pi'}(s) \ge V^\pi(s)$ for all $s \in \mathcal{S}$ (and for $\epsilon = 1$, $\pi' = \pi$ holds trivially). $\blacksquare$

To reach the *deterministic* optimal policy $Q^*$ instead of plateauing at an $\epsilon$-soft policy, we use **GLIE (Greedy in the Limit with Infinite Exploration)**:
1. Every state-action pair $(s, a)$ is visited infinitely many times: $\lim_{k \to \infty} N_k(s,a) = \infty$.
2. The policy converges to the pure greedy policy: $\lim_{k \to \infty} \pi_k(a \mid s) = \mathbb{I}\!\left(a = \arg\max_{a'} Q_k(s,a')\right)$.

For example, setting $\epsilon_k = \frac{1}{k}$ as episode $k \to \infty$ satisfies $\sum_{k=1}^\infty \epsilon_k = \infty$ (divergent harmonic series ensuring infinite exploration) while $\lim_{k \to \infty} \epsilon_k = 0$. Applying GLIE with Monte-Carlo control converges to $Q^*$. In TD control, however, choosing the next action $a'$ inside the TD target $r_t + \gamma Q(s_{t+1}, a')$ splits into two distinct algorithms.

### 2.6 On-Policy (SARSA) vs. Off-Policy (Q-Learning)

- **On-Policy ("learn by what you do"):** The target policy $\pi$ being evaluated/improved is the *exact same* behavior policy $\mu$ generating actions.
- **Off-Policy ("learn by looking at someone else"):** Actions are generated by an exploratory behavior policy $\mu$ (or human teleoperation / replay buffer), while updates target a separate optimal greedy policy $\pi$. Off-policy learning lets an agent:
  - Learn from observing human demonstrations (e.g., `so101_leader` teleop) or other agents.
  - Reuse past transitions stored in a replay buffer.
  - Learn the optimal deterministic policy while safely executing exploratory actions.
  - Learn multiple target policies simultaneously from a single exploratory data stream.

#### Algorithm 1: SARSA (On-Policy TD Control)

Introduced by Rummery & Niranjan (1994) and named **SARSA** by Sutton (1996) after the quintuple $(s_t, a_t, r_t, s_{t+1}, a_{t+1})$, SARSA samples $a_{t+1}$ from the *same* $\epsilon$-greedy policy $\pi$ it executes:
$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \Bigl[ r_t + \gamma Q(s_{t+1}, a_{t+1}) - Q(s_t, a_t) \Bigr].$$

```text
Initialize Q(s, a) arbitrarily (0 for terminal states)
For each episode:
    Observe s_0; choose a_0 ~ eps-greedy(Q(s_0, .))
    For t = 0, 1, 2, ... until s_t is terminal:
        Execute a_t, observe r_t, s_{t+1}
        Choose a_{t+1} ~ eps-greedy(Q(s_{t+1}, .))
        Q(s_t, a_t) <- Q(s_t, a_t) + alpha * [r_t + gamma * Q(s_{t+1}, a_{t+1}) - Q(s_t, a_t)]
        s_t <- s_{t+1},  a_t <- a_{t+1}
```

#### Algorithm 2: Q-Learning (Off-Policy TD Control)

Introduced by Watkins (1989) and Watkins & Dayan (1992), **Q-Learning** decouples execution from evaluation: it acts using behavior policy $\mu$ (e.g., $\epsilon$-greedy), but updates toward the **greedy maximum** over $s_{t+1}$:
$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \Bigl[ r_t + \gamma \max_{a' \in \mathcal{A}} Q(s_{t+1}, a') - Q(s_t, a_t) \Bigr].$$

```text
Initialize Q(s, a) arbitrarily (0 for terminal states)
For each episode:
    Observe s_0
    For t = 0, 1, 2, ... until s_t is terminal:
        Choose a_t ~ eps-greedy(Q(s_t, .))       # behavior policy mu
        Execute a_t, observe r_t, s_{t+1}
        Q(s_t, a_t) <- Q(s_t, a_t) + alpha * [r_t + gamma * max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t)]
        s_t <- s_{t+1}
```

### 2.7 Convergence Conditions (Robbins-Monro), Edge Cases & DP Correspondence

Both tabular **Q-Learning** (Watkins & Dayan, 1992) and tabular **SARSA** (Singh, Jaakkola, Littman & Szepesvári, 2000) converge with probability $1$ to $Q^*$ provided:
1. All state-action pairs $(s,a)$ are visited infinitely often (GLIE for SARSA so $\pi \to$ greedy; any infinite-coverage behavior policy $\mu$ for Q-Learning).
2. The step-size sequence $\alpha_t(s,a)$ satisfies the **Robbins-Monro stochastic approximation conditions** (Robbins & Monro, 1951):
   $$\sum_{t=0}^\infty \alpha_t(s, a) = \infty \qquad \text{and} \qquad \sum_{t=0}^\infty \alpha_t(s, a)^2 < \infty.$$
   - *Why both conditions matter:* $\sum \alpha_t = \infty$ guarantees step sizes are large enough to overcome arbitrary initial conditions $Q_0$ and noise, while $\sum \alpha_t^2 < \infty$ ensures accumulated estimation variance vanishes asymptotically. For instance, $\alpha_t = 1 / N(s,a)$ or $\alpha_t = N(s,a)^{-0.7}$ satisfies both, whereas a fixed $\alpha = 0.1$ violates the second condition and retains bounded oscillation around $Q^*$.

**Behavioral difference with untuned (fixed) $\epsilon > 0$ (Cliff-Walking):**
- **SARSA** accounts for its own $\epsilon$-greedy exploration inside $Q(s_{t+1}, a_{t+1})$. Near a catastrophic cliff (or fragile mug), random $\epsilon$-moves occasionally strike the hazard, pulling down the value of adjacent cells. SARSA therefore learns the **safe detour**.
- **Q-Learning** ignores the exploratory slip inside $\max_{a'} Q(s_{t+1}, a')$, learning the **optimal shortest path** along the cliff edge. Because it *still acts* $\epsilon$-greedily during training, it suffers occasional cliff falls and worse online training returns—until $\epsilon$ is turned off at deployment.

**Practical Edge Case — Maximization Bias:** In finite noisy samples, Jensen's inequality gives $\mathbb{E}[\max_{a'} Q(s', a')] \ge \max_{a'} \mathbb{E}[Q(s', a')]$, causing Q-Learning to systematically overestimate noisy state-action values (which later motivates Double Q-Learning).

| Algorithm | DP Full-Width Analog | Target Equation | Policy Learned ($\epsilon > 0$) |
| :--- | :--- | :--- | :--- |
| **TD(0) Prediction** | DP Policy Evaluation (Iterative) | $r_t + \gamma V(s_{t+1})$ | Evaluates fixed $\pi$ |
| **SARSA** | DP Policy Iteration (on $Q^\pi$) | $r_t + \gamma Q(s_{t+1}, a_{t+1})$ | Safe $\epsilon$-aware path |
| **Q-Learning** | DP Value Iteration (on $Q^*$) | $r_t + \gamma \max_{a'} Q(s_{t+1}, a')$ | Optimal greedy edge path |

---

## 3. Worked SO-101 Examples

### Example 1 — SO-101 Problem Formulation: Tabletop Mug Cliff-Walking

We formulate tabletop navigation around a fragile ceramic coffee mug as a $4 \times 6$ discrete joint-waypoint MDP on the SO-101 arm:

- **Controlled joints & fixed transport joints:**
  - Row $r \in \{0, 1, 2, 3\}$ maps to a coupled vertical clearance pose `(shoulder_lift, elbow_flex)` where row $r=3$ is **low tabletop skim** (`shoulder_lift = 0.55 rad`, `elbow_flex = 0.65 rad`, $z_{\text{ee}} \approx 0.04\text{ m}$) and row $r=0$ is **high safe clearance** (`shoulder_lift = -0.35 rad`, `elbow_flex = 0.25 rad`, $z_{\text{ee}} \approx 0.24\text{ m}$).
  - Column $c \in \{0, 1, 2, 3, 4, 5\}$ maps to base yaw `shoulder_pan` $\in [-0.75, +0.75]\text{ rad}$ in $0.30\text{ rad}$ increments.
  - `wrist_flex = 0.60 rad`, `wrist_roll = 0.0 rad`, and `gripper = 0.20 rad` remain locked in carry configuration.
- **State space $\mathcal{S}$:** 24 grid cells $(r, c)$:
  - Start state $S = (3, 0)$ (`shoulder_pan = -0.75 rad`, low height).
  - Goal state $G = (3, 5)$ (`shoulder_pan = +0.75 rad`, drop-off zone).
  - **Mug Cliff $\mathcal{C}$:** cells $\{(3,1), (3,2), (3,3), (3,4)\}$ occupied by the mug and saucer!
- **Action space $\mathcal{A}$:** 4 discrete waypoint transitions $\{\text{Up (lift)}, \text{Down (lower)}, \text{Left (pan }-0.30\text{)}, \text{Right (pan }+0.30\text{)}\}$ ($m=4$).
- **Rewards & Safety Constraints:**
  - Normal motion step: $r = -1$ (encourages fast cycle time).
  - Entering any Mug Cliff cell $(r,c) \in \mathcal{C}$: $r = -100$ and immediate safety reset to $S=(3,0)$ (simulating an emergency collision stop).
  - Reaching $G=(3,5)$: episode terminates with $r = -1$ (or total return maximized by fewest steps without hitting the mug).
  - Workspace floor constraint enforced: $z_{\text{ee}} \ge 0.015\text{ m}$ and joint angles clamped inside safe SO-101 bounds.

---

### Example 2 — Step-by-Step Numerical Walkthrough

Suppose the SO-101 is at state $s_t = (2, 2)$—directly *above* the mug at `shoulder_pan = -0.15 rad`, mid-low height `(shoulder_lift = 0.25 rad, elbow_flex = 0.45 rad)`—with $\alpha = 0.5$, $\gamma = 0.9$, and fixed $\epsilon = 0.2$. Current Q-values at $s_t = (2,2)$ and next state $s_{t+1} = (2,3)$ are:

- At $s_t = (2,2)$: $Q(s_t, \text{Right}) = -4.0$, all other actions $-6.0$.
- At $s_{t+1} = (2,3)$: $Q(s_{t+1}, \text{Right}) = -3.0$ (greedy best), $Q(s_{t+1}, \text{Up}) = -4.5$, $Q(s_{t+1}, \text{Left}) = -5.5$, and $Q(s_{t+1}, \text{Down}) = -80.0$ (moving down into mug cell $(3,3)$!).

1. **Step execution:** The arm executes $a_t = \text{Right}$ (`shoulder_pan` steps $-0.15 \to +0.15\text{ rad}$), observes $r_t = -1$, and lands in $s_{t+1} = (2,3)$.
2. **Next exploratory sample:** At $s_{t+1}=(2,3)$, the $\epsilon$-greedy policy rolls a random exploratory action with probability $\frac{\epsilon}{m} = \frac{0.2}{4} = 0.05$ and picks $a_{t+1} = \text{Down}$ (dipping toward the mug!).
3. **SARSA (On-Policy) Update:**
   $$\delta_t^{\text{SARSA}} = r_t + \gamma Q(s_{t+1}, \text{Down}) - Q(s_t, \text{Right}) = -1 + 0.9(-80.0) - (-4.0) = -73.0 - (-4.0) = -69.0.$$
   $$Q_{\text{SARSA}}(s_t, \text{Right}) \leftarrow -4.0 + 0.5(-69.0) = -38.5.$$
   *Result:* Because SARSA uses the actually sampled $a_{t+1} = \text{Down}$, cell $(2,2)$'s `Right` action gets heavily penalized! Over episodes, the SO-101 lifts higher (`Up` to row $r=0$ or $r=1$) to steer clear of the mug.
4. **Q-Learning (Off-Policy) Update:**
   Even though $a_{t+1} = \text{Down}$ will be executed next, Q-Learning bootstraps using $\max_{a'} Q(s_{t+1}, a') = Q(s_{t+1}, \text{Right}) = -3.0$:
   $$\delta_t^{Q} = r_t + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, \text{Right}) = -1 + 0.9(-3.0) - (-4.0) = -3.7 + 4.0 = +0.3.$$
   $$Q_{\text{QL}}(s_t, \text{Right}) \leftarrow -4.0 + 0.5(+0.3) = -3.85.$$
   *Result:* Q-Learning *increases* the value of skimming right above the mug because an optimal greedy agent would never dip down—even though the training robot is about to dip into the mug on the very next step!

---

### Example 3 — Runnable Python Implementation (Pure NumPy SO-101 Cliff-Walking)

Save and run this self-contained script to simulate both **SARSA** and **Q-Learning** on the SO-101 Tabletop Mug Cliff environment with exact LeRobot joint coordinate mapping:

```python
import numpy as np

# Exact SO-101 joint pose lookup: (shoulder_pan, shoulder_lift, elbow_flex)
PAN_ANGLES = np.linspace(-0.75, 0.75, 6)          # col 0..5 -> shoulder_pan (rad)
PITCH_POSES = [(-0.35, 0.25), (-0.05, 0.35),
               (0.25, 0.45), (0.55, 0.65)]        # row 0..3 -> (shoulder_lift, elbow_flex)
FIXED_WRIST_ROLL_GRIP = (0.60, 0.00, 0.20)        # wrist_flex, wrist_roll, gripper

ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]      # Up, Down, Left, Right
ACTION_NAMES = ["Up", "Down", "Left", "Right"]

class SO101MugCliffEnv:
    def __init__(self, rows=4, cols=6):
        self.rows, self.cols = rows, cols
        self.start, self.goal = (3, 0), (3, 5)
        self.cliff = {(3, c) for c in range(1, 5)}
        self.state = self.start

    def joint_vector(self, state):
        r, c = state
        s_lift, e_flex = PITCH_POSES[r]
        return np.array([PAN_ANGLES[c], s_lift, e_flex, *FIXED_WRIST_ROLL_GRIP])

    def reset(self):
        self.state = self.start
        return self.state

    def step(self, action_idx):
        dr, dc = ACTIONS[action_idx]
        nr = int(np.clip(self.state[0] + dr, 0, self.rows - 1))
        nc = int(np.clip(self.state[1] + dc, 0, self.cols - 1))
        nxt = (nr, nc)
        if nxt in self.cliff:
            self.state = self.start
            return self.state, -100.0, False, True  # mug collision -> reset
        self.state = nxt
        done = (nxt == self.goal)
        return nxt, -1.0, done, False

def eps_greedy(Q, s, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(Q.shape[2]))
    q_vals = Q[s[0], s[1]]
    best = np.flatnonzero(q_vals == q_vals.max())
    return int(rng.choice(best))

def train_td(algo="sarsa", episodes=600, alpha=0.3, gamma=0.99, eps=0.1, seed=42):
    rng = np.random.default_rng(seed)
    env = SO101MugCliffEnv()
    Q = np.zeros((env.rows, env.cols, len(ACTIONS)))
    returns, mug_hits = [], 0

    for _ in range(episodes):
        s = env.reset()
        a = eps_greedy(Q, s, eps, rng)
        ep_ret, done, steps = 0.0, False, 0
        while not done and steps < 200:
            s_next, r, done, hit = env.step(a)
            mug_hits += int(hit)
            ep_ret += r
            a_next = eps_greedy(Q, s_next, eps, rng)
            if algo == "sarsa":
                target = r if done else r + gamma * Q[s_next[0], s_next[1], a_next]
            else:  # q_learning
                target = r if done else r + gamma * np.max(Q[s_next[0], s_next[1]])
            Q[s[0], s[1], a] += alpha * (target - Q[s[0], s[1], a])
            s, a = s_next, a_next
            steps += 1
        returns.append(ep_ret)
    return Q, np.array(returns), mug_hits, env

def rollout_greedy(Q, env):
    s, path = env.reset(), [env.start]
    for _ in range(30):
        a = int(np.argmax(Q[s[0], s[1]]))
        s, _, done, _ = env.step(a)
        path.append(s)
        if done:
            break
    return path

if __name__ == "__main__":
    Q_sarsa, ret_sarsa, hits_sarsa, env = train_td("sarsa")
    Q_ql, ret_ql, hits_ql, _ = train_td("q_learning")
    print(f"SARSA      | Avg Last-100 Return: {ret_sarsa[-100:].mean():6.2f} | Mug Hits: {hits_sarsa}")
    print(f"Q-Learning | Avg Last-100 Return: {ret_ql[-100:].mean():6.2f} | Mug Hits: {hits_ql}")
    print("SARSA greedy path     :", rollout_greedy(Q_sarsa, env))
    print("Q-Learning greedy path:", rollout_greedy(Q_ql, env))
    print("Start joint pose (rad):", np.round(env.joint_vector((3, 0)), 2))
```

---

### Example 4 — Algorithm Comparison & Real-World LeRobot Bridge

When we compare **SARSA** vs. **Q-Learning** on the SO-101 Mug Cliff task (`eps = 0.1`, 600 episodes):

- **Online Training Safety (SARSA wins):** With fixed `eps = 0.1` over 600 episodes (`seed=42`), SARSA achieves an average last-100 return of `-13.32` with only `33` mug collisions because it raises `shoulder_lift` all the way to row $r=0$ (`shoulder_lift = -0.35 rad`) to fly high over the mug.
- **Greedy Deployment Speed (Q-Learning wins):** During training, Q-Learning suffers `-20.13` average last-100 return and `99` mug hits. Yet once $\epsilon$ is set to $0$ at test time, Q-Learning's greedy policy executes the minimal 7-step trajectory `[(3,0), (2,0), (2,1), (2,2), (2,3), (2,4), (2,5), (3,5)]` skimming one row above the mug (`shoulder_lift = 0.25 rad`), whereas SARSA takes the 11-step high detour.
- **Bridging to LeRobot (`so101_leader` + `gym_hil`):** In real LeRobot workflows, collecting 50–100 human demonstrations via `so101_leader` populates an offline Parquet dataset / replay buffer. Because **Q-Learning is off-policy**, it can bootstrap directly from those human transitions (even though they came from a different policy $\mu_{\text{human}}$), whereas pure on-policy SARSA cannot reuse stale human buffer transitions without importance sampling or fresh rollouts.

---

### Example 5 — Robbins-Monro Step-Size Schedules Under 20 Hz 12V Servo Drift

Suppose the SO-101 arm runs its control loop at $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$ per tick, $6\text{ ticks} = 0.30\text{ s}$ per waypoint step) and repeatedly visits state-action pair $\bigl(s = (2,0),\, a = \text{Right}\bigr)$—stepping `shoulder_pan` from $-0.75\text{ rad}$ to $-0.45\text{ rad}$ at `shoulder_lift = 0.25 rad`, `elbow_flex = 0.45 rad` with `wrist_flex = 0.60 rad`, `wrist_roll = 0.00 rad`, `gripper = 0.20 rad`. Starting from $Q_0(s,a) = -5.0$, thermal warming and cable drag cause the **12V Feetech STS3215** `shoulder_lift` load to drift across four visits $k = 1, 2, 3, 4$, producing observed TD targets:

| Visit $k$ | STS3215 `shoulder_lift` Load (12V) | Step Reward $r_k$ | Observed Target $y_k$ |
| :---: | :---: | :---: | :---: |
| $1$ | $420$ (nominal) | $-1.0$ | $-7.0$ |
| $2$ | $480$ (nominal) | $-1.0$ | $-8.0$ |
| $3$ | $540$ ($> 500$ drag penalty) | $-1.5$ | $-10.0$ |
| $4$ | $560$ ($> 500$ warm bus sag) | $-1.5$ | $-10.0$ |

Let's compare the **Robbins-Monro harmonic schedule** $\alpha_k = \frac{1}{k}$ against a **constant step size** $\alpha = 0.5$:

1. **Harmonic schedule ($\alpha_k = 1/k$, stationary convergence):**
   - $k = 1$ ($\alpha_1 = 1$): $Q_1 = -5.0 + 1\bigl(-7.0 - (-5.0)\bigr) = -7.0$
   - $k = 2$ ($\alpha_2 = \frac{1}{2}$): $Q_2 = -7.0 + 0.5\bigl(-8.0 - (-7.0)\bigr) = -7.5$
   - $k = 3$ ($\alpha_3 = \frac{1}{3}$): $Q_3 = -7.5 + \frac{1}{3}\bigl(-10.0 - (-7.5)\bigr) = -7.5 - \frac{2.5}{3} = -8.333\dots$
   - $k = 4$ ($\alpha_4 = \frac{1}{4}$): $Q_4 = -8.333\dots + 0.25\bigl(-10.0 - (-8.333\dots)\bigr) = -8.75$
   Notice $Q_4 = \frac{-7.0 - 8.0 - 10.0 - 10.0}{4} = -8.75$ is the exact unweighted mean of all four targets!

2. **Constant step size ($\alpha = 0.5$, non-stationary tracking):**
   - $k = 1$: $Q_1 = -5.0 + 0.5(-7.0 + 5.0) = -6.0$
   - $k = 2$: $Q_2 = -6.0 + 0.5(-8.0 + 6.0) = -7.0$
   - $k = 3$: $Q_3 = -7.0 + 0.5(-10.0 + 7.0) = -8.5$
   - $k = 4$: $Q_4 = -8.5 + 0.5(-10.0 + 8.5) = -9.25$
   Checking the exponential recency formula $\mu_4 = (1-\alpha)^4 Q_0 + \sum_{i=1}^4 \alpha(1-\alpha)^{4-i} y_i$:
   $$Q_4 = \frac{1}{16}(-5.0) + \frac{1}{16}(-7.0) + \frac{2}{16}(-8.0) + \frac{4}{16}(-10.0) + \frac{8}{16}(-10.0) = \frac{-148}{16} = -9.25.$$
   *Takeaway:* $\alpha_k = 1/k$ satisfies $\sum \alpha_k = \infty, \sum \alpha_k^2 < \infty$ and locks onto the stationary average ($-8.75$), whereas constant $\alpha = 0.5$ weights the recent hot-servo observations ($-10.0$) more heavily ($-9.25$) at the cost of persistent oscillation.

---

### Example 6 — Numerical Verification of $\epsilon$-Greedy Improvement & Maximization Bias

Consider state $s = (2, 1)$ (`shoulder_pan = -0.45 rad`, `shoulder_lift = 0.25 rad`, `elbow_flex = 0.45 rad`) under $20\text{ Hz}$ waypoint control with $m = 4$ actions and $\epsilon = 0.2$ (so greedy probability is $1 - \epsilon + \frac{\epsilon}{m} = 0.85$ and each non-greedy action has probability $\frac{\epsilon}{m} = 0.05$).

1. **Exact Check of the $\epsilon$-Greedy Policy Improvement Theorem:**
   Suppose the true action-values under the current policy $\pi$ (which currently treats `Up` as its greedy action) are:
   $$Q^\pi(s, \text{Up}) = -8.0, \quad Q^\pi(s, \text{Down}) = -100.0 \text{ (mug hit)}, \quad Q^\pi(s, \text{Left}) = -10.0, \quad Q^\pi(s, \text{Right}) = -6.0.$$
   - Current state value under $\pi$:
     $$V^\pi(s) = 0.85(-8.0) + 0.05(-100.0) + 0.05(-10.0) + 0.05(-6.0) = -6.8 - 5.0 - 0.5 - 0.3 = -12.6.$$
   - The improved $\epsilon$-greedy policy $\pi'$ shifts the $0.85$ mass to $\arg\max_a Q^\pi(s,a) = \text{Right}$:
     $$Q^\pi(s, \pi'(s)) = 0.05(-8.0) + 0.05(-100.0) + 0.05(-10.0) + 0.85(-6.0) = -0.4 - 5.0 - 0.5 - 5.1 = -11.0.$$
   - Exact improvement margin:
     $$Q^\pi(s, \pi'(s)) - V^\pi(s) = -11.0 - (-12.6) = +1.6 = (1 - \epsilon)\bigl(Q^\pi(s, \text{Right}) - Q^\pi(s, \text{Up})\bigr) > 0.$$

2. **Maximization Bias Under Noisy 12V STS3215 Observations:**
   Suppose at a safe state $s' = (1, 5)$ (`shoulder_pan = +0.75 rad`, `shoulder_lift = -0.05 rad`), two actions (`Down` toward goal and `Left`) both have true optimal value $Q^*(s', a_1) = Q^*(s', a_2) = -5.0$, while sensor/load noise perturbs each estimated $Q(s', a_i)$ independently by $\pm 1.0$ with equal probability $\frac{1}{2}$ (zero-mean noise).
   - The four equally likely estimate pairs $\bigl(Q(s', a_1),\, Q(s', a_2)\bigr)$ are $(-6,-6)$, $(-6,-4)$, $(-4,-6)$, and $(-4,-4)$, whose maxima are $-6, -4, -4, -4$.
   - Thus Q-Learning's expected bootstrap target uses:
     $$\mathbb{E}\!\left[\max_{a'} Q(s', a')\right] = \frac{-6 + (-4) + (-4) + (-4)}{4} = -4.5 > -5.0 = \max_{a'} \mathbb{E}[Q(s', a')],$$
     introducing a $+0.5$ upward **maximization bias** that vanishes only as variance shrinks under Robbins-Monro schedules or Double Q-Learning.

---

### Example 7 — Runnable PyTorch Implementation (SARSA vs. Q-Learning & Robbins-Monro Study on SO-101)

This self-contained **PyTorch** script models all six SO-101 joints (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`) in radians, simulates $20\text{ Hz}$ waypoint timing (`0.30 s` per 6-tick transition) and 12V Feetech STS3215 servo loads, and compares fixed-step **SARSA**, fixed-step **Q-Learning**, and **GLIE + Robbins-Monro Q-Learning** ($\epsilon_k = \max(0.01, k^{-0.7})$, $\alpha_t(s,a) = N(s,a)^{-0.7}$):

```python
import torch

JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

# 20 Hz control loop: 6 control ticks (0.30 s) per waypoint step
CONTROL_HZ = 20.0
TICKS_PER_STEP = 6
DT_WAYPOINT = TICKS_PER_STEP / CONTROL_HZ  # 0.30 s

PAN_ANGLES = torch.linspace(-0.75, 0.75, 6)  # rad
PITCH_POSES = torch.tensor(
    [[-0.35, 0.25], [-0.05, 0.35], [0.25, 0.45], [0.55, 0.65]],
    dtype=torch.float32,
)
FIXED_WRIST_ROLL_GRIP = torch.tensor([0.60, 0.00, 0.20], dtype=torch.float32)

# Build (4, 6, 6) tensor of exact 6-DoF SO-101 joint coordinates (rad)
JOINT_TABLE = torch.zeros((4, 6, 6), dtype=torch.float32)
for r in range(4):
    for c in range(6):
        JOINT_TABLE[r, c, 0] = PAN_ANGLES[c]
        JOINT_TABLE[r, c, 1:3] = PITCH_POSES[r]
        JOINT_TABLE[r, c, 3:6] = FIXED_WRIST_ROLL_GRIP

ACTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # Up, Down, Left, Right


class TorchSO101MugCliff:
    def __init__(self):
        self.rows, self.cols = 4, 6
        self.start, self.goal = (3, 0), (3, 5)
        self.cliff = {(3, c) for c in range(1, 5)}
        self.state = self.start

    def sts3215_load(self, state, hit=False):
        """Approximate 12V Feetech STS3215 shoulder_lift load (0..1000 scale)."""
        if hit:
            return 920.0  # impact torque spike (> 800 soft-stop threshold)
        q_lift = float(JOINT_TABLE[state[0], state[1], 1])
        return round(260.0 + 180.0 * abs(torch.sin(torch.tensor(q_lift)).item()), 1)

    def reset(self):
        self.state = self.start
        return self.state

    def step(self, action_idx):
        dr, dc = ACTIONS[action_idx]
        nr = max(0, min(self.rows - 1, self.state[0] + dr))
        nc = max(0, min(self.cols - 1, self.state[1] + dc))
        nxt = (nr, nc)
        if nxt in self.cliff:
            self.state = self.start
            return self.state, -100.0, False, True, self.sts3215_load(nxt, hit=True)
        self.state = nxt
        done = (nxt == self.goal)
        return nxt, -1.0, done, False, self.sts3215_load(nxt, hit=False)


def select_eps_greedy(Q, state, eps, gen):
    if torch.rand(1, generator=gen).item() < eps:
        return int(torch.randint(0, Q.shape[2], (1,), generator=gen).item())
    q_s = Q[state[0], state[1]]
    best = torch.nonzero(q_s == q_s.max(), as_tuple=False).squeeze(1)
    idx = int(torch.randint(0, best.numel(), (1,), generator=gen).item())
    return int(best[idx].item())


def run_torch_experiment(mode="sarsa", episodes=600, gamma=0.99, seed=42):
    gen = torch.Generator().manual_seed(seed)
    env = TorchSO101MugCliff()
    Q = torch.zeros((env.rows, env.cols, len(ACTIONS)), dtype=torch.float32)
    N = torch.zeros_like(Q)
    returns = torch.zeros(episodes, dtype=torch.float32)
    mug_hits = 0

    for ep in range(episodes):
        eps = max(0.01, (ep + 1) ** -0.7) if mode == "q_glie_rm" else 0.10
        s = env.reset()
        a = select_eps_greedy(Q, s, eps, gen)
        ep_ret, done, steps = 0.0, False, 0

        while not done and steps < 200:
            s_next, r, done, hit, _ = env.step(a)
            mug_hits += int(hit)
            ep_ret += r
            N[s[0], s[1], a] += 1.0
            alpha = (N[s[0], s[1], a].item() ** -0.7) if mode == "q_glie_rm" else 0.30

            a_next = select_eps_greedy(Q, s_next, eps, gen)
            if mode == "sarsa":
                target = r if done else r + gamma * Q[s_next[0], s_next[1], a_next].item()
            else:
                target = r if done else r + gamma * Q[s_next[0], s_next[1]].max().item()

            Q[s[0], s[1], a] += alpha * (target - Q[s[0], s[1], a].item())
            s, a = s_next, a_next
            steps += 1
        returns[ep] = ep_ret
    return Q, returns, mug_hits, env


def greedy_trajectory(Q, env):
    s = env.reset()
    path, loads = [s], [env.sts3215_load(s)]
    for _ in range(30):
        a = int(torch.argmax(Q[s[0], s[1]]).item())
        s, _, done, _, load = env.step(a)
        path.append(s)
        loads.append(load)
        if done:
            break
    return path, loads


if __name__ == "__main__":
    for mode, label in [
        ("sarsa", "SARSA (fixed eps=0.10, alpha=0.30)"),
        ("q_fixed", "Q-Learning (fixed eps=0.10, alpha=0.30)"),
        ("q_glie_rm", "Q-Learning (GLIE + Robbins-Monro)"),
    ]:
        Q, rets, hits, env = run_torch_experiment(mode=mode)
        path, loads = greedy_trajectory(Q, env)
        cycle_s = (len(path) - 1) * DT_WAYPOINT
        print(
            f"{label:38s} | Last-100 Ret: {rets[-100:].mean().item():6.2f} "
            f"| Hits: {hits:3d} | Greedy Steps: {len(path)-1:2d} ({cycle_s:.2f}s @ 20Hz) "
            f"| Peak Safe Load: {max(loads):.1f}"
        )
    print("\nOptimal GLIE+RM Q-Learning Joint Waypoints:", JOINT_NAMES)
    Q_rm, _, _, env = run_torch_experiment("q_glie_rm")
    path_rm, _ = greedy_trajectory(Q_rm, env)
    for step_idx, (r, c) in enumerate(path_rm):
        q_vec = [round(float(x), 2) for x in JOINT_TABLE[r, c]]
        print(f"  t={step_idx * DT_WAYPOINT:4.2f}s cell=({r},{c}) -> {dict(zip(JOINT_NAMES, q_vec))}")
```

Running this script produces:
```text
SARSA (fixed eps=0.10, alpha=0.30)     | Last-100 Ret: -15.13 | Hits:  38 | Greedy Steps:  9 (2.70s @ 20Hz) | Peak Safe Load: 354.1
Q-Learning (fixed eps=0.10, alpha=0.30) | Last-100 Ret: -16.01 | Hits:  79 | Greedy Steps:  7 (2.10s @ 20Hz) | Peak Safe Load: 354.1
Q-Learning (GLIE + Robbins-Monro)      | Last-100 Ret: -11.14 | Hits:  55 | Greedy Steps:  7 (2.10s @ 20Hz) | Peak Safe Load: 354.1
```
With GLIE exploration decay and Robbins-Monro step sizes ($\sum \alpha_t = \infty$, $\sum \alpha_t^2 < \infty$), Q-Learning beats both fixed-$\epsilon$ baselines in late training return (`-11.14`) while still converging to the fastest `2.10 s` (`7`-step) collision-free joint trajectory.

---

## 4. SO-101 Hardware Safety & Practical Tips

1. **Tame $\epsilon$-greedy servo chatter:** Sampling random discrete actions every step at $20\text{–}30\text{ Hz}$ causes rapid direction reversals across `shoulder_pan` and `shoulder_lift`, spiking current draw and heating Feetech STS3215 gearboxes above $60^\circ\text{C}$. Apply **temporally correlated exploration** (hold random actions for $3\text{–}5$ ticks) or small action clamps $|\Delta q_i| \le 0.05\text{ rad}$.
2. **Never rely solely on a negative reward for physical collisions:** A reward of $-100$ teaches a Q-table over hundreds of episodes, *not* on episode 1. Always enforce hard software workspace bounds ($z_{\text{ee}} \ge 0.015\text{ m}$, mug keep-out bounding box) and monitor servo load ($\tau_{\text{load}} < 800$) to trigger an immediate soft-stop before plastic links or glassware break.
3. **Prefer GLIE decay + conservative initialization:** Initializing $Q(s,a) = 0$ when all step rewards are negative creates *optimistic exploration* (useful in simulation, dangerous near fragile objects on a real bench). For real hardware, pre-shape $Q_0$ from `gym_hil` simulation or `so101_leader` demos and decay $\epsilon$ smoothly.

---

## 5. Hands-On Exercises

1. **MC vs. TD Variance & Bias on SO-101:**
   Suppose an SO-101 grasping episode takes $T = 80$ steps at $20\text{ Hz}$ with noisy gripper slip probabilities. Why does tabular MC exhibit much higher update variance than TD(0), and what happens to TD(0) bias as training progresses?
   <details><summary>Solution</summary>
   MC's target $G_t = \sum_{h=0}^{T-t-1} \gamma^h r_{t+h}$ accumulates randomness across up to 80 exploratory actions and stochastic contact transitions, yielding high variance. TD(0)'s target $r_t + \gamma Q(s_{t+1}, a')$ depends on only one transition and one next action (low variance), though it is biased initially whenever $Q \neq Q^\pi$. As $Q \to Q^\pi$ under proper step sizes, that bootstrap bias vanishes.
   </details>

2. **Hand-Compute One SARSA vs. Q-Learning Update:**
   With $\alpha = 0.25$ and $\gamma = 0.9$, the arm is in $s_t$, takes $a_t$, receives $r_t = -2$, and enters $s_{t+1}$ where $Q(s_{t+1}, \cdot) = [-5, -1, -20]$. The $\epsilon$-greedy policy selects $a_{t+1} = 2$ (value $-20$). If $Q(s_t, a_t) = -4$, compute the updated $Q(s_t, a_t)$ under SARSA and Q-Learning.
   <details><summary>Solution</summary>
   - **SARSA:** $\delta = -2 + 0.9(-20) - (-4) = -20 + 4 = -16$, so $Q(s_t, a_t) \leftarrow -4 + 0.25(-16) = -8.0$.
   - **Q-Learning:** $\max_{a'} Q(s_{t+1}, a') = -1$, so $\delta = -2 + 0.9(-1) - (-4) = -2.9 + 4 = +1.1$, giving $Q(s_t, a_t) \leftarrow -4 + 0.25(1.1) = -3.725$.
   </details>

3. **Robbins-Monro Schedule Verification:**
   Does $\alpha_t = \frac{1}{t^{0.6}}$ ($t \ge 1$) satisfy the Robbins-Monro conditions for tabular Q-Learning convergence? What about constant $\alpha_t = 0.05$?
   <details><summary>Solution</summary>
   - For $\alpha_t = t^{-0.6}$: $\sum_{t=1}^\infty t^{-0.6} = \infty$ (diverges, $p \le 1$) and $\sum_{t=1}^\infty t^{-1.2} < \infty$ (converges, $2p = 1.2 > 1$). Yes, it satisfies both Robbins-Monro conditions.
   - For constant $\alpha_t = 0.05$: $\sum \alpha_t^2 = \sum 0.0025 = \infty$, violating the second condition; Q-values will oscillate around $Q^*$ rather than converging with probability 1 (useful for non-stationary hardware drift, not exact convergence).
   </details>

4. **Experiment in `SO101MugCliffEnv`:**
   Modify Example 3 to decay $\epsilon_k = \max(0.01, 1 / (1 + 0.02 k))$ (GLIE-style decay). Observe what happens to Q-Learning's last-100 episode training return and mug collision count compared to fixed $\epsilon = 0.1$.
   <details><summary>Solution</summary>
   As $\epsilon_k$ decays toward $0.01$, Q-Learning stops falling into the mug during later episodes; its last-100 return rises sharply toward $-7.0$ (the optimal cliff-edge path length) and total mug hits drop dramatically while still retaining the faster edge path.
   </details>

---

## 6. Key Takeaways

- **Model-free control** drops knowledge of $P$ and $R$, learning $Q(s,a)$ directly via sampled roll-outs and incremental updates $Q \leftarrow Q + \alpha(y - Q)$.
- **Monte-Carlo** uses unbiased full returns $G_t$ (high variance, requires episode termination), whereas **TD(0)** bootstraps using $r_t + \gamma Q(s_{t+1}, a')$ (low variance, online, initially biased).
- **$\epsilon$-Greedy + GLIE** guarantees infinite coverage while converging to deterministic greedy optimality.
- **SARSA (on-policy)** evaluates the actual exploratory policy $\pi$ and avoids cliff hazards; **Q-Learning (off-policy)** evaluates $\max_{a'} Q(s_{t+1}, a')$ and learns the optimal greedy path while enabling offline/demo replay.
- Under **GLIE / infinite exploration** and **Robbins-Monro** step sizes ($\sum \alpha_t = \infty$, $\sum \alpha_t^2 < \infty$), tabular SARSA and Q-Learning both converge to $Q^*$.

---

[← Previous: Module 07](07-approximate-policy-iteration.md) · [Course Home](../index.md) · [Next: Module 09 →](09-n-step-bootstrapping.md)
