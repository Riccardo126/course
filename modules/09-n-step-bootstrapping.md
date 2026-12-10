[Course Home](../index.md) · [SO-101 Guide](../so101-guide.md) · [← Previous: Module 08](08-q-learning-sarsa.md) · [Next: Module 10 →](10-linear-vfa.md)

# Module 09: n-Step Bootstrapping & Eligibility Traces

> **Source Lecture:** `L09_n_step_bootstrapping.pdf` · **Signature SO-101 Task:** Fast multi-step credit assignment across an SO-101 reach-grasp-lift-place sequence

> **Interactive Lab:** [Launch Notebook (09_n_step_bootstrapping.ipynb)](../notebooks/09_n_step_bootstrapping.ipynb ':ignore')

## Learning Objectives

By the end of this module, you will be able to:

1. Explain the **bias-variance spectrum** between 1-step Temporal Difference (`TD(0)`) and Monte Carlo (`MC`) methods, and relate RL bootstrapping to **statistical bootstrapping**.
2. Formulate **$n$-step returns** $G_t^{(n)}$ for state-value prediction ($n$-step TD) and action-value control ($n$-step SARSA).
3. Derive **$\lambda$-returns** $G_t^\lambda$, explain the offline limitation of **Forward-View $\text{TD}(\lambda)$**, and implement **Backward-View $\text{TD}(\lambda)$** and **$\text{SARSA}(\lambda)$** online via **eligibility traces**.
4. State and verify the **Forward–Backward View Equivalence** theorem and interpret the special cases $\lambda = 0$ and $\lambda = 1$.
5. Unify **going deep** (sampling) and **going wide** (expectation) through **$n$-step Expected SARSA**, **Tree Backup**, and the **$Q(\sigma)$** algorithm.

---

## 1. Why This Matters on the Hugging Face SO-101 Arm

Consider teaching the **Hugging Face SO-101** (`so101_follower`) a full **reach–grasp–lift–place** task at $20\text{ Hz}$ (`fps: 20` in LeRobot):

1. Sweep `shoulder_pan` and pitch `shoulder_lift`, `elbow_flex`, and `wrist_flex` to position the jaws above a block while `wrist_roll` aligns the gripper.
2. Close the `gripper` servo (Motor ID 6) securely around the object.
3. Raise `shoulder_lift` and swing `shoulder_pan` toward a target bin while avoiding tabletop collisions.
4. Open `gripper` to release the block—only then receiving the $+10.0$ task-completion reward.

In **1-step `TD(0)` or `SARSA(0)`** (Module 08), when the final `gripper` release earns $+10.0$, only the *very last* state-action pair gets updated during that episode. Propagating credit back across a 40-step trajectory requires roughly 40 separate episodes—far too slow when physical **Feetech STS3215** servos warm up under repeated cycles. Conversely, **Monte Carlo** waits until episode termination and averages noisy returns over dozens of exploratory joint deltas, leading to high variance.

**$n$-Step Bootstrapping** and **Eligibility Traces** bridge these extremes. They propagate sparse placement rewards backward across `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, and `gripper` in a *single* episode—powering fast credit assignment in tabular prototyping, `gym_hil` simulations, and $n$-step replay targets in **HIL-SERL**.

---

## 2. Core Theory & Mathematics

### 2.1 A Statistical Note on Bootstrapping & The Bias-Variance Spectrum

In statistics, **bootstrapping** infers properties of a full population from smaller random samples drawn **with replacement**—every item remains in the samplable pool. In Reinforcement Learning, bootstrapping plays an analogous role: we infer $V(s)$ or $Q(s, a)$ across the entire state-action space from a small set of sampled transitions while keeping all states and actions in the samplable pool, substituting our current value estimate in place of the remaining true return.

This creates a fundamental **depth spectrum** between two extremes:

- **1-step TD (`TD(0)`):** Bootstraps immediately after one step ($R_{t+1} + \gamma V(S_{t+1})$). Low variance (depends on a single transition), updates online at every timestep (generating far more training updates per episode than MC), and works in continuing tasks—but is **biased** by initial estimates, sensitive to initialization, moves slowly when rewards are delayed, and is **not always guaranteed to converge under function approximation**.
- **Monte Carlo (`MC`):** Uses the full empirical return $G_t = \sum_{k=0}^{T-t-1} \gamma^k R_{t+k+1}$ with zero bootstrapping. **Unbiased**, relatively insensitive to initial values, and enjoys strong convergence guarantees even with function approximation (updated at termination or in batch/online regressions)—yet requires episode termination (or an infinite-horizon truncation trick) and suffers **high variance** because $G_t$ accumulates randomness from many future actions, transitions, and rewards.

Crossing **bootstrapping** (depth) with **expectation vs. sampling** (width; David Silver, Lectures 4–5) gives the classical 2D RL algorithm map:

| Method Family | Bootstraps? | Samples Transitions / Actions? | Key Trade-off |
| :--- | :---: | :---: | :--- |
| **Monte Carlo (`MC`)** | No | Yes (full trajectories) | Unbiased, high variance, strictly episodic |
| **Temporal Difference (`TD(0)`, `SARSA`, `Q-Learning`)** | Yes ($1$-step) | Yes ($1$-step transition) | Low variance, biased, online & continuing |
| **Dynamic Programming (`DP`)** | Yes ($1$-step) | No (full expectation over $P$ & $\pi$) | Exact Bellman backup, requires dynamics model $P$ |

In control (`L09`, Recap), $\epsilon$-greedy exploration satisfies the **Policy Improvement Theorem** ($V^{\pi'} \ge V^\pi$), and **GLIE** (Greedy in the Limit with Infinite Exploration, e.g., $\epsilon_k = 1/k \to 0$ as $k \to \infty$) ensures every state-action pair is visited infinitely often so MC converges to $Q^*$, while TD splits into **on-policy `SARSA`** (bootstrapping from the executed policy $\pi$) and **off-policy `Q-learning`** (bootstrapping greedily over $Q$).

### 2.2 $n$-Step Returns ($G_t^{(n)}$), $n$-Step TD, and $n$-Step SARSA

Instead of committing to $1$ step or waiting until termination $T$, **$n$-step TD** accumulates $n$ actual rewards and then bootstraps from the estimated value at step $t + n$:

$$G_t^{(n)} = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \dots + \gamma^{n-1} R_{t+n} + \gamma^n V(S_{t+n})$$

If the episode terminates at step $T \le t + n$, there are no states beyond $T$, so the truncated return equals the full Monte Carlo return $G_t^{(n)} = G_t$. Because $G_t^{(n)}$ depends on rewards up to $R_{t+n}$, **an $n$-step update is delayed by $n$ steps**: at timestep $t \ge n - 1$, we update the lagged state $S_\tau$ at $\tau = t - n + 1$, and at episode termination $T$ we flush the remaining $\min(n, T)$ pending updates ($\tau = \max(0, T-n), \dots, T-1$) using their truncated returns:

$$V(S_\tau) \leftarrow V(S_\tau) + \alpha \left[ G_\tau^{(n)} - V(S_\tau) \right]$$

For function approximation, $y_\tau = G_\tau^{(n)}$ serves directly as the supervised $\ell_2$-regression target for $V_\theta(S_\tau)$ or $Q_\theta(S_\tau, A_\tau)$.

For control without a dynamics model, **$n$-step SARSA** replaces $V$ with $Q$ along the realized on-policy trajectory $(S_t, A_t, R_{t+1}, \dots, S_{t+n}, A_{t+n})$:

$$G_t^{(n)} = R_{t+1} + \gamma R_{t+2} + \dots + \gamma^{n-1} R_{t+n} + \gamma^n Q(S_{t+n}, A_{t+n}) \quad (t + n < T)$$

$$Q(S_\tau, A_\tau) \leftarrow Q(S_\tau, A_\tau) + \alpha \left[ G_\tau^{(n)} - Q(S_\tau, A_\tau) \right]$$

> **Error Reduction Property of $n$-Step Returns (Sutton & Barto, 2018, Ch. 7):** For any value estimate $V$ and policy $\pi$, the worst-case expected error of the $n$-step return shrinks geometrically with $n$:
> $$\max_{s \in \mathcal{S}} \left| \mathbb{E}_\pi\!\left[ G_t^{(n)} \mid S_t = s \right] - V^\pi(s) \right| \le \gamma^n \max_{s \in \mathcal{S}} \left| V(s) - V^\pi(s) \right|$$

Because $\gamma^n < \gamma$ for $n > 1$, larger $n$ strictly reduces worst-case bootstrapping bias, while variance grows with the number of sampled steps—explaining why extreme horizons ($n=1$ or $n \to \infty$) often perform worse than intermediate values such as $n \in \{4, 8, 16\}$.

### 2.3 Averaging $n$-Step Returns & $\lambda$-Returns ($G_t^\lambda$)

Why commit to a single horizon $n$? We can average multiple $n$-step returns—for example $\frac{1}{2} G_t^{(2)} + \frac{1}{2} G_t^{(4)}$—to blend short-horizon stability with long-horizon credit propagation. **$\lambda$-returns** generalize this idea by combining *all* $n$-step returns simultaneously using a geometric decay parameter $\lambda \in [0, 1]$:

$$G_t^\lambda = (1 - \lambda) \sum_{n=1}^{\infty} \lambda^{n-1} G_t^{(n)}$$

Because $\sum_{n=1}^{\infty} (1-\lambda)\lambda^{n-1} = \frac{1-\lambda}{1-\lambda} = 1$, this is a valid convex combination. In an episodic task terminating at step $T$, every $n$-step return for $n \ge T - t$ equals the full return $G_t$, allowing us to split the sum cleanly:

$$G_t^\lambda = (1 - \lambda) \sum_{n=1}^{T-t-1} \lambda^{n-1} G_t^{(n)} + \lambda^{T-t-1} G_t$$

At the boundary $\lambda = 0$ (with $0^0 \equiv 1$), all weight rests on $n = 1$, giving $G_t^0 = G_t^{(1)}$; at $\lambda = 1$, all intermediate weights vanish and $G_t^1 = G_t$ recovers Monte Carlo. As with $n$-step returns, $y_t = G_t^\lambda$ can be used either in tabular moving-average updates or as the target in $\ell_2$-regression function approximation.

### 2.4 Forward-View $\text{TD}(\lambda)$ vs. Backward-View $\text{TD}(\lambda)$

Using $G_t^\lambda$ directly defines **Forward-View $\text{TD}(\lambda)$**:

$$V(S_t) \leftarrow V(S_t) + \alpha \left[ G_t^\lambda - V(S_t) \right]$$

However, Forward-View $\text{TD}(\lambda)$ shares Monte Carlo's core limitation: because $G_t^\lambda$ depends on every future reward up to $T$, it is **strictly offline**—we must wait until the SO-101 finishes its episode before computing a single update.

**Backward-View $\text{TD}(\lambda)$** achieves the same goal *online at every timestep* by flipping perspective: instead of looking forward from $S_t$ to future rewards, we maintain a memory vector—an **eligibility trace** $e_t(s)$—that records which past states deserve credit for the **current** TD error $\delta_t$.

```mermaid
flowchart LR
    FWD["Forward View: G_t^lambda looks ahead to R_{t+1}...R_T (Offline)"] -->|"Equivalent Offline Sum"| BWD["Backward View: e_t(s) decays past visits (Online)"]
    BWD -->|"Combines"| REC["Recency: recent states get more credit"]
    BWD -->|"Combines"| FREQ["Frequency: repeated states accumulate credit"]
```

Eligibility traces unify two classic **credit assignment heuristics**:

- **Frequency:** States visited repeatedly during an episode accumulate higher credit.
- **Recency:** States visited just before a reward event receive higher credit than distant states.

Initializing $e_0(s) = 0$ for all $s \in \mathcal{S}$, the (accumulating) eligibility trace updates at every step $t$:

$$e_t(s) = \gamma \lambda e_{t-1}(s) + \mathbb{I}(S_t = s)$$

where $\mathbb{I}(S_t = s)$ equals $1$ if $S_t = s$ and $0$ otherwise. Using the standard 1-step TD error $\delta_t = R_{t+1} + \gamma V(S_{t+1}) - V(S_t)$, Backward-View $\text{TD}(\lambda)$ updates **all states simultaneously** at every step:

$$V(s) \leftarrow V(s) + \alpha \, \delta_t \, e_t(s) \qquad \forall s \in \mathcal{S}$$

States not visited recently have $e_t(s) \approx 0$ and barely change, whereas recently visited states absorb immediate feedback from $\delta_t$. Notice the sharp contrast with `TD(0)`: `TD(0)` updates *only* the current transition state $S_t$, whereas Backward-View $\text{TD}(\lambda)$ propagates $\delta_t$ simultaneously across every state with $e_t(s) > 0$.

- **Accumulating vs. Replacing Traces:** The standard update $e_t(s) = \gamma\lambda e_{t-1}(s) + \mathbb{I}(S_t = s)$ is an **accumulating trace** (allowing $e_t(s) > 1$ on revisits, which preserves exact equivalence with every-visit $\lambda$-returns). A common alternative when states repeat rapidly is the **replacing trace** $e_t(s) = 1$ if $S_t = s$ else $\gamma\lambda e_{t-1}(s)$, capping credit at $1$ (see Example 6).
- **Bias & Variance Caveat:** Backward-View $\text{TD}(\lambda)$ remains a **biased** TD method whenever $\lambda < 1$ because it bootstraps. Intuitively it achieves lower variance than Monte Carlo by averaging low-variance 1-step predictions, though a strict universal variance reduction over MC is not formally proved.

### 2.5 Special Cases ($\lambda = 0$, $\lambda = 1$) & Forward–Backward Equivalence

Inspecting the endpoints of $\lambda \in [0, 1]$ reveals exact connections to Module 08:

1. **$\lambda = 0$ ($\text{TD}(0)$):** $e_t(s) = \mathbb{I}(S_t = s)$, so only the current state $S_t$ has a non-zero trace ($e_t(S_t)=1$). Backward-View $\text{TD}(0)$ reduces identically to standard 1-step `TD(0)`.
2. **$\lambda = 1$ (Monte Carlo Equivalence):** Credit decays solely by $\gamma$ ($e_t(s) = \gamma e_{t-1}(s) + \mathbb{I}(S_t = s)$). Suppose a state $s$ is visited once at time $k$. Under offline updates (holding $V$ fixed across the episode), the total accumulated update to $V(s)$ telescopes cleanly:
   $$\sum_{t=k}^{T-1} \gamma^{t-k} \delta_t = \sum_{t=k}^{T-1} \gamma^{t-k} \big(R_{t+1} + \gamma V(S_{t+1}) - V(S_t)\big) = G_k - V(S_k)$$
   with $V(S_T) \equiv 0$. Thus, offline $\text{TD}(1)$ produces the **exact same update** as Monte Carlo!

> **Theorem (Forward–Backward View Equivalence):** Over a complete episode, the sum of **offline** updates (accumulated with $V$ held fixed during the episode and applied at termination $T$) is identical for Forward-View $\text{TD}(\lambda)$ and Backward-View $\text{TD}(\lambda)$:
> $$\sum_{t=0}^{T-1} \Delta V_t^{\text{FWD}}(s) = \sum_{t=0}^{T-1} \Delta V_t^{\text{BWD}}(s) \qquad \forall s \in \mathcal{S}$$

**Proof Sketch (General $\lambda \in [0, 1]$):** Hold $V$ fixed during an episode of length $T$ (with $V(S_T) \equiv 0$). By linearity of accumulating traces $e_t(s) = \sum_{k \le t : S_k = s} (\gamma\lambda)^{t-k}$, it suffices to prove equivalence for a single visit to $s$ at time $k$ (multiple visits simply sum identically on both sides). On the backward side, the visit at $k$ contributes total offline update $\alpha \sum_{t=k}^{T-1} (\gamma\lambda)^{t-k}\delta_t$. On the forward side, every $n$-step return telescopes in terms of 1-step TD errors $\delta_t = R_{t+1} + \gamma V(S_{t+1}) - V(S_t)$:

$$G_k^{(n)} - V(S_k) = \sum_{t=k}^{k+n-1} \gamma^{t-k}\delta_t \quad (1 \le n \le T - k - 1), \qquad G_k - V(S_k) = \sum_{t=k}^{T-1} \gamma^{t-k}\delta_t$$

Substituting these into $G_k^\lambda - V(S_k) = (1-\lambda)\sum_{n=1}^{T-k-1}\lambda^{n-1}(G_k^{(n)} - V(S_k)) + \lambda^{T-k-1}(G_k - V(S_k))$ and exchanging the order of summation, each $\gamma^{t-k}\delta_t$ ($k \le t \le T-1$) receives total weight:

$$(1 - \lambda)\sum_{n = t - k + 1}^{T - k - 1} \lambda^{n-1} + \lambda^{T - k - 1} = \left(\lambda^{t - k} - \lambda^{T - k - 1}\right) + \lambda^{T - k - 1} = \lambda^{t - k}$$

Hence $G_k^\lambda - V(S_k) = \sum_{t=k}^{T-1} (\gamma\lambda)^{t-k}\delta_t$, proving $\sum_{t=0}^{T-1} \Delta V_t^{\text{FWD}}(s) = \sum_{t=0}^{T-1} \Delta V_t^{\text{BWD}}(s)$ for all $\lambda \in [0, 1]$.

**Intuition & Online Caveat:** Forward view sits at $S_k$ and mixes longer $n$-step returns looking ahead; backward view walks forward through time and sends each future $\delta_t$ backward with the exact same $(\gamma\lambda)^{t-k}$ geometric kernel. Under **online** updates ($V$ modified at every step), standard accumulating traces agree with forward-view only approximately for small $\alpha$; **True Online $\text{TD}(\lambda)$** (van Seijen & Sutton, 2014) replaces accumulating traces with Dutch traces to achieve exact step-by-step equivalence with the online truncated $\lambda$-return.

### 2.6 $\text{SARSA}(\lambda)$: Forward View and Backward View

To extend $\text{TD}(\lambda)$ to action-value control on the SO-101, we replace $V(s)$ with $Q(s, a)$:

- **Forward-View $\text{SARSA}(\lambda)$** forms the action-value $\lambda$-return $q_t^\lambda = (1 - \lambda)\sum_{n=1}^{\infty} \lambda^{n-1} q_t^{(n)}$, where $q_t^{(n)} = R_{t+1} + \dots + \gamma^{n-1} R_{t+n} + \gamma^n Q(S_{t+n}, A_{t+n})$, and updates $Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha [q_t^\lambda - Q(S_t, A_t)]$.
- **Backward-View $\text{SARSA}(\lambda)$** resets $e_{-1}(s, a) = 0$ at the start of every episode and updates traces over state-action pairs $(s, a)$ at every step $t$:
  $$\delta_t = R_{t+1} + \gamma Q(S_{t+1}, A_{t+1}) - Q(S_t, A_t)$$
  $$e_t(s, a) = \gamma \lambda e_{t-1}(s, a) + \mathbb{I}(S_t = s, A_t = a)$$
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \, \delta_t \, e_t(s, a) \qquad \forall (s, a) \in \mathcal{S} \times \mathcal{A}$$
- **Off-Policy Edge Case (Watkins's $Q(\lambda)$):** Because $\text{SARSA}(\lambda)$ is on-policy, traces decay smoothly through $\epsilon$-greedy exploratory actions. If instead we bootstrap off-policy with $\delta_t = R_{t+1} + \gamma \max_{a'} Q(S_{t+1}, a') - Q(S_t, A_t)$ (**Watkins's $Q(\lambda)$**), we must **cut all traces to zero** ($e_t \leftarrow 0$) whenever $A_{t+1}$ is non-greedy so suboptimal exploration is not credited backward to earlier greedy decisions.

### 2.7 Going Wide vs. Going Deep: Expected SARSA, Tree Backup, and $Q(\sigma)$

Up to this point, we have varied the **depth** ($n$ or $\lambda$) of sampled rollouts. Sampled updates are computationally cheap and model-free, yet suffer from action-selection **sampling error**. Alternatively, we can **go wide** by computing **expectations**: expected updates eliminate sampling variance at higher per-step computation. Crucially, taking expectations over *environment transitions* $P(s' \mid s, a)$ requires a dynamics model (Dynamic Programming), whereas taking expectations purely over the *policy* $\pi(a \mid s)$ remains **100% model-free** because $\pi$ is known to the agent.

```mermaid
flowchart TD
    Q["Q(sigma) Unification: sigma_t in [0, 1]"] -->|"sigma_t = 1 (Full Sampling / Deep)"| S["n-Step SARSA"]
    Q -->|"sigma_t = 0 on last step only"| ES["n-Step Expected SARSA"]
    Q -->|"sigma_t = 0 at all steps (Full Expectation / Wide)"| TB["n-Step Tree Backup"]
```

Let $\bar{V}_\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s) Q(s, a)$ denote the expected action value under $\pi$. Three model-free algorithms span the **sampling-vs-expectation** axis:

1. **$n$-Step Expected SARSA:** Samples the first $n-1$ transitions, then takes a full policy expectation at the bootstrap step $t + n$:
   $$G_t^{(n)} = R_{t+1} + \dots + \gamma^{n-1} R_{t+n} + \gamma^n \bar{V}_\pi(S_{t+n})$$
2. **$n$-Step Tree Backup:** Uses **no action sampling** in its target—at every intermediate step $k < h = \min(t+n, T)$, every unselected action $a \neq A_{k+1}$ contributes $\pi(a \mid S_{k+1}) Q(S_{k+1}, a)$ while the realized action $A_{k+1}$ continues down the tree weighted by $\pi(A_{k+1} \mid S_{k+1})$:
   $$G_k^{\text{TB}} = R_{k+1} + \gamma \sum_{a \neq A_{k+1}} \pi(a \mid S_{k+1}) Q(S_{k+1}, a) + \gamma \pi(A_{k+1} \mid S_{k+1}) G_{k+1}^{\text{TB}}$$
   with $G_h^{\text{TB}} = Q(S_h, A_h)$ for $h < T$ (and $G_{T-1}^{\text{TB}} = R_T$ at termination).
3. **$Q(\sigma)$ (De Asis et al., 2018):** Introduces a per-step sampling degree $\sigma_t \in [0, 1]$ (which may be constant, annealed, or state-dependent $\sigma(S_t)$): $\sigma_t = 1$ means **full sampling** (SARSA) and $\sigma_t = 0$ means **full expectation** (Tree Backup). Define the $Q(\sigma)$ TD error at step $k$:
   $$\delta_k^\sigma = R_{k+1} + \gamma \left[ \sigma_{k+1} Q(S_{k+1}, A_{k+1}) + (1 - \sigma_{k+1}) \bar{V}_\pi(S_{k+1}) \right] - Q(S_k, A_k)$$
   With on-policy sampling ($\rho_j = 1$; or general off-policy importance ratio $\rho_j = \frac{\pi(A_j \mid S_j)}{b(A_j \mid S_j)}$, Precup, Sutton, & Singh, 2000), the $n$-step $Q(\sigma)$ target expands equivalently in **TD-error series form** or **backward recursive form** ($h = \min(t+n, T)$):
   $$G_t^{(n,\sigma)} = Q(S_t, A_t) + \sum_{k=t}^{h-1} \delta_k^\sigma \prod_{j=t+1}^{k} \gamma \Big[ \sigma_j \rho_j + (1 - \sigma_j)\pi(A_j \mid S_j) \Big]$$
   $$G_{k:h}^\sigma = R_{k+1} + \gamma \Big[ \sigma_{k+1} Q(S_{k+1}, A_{k+1}) + (1 - \sigma_{k+1}) \bar{V}_\pi(S_{k+1}) \Big] + \gamma \Big[ \sigma_{k+1}\rho_{k+1} + (1 - \sigma_{k+1})\pi(A_{k+1} \mid S_{k+1}) \Big] \left( G_{k+1:h}^\sigma - Q(S_{k+1}, A_{k+1}) \right)$$
   Setting $\sigma_j \equiv 1$ ($\rho_j = 1$) recovers $n$-step SARSA; setting $\sigma_j \equiv 0$ recovers $n$-step Tree Backup; setting $\sigma_j = 1$ for $j < t+n$ and $\sigma_{t+n} = 0$ recovers $n$-step Expected SARSA.

---

## 3. Worked SO-101 Examples

### Example 1 — SO-101 Problem Formulation (Reach–Grasp–Lift–Place)

We formulate a discretized **4-stage tabletop pick-and-place** MDP for `so101_follower` matching [SO-101 Guide](../so101-guide.md) joint conventions:

- **State space $\mathcal{S}$:** Discrete tuple $s = (\text{stage}, i_{\text{pan}}, i_{\text{lift}})$ with $\text{stage} \in \{0:\text{Reach}, 1:\text{Grasp}, 2:\text{Lift-Transport}, 3:\text{Place}\}$, `shoulder_pan` grid index $i_{\text{pan}} \in \{0, \dots, 5\}$ spanning $[-0.60, +0.60]\text{ rad}$, and coupled pitch index $i_{\text{lift}} \in \{0, \dots, 3\}$ mapping `(shoulder_lift, elbow_flex, wrist_flex)` from low table hover ($z \approx 0.03\text{ m}$) to safe carry height ($z \approx 0.16\text{ m}$), with `wrist_roll = 0.0 rad`. Total states: $|\mathcal{S}| = 4 \times 6 \times 4 = 96$.
- **Action space $\mathcal{A}$:** $6$ discrete commands: `pan-` ($-0.24\text{ rad}$), `pan+` ($+0.24\text{ rad}$), `lift-` (lower arm), `lift+` (raise arm), `grip_close` (`gripper` $\to 0.15\text{ rad}$), and `grip_open` (`gripper` $\to 1.20\text{ rad}$).
- **Dynamics & Noise:** $95\%$ deterministic transition; $5\%$ probability of a random adjacent pan/lift slip modeling STS3215 gear backlash.
- **Rewards & Constraints:** $-0.05$ per step (20 Hz energy/time penalty), $+10.0$ upon releasing the block at the goal bin (`stage == 3` and `grip_open`), episode horizon $H = 50$, discount $\gamma = 0.95$, and tabletop safety floor $z \ge 0.015\text{ m}$.

---

### Example 2 — Step-by-Step Numerical Walkthrough (Forward vs. Backward Equivalence)

Suppose the SO-101 executes a 3-step sub-trajectory $S_0 \to S_1 \to S_2 \to S_3$ (terminal) with $\gamma = 0.9$, $\lambda = 0.8$, and $\alpha = 0.5$:

- $S_0$ (`shoulder_lift = 0.35 rad`, hovering): $V(S_0) = 0.00$
- $S_1$ (`shoulder_lift = 0.70 rad`, aligned over block): $V(S_1) = 0.20$, reward $R_1 = -0.10$
- $S_2$ (`gripper = 0.15 rad`, block grasped): $V(S_2) = 0.50$, reward $R_2 = -0.10$
- $S_3$ (Terminal lift success): $V(S_3) = 0.00$, reward $R_3 = +10.00$

**Step A: Forward-View $\lambda$-Return for $S_0$**

Compute the $n$-step returns starting at $t = 0$:

$$G_0^{(1)} = R_1 + \gamma V(S_1) = -0.10 + 0.9(0.20) = 0.0800$$

$$G_0^{(2)} = R_1 + \gamma R_2 + \gamma^2 V(S_2) = -0.10 + 0.9(-0.10) + 0.81(0.50) = 0.2150$$

$$G_0^{(3)} = R_1 + \gamma R_2 + \gamma^2 R_3 = -0.10 - 0.09 + 0.81(10.0) = 7.9100$$

Since $T = 3$, the weights are $(1 - \lambda) = 0.20$ for $n=1$, $(1 - \lambda)\lambda = 0.16$ for $n=2$, and $\lambda^2 = 0.64$ for the terminal return:

$$G_0^\lambda = 0.20(0.0800) + 0.16(0.2150) + 0.64(7.9100) = 0.0160 + 0.0344 + 5.0624 = 5.1128$$

Thus, the offline forward-view update to $V(S_0)$ is:

$$\Delta V^{\text{FWD}}(S_0) = \alpha \left( G_0^\lambda - V(S_0) \right) = 0.5(5.1128 - 0.00) = +2.5564$$

**Step B: Backward-View $\text{TD}(\lambda)$ with Eligibility Traces (Offline)**

Compute the three TD errors (holding $V$ fixed for offline equivalence):

$$\delta_0 = -0.10 + 0.9(0.20) - 0.00 = 0.0800$$

$$\delta_1 = -0.10 + 0.9(0.50) - 0.20 = 0.1500$$

$$\delta_2 = 10.00 + 0.9(0.00) - 0.50 = 9.5000$$

Track the eligibility trace $e_t(S_0)$ from $t = 0$ to $2$:

- $t = 0$: $e_0(S_0) = 1.0000 \implies \Delta V_0(S_0) = 0.5(0.0800)(1.0000) = 0.0400$
- $t = 1$: $e_1(S_0) = \gamma\lambda e_0(S_0) = 0.7200 \implies \Delta V_1(S_0) = 0.5(0.1500)(0.7200) = 0.0540$
- $t = 2$: $e_2(S_0) = \gamma\lambda e_1(S_0) = 0.5184 \implies \Delta V_2(S_0) = 0.5(9.5000)(0.5184) = 2.4624$

Summing the backward updates gives $\Delta V^{\text{BWD}}(S_0) = 0.0400 + 0.0540 + 2.4624 = +2.5564$—an **exact match** with $\Delta V^{\text{FWD}}(S_0)$!

---

### Example 3 — Runnable Python Implementation (`n-Step SARSA` vs. `SARSA(λ)` on SO-101)

Save and run this self-contained NumPy script to compare `SARSA(0)`, `4-step SARSA`, `SARSA(0.8)`, and `SARSA(1.0)` on the discretized SO-101 reach–grasp–lift–place MDP using exact LeRobot joint mappings:

```python
import numpy as np

JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]
PAN_ANGLES = np.linspace(-0.60, 0.60, 6)    # shoulder_pan (rad)
LIFT_POSES = np.array([                      # (shoulder_lift, elbow_flex, wrist_flex)
    [0.85, 0.95, 0.40],  # bin 0: low hover near tabletop
    [0.65, 0.85, 0.45],  # bin 1: mid-low
    [0.45, 0.75, 0.45],  # bin 2: mid-high
    [0.25, 0.60, 0.40],  # bin 3: safe carry height
])


class SO101PickPlaceMDP:
    """Discretized 4-stage SO-101 reach-grasp-lift-place task."""

    def __init__(self, seed: int = 42):
        self.n_pan, self.n_lift = len(PAN_ANGLES), len(LIFT_POSES)
        self.n_states = 4 * self.n_pan * self.n_lift
        self.n_actions = 6  # pan-, pan+, lift-, lift+, grip_close, grip_open
        self.rng = np.random.default_rng(seed)
        self.stage = self.pan = self.lift = self.steps = 0

    def _encode(self) -> int:
        return (self.stage * self.n_pan + self.pan) * self.n_lift + self.lift

    def current_joints(self) -> np.ndarray:
        grip = 0.15 if self.stage in (2, 3) else 1.20
        lift_q = LIFT_POSES[self.lift]
        return np.array([PAN_ANGLES[self.pan], lift_q[0], lift_q[1], lift_q[2], 0.0, grip])

    def reset(self) -> int:
        self.stage, self.pan, self.lift, self.steps = 0, 0, 3, 0
        return self._encode()

    def step(self, action: int) -> tuple[int, float, bool]:
        self.steps += 1
        reward, done = -0.05, False
        eff = int(self.rng.integers(0, 4)) if (action < 4 and self.rng.random() < 0.05) else action

        if eff == 0:
            self.pan = max(0, self.pan - 1)
        elif eff == 1:
            self.pan = min(self.n_pan - 1, self.pan + 1)
        elif eff == 2:
            self.lift = max(0, self.lift - 1)
        elif eff == 3:
            self.lift = min(self.n_lift - 1, self.lift + 1)

        if self.stage == 0 and self.pan == 3 and self.lift == 0:
            self.stage = 1  # reached above block
        elif self.stage == 1 and eff == 4:
            self.stage = 2  # gripper closed on block
        elif self.stage == 2 and self.pan == 5 and self.lift == 3:
            self.stage = 3  # carried to target bin
        elif self.stage == 3 and eff == 5:
            reward += 10.0  # placed & released
            done = True

        if self.steps >= 50:
            done = True
        return self._encode(), reward, done


def eps_greedy(Q: np.ndarray, s: int, eps: float, rng: np.random.Generator) -> int:
    if rng.random() < eps:
        return int(rng.integers(Q.shape[1]))
    best = np.flatnonzero(Q[s] == Q[s].max())
    return int(rng.choice(best))


def run_sarsa_lambda(episodes=200, alpha=0.2, gamma=0.95, lam=0.8, eps=0.1, seed=0):
    env = SO101PickPlaceMDP(seed=seed)
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    returns = np.zeros(episodes)
    for ep in range(episodes):
        E = np.zeros_like(Q)
        s = env.reset()
        a = eps_greedy(Q, s, eps, rng)
        done = False
        while not done:
            s_next, r, done = env.step(a)
            returns[ep] += r
            a_next = eps_greedy(Q, s_next, eps, rng) if not done else 0
            delta = r + (0.0 if done else gamma * Q[s_next, a_next]) - Q[s, a]
            E[s, a] += 1.0
            Q += alpha * delta * E
            E *= gamma * lam
            s, a = s_next, a_next
    return returns


def run_n_step_sarsa(n=4, episodes=200, alpha=0.2, gamma=0.95, eps=0.1, seed=0):
    env = SO101PickPlaceMDP(seed=seed)
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    returns = np.zeros(episodes)
    for ep in range(episodes):
        s = env.reset()
        a = eps_greedy(Q, s, eps, rng)
        states, actions, rewards = [s], [a], [0.0]
        T, t = float("inf"), 0
        while True:
            if t < T:
                s_next, r, done = env.step(actions[t])
                returns[ep] += r
                states.append(s_next)
                rewards.append(r)
                if done:
                    T = t + 1
                else:
                    actions.append(eps_greedy(Q, s_next, eps, rng))
            tau = t - n + 1
            if tau >= 0:
                end = min(tau + n, T)
                G = sum((gamma ** (i - tau - 1)) * rewards[i] for i in range(tau + 1, end + 1))
                if tau + n < T:
                    G += (gamma ** n) * Q[states[tau + n], actions[tau + n]]
                Q[states[tau], actions[tau]] += alpha * (G - Q[states[tau], actions[tau]])
            if tau == T - 1:
                break
            t += 1
    return returns


if __name__ == "__main__":
    configs = [
        ("SARSA(0) [lam=0.0]", lambda sd: run_sarsa_lambda(lam=0.0, seed=sd)),
        ("4-Step SARSA [n=4]", lambda sd: run_n_step_sarsa(n=4, seed=sd)),
        ("SARSA(lam) [lam=0.8]", lambda sd: run_sarsa_lambda(lam=0.8, seed=sd)),
        ("SARSA(1) [lam=1.0]", lambda sd: run_sarsa_lambda(lam=1.0, seed=sd)),
    ]
    for name, fn in configs:
        curve = np.mean([fn(sd) for sd in range(10)], axis=0)
        print(
            f"{name:22s} | Ep 1-30: {curve[:30].mean():6.2f} "
            f"| Ep 31-80: {curve[30:80].mean():6.2f} | Ep 151-200: {curve[150:].mean():6.2f}"
        )
```

---

### Example 4 — Algorithm Comparison & Real-World LeRobot Case

Running the Example 3 benchmark across 10 random seeds highlights the exact trade-offs from `L09_n_step_bootstrapping.pdf`:

| Algorithm | Ep 1–30 Avg Return | Ep 31–80 Avg Return | Ep 151–200 Avg Return | Robotics Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **`SARSA(0)`** ($\lambda=0$) | $-1.80$ | $+1.50$ | $+9.18$ | Slowest early learning: $+10$ placement reward backs up only 1 step per episode. |
| **`4-Step SARSA`** ($n=4$) | $-2.18$ | $+4.36$ | $+9.07$ | Propagates 4 steps at a time, but waits $n$ steps before updating and misses earlier stages. |
| **`SARSA(0.8)`** ($\lambda=0.8$) | **$+1.66$** | **$+8.99$** | $+9.13$ | **Best sample efficiency:** broadcasts final placement credit across all 4 stages immediately. |
| **`SARSA(1.0)`** ($\lambda=1.0$) | $+0.54$ | $+5.41$ | $+8.98$ | Full-horizon credit, yet noisier early updates due to Monte Carlo variance. |

**Bridging to LeRobot / `gym_hil` / HIL-SERL:** In real-world LeRobot workflows (continuous 6-DOF control with neural networks), maintaining per-state tabular traces $E[s,a]$ is impossible. Instead, **HIL-SERL** and modern off-policy learners approximate multi-step credit assignment using **$n$-step replay returns** ($n \in [3, 5]$) stored in the Parquet/replay buffer—capturing the rapid multi-step propagation of `n-step SARSA` while using a learned critic expectation (analogous to $\sigma_t = 0$ at the bootstrap step, i.e., **$n$-step Expected SARSA / Soft Bellman backup**) to keep target variance low on `so101_follower`.

---

### Example 5 — Exact Hand Calculation: $n$-Step Expected SARSA, Tree Backup, & $Q(\sigma)$ on a 2-Step SO-101 Grasp-Lift Transition

To compare **sampling vs. expectation** with exact arithmetic, suppose `so101_follower` operates at $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$) with $\gamma = 0.9$, $\alpha = 0.25$, and an $\epsilon$-greedy policy ($\epsilon = 0.20$) over two discrete actions $a_0$ (`Hold_Pose`) and $a_1$ (`Advance_Task`):

- **Trajectory & Telemetry (12V Feetech STS3215 normalized load $\in [0, 1]$ of $30\text{ kg}\cdot\text{cm}$ stall torque):**
  - $S_0$ (`PreGrasp_Hover`: `shoulder_pan = 0.24 rad`, `shoulder_lift = 0.65 rad`, `elbow_flex = 0.85 rad`, `wrist_flex = 0.45 rad`, `wrist_roll = 0.00 rad`, `gripper = 1.20 rad`; STS3215 load $= 0.35$). Arm takes $A_0 = a_1$ (`grip_close`, $\Delta\text{gripper} = -0.05\text{ rad/step}$, load rises to $0.60$), earning $R_1 = -0.20$.
  - $S_1$ (`Grasped_Low`: `gripper = 0.15 rad`). Arm takes $A_1 = a_1$ (`lift+`, $\Delta\text{shoulder\_lift} = -0.05\text{ rad}$, load $= 0.72$), earning $R_2 = +0.50$.
  - $S_2$ (`Lift_Mid`: `shoulder_lift = 0.45 rad`, `elbow_flex = 0.75 rad`), where an $\epsilon$-greedy exploration draw selects $A_2 = a_0$ (`Hold_Pose`).
- **Current Action-Values & $\epsilon$-Greedy Probabilities ($\pi(a_0\mid s) = 0.10$, $\pi(a_1\mid s) = 0.90$ at $S_1, S_2$):**
  - $Q(S_0, A_0) = 4.00$.
  - $Q(S_1, a_0) = 2.00$, $Q(S_1, a_1) = 5.00 \implies \bar{V}_\pi(S_1) = 0.10(2.00) + 0.90(5.00) = 4.70$.
  - $Q(S_2, a_0) = 4.00$, $Q(S_2, a_1) = 6.00 \implies \bar{V}_\pi(S_2) = 0.10(4.00) + 0.90(6.00) = 5.80$.

Compute the 2-step target $G_0^{(2,\sigma)}$ for $(S_0, A_0)$ under all four $Q(\sigma)$ regimes (on-policy, $\rho_1 = 1$):

1. **2-Step SARSA ($\sigma_1 = 1, \sigma_2 = 1$):**
   $$G_0^{(2,\text{SARSA})} = R_1 + \gamma R_2 + \gamma^2 Q(S_2, A_2) = -0.20 + 0.9(0.50) + 0.81(4.00) = 3.4900$$
   *(The random exploratory draw $A_2 = a_0$ pulls the target down sharply.)*
2. **2-Step Expected SARSA ($\sigma_1 = 1, \sigma_2 = 0$):**
   $$G_0^{(2,\text{ExpSARSA})} = R_1 + \gamma R_2 + \gamma^2 \bar{V}_\pi(S_2) = -0.20 + 0.45 + 0.81(5.80) = 4.9480$$
3. **2-Step Tree Backup ($\sigma_1 = 0, \sigma_2 = 0$):**
   $$G_1^{\text{TB}} = R_2 + \gamma \bar{V}_\pi(S_2) = 0.50 + 0.9(5.80) = 5.7200$$
   $$G_0^{(2,\text{TB})} = R_1 + \gamma \Big[ \pi(a_0\mid S_1)Q(S_1, a_0) + \pi(a_1\mid S_1)G_1^{\text{TB}} \Big] = -0.20 + 0.9\big[0.10(2.00) + 0.90(5.7200)\big] = 4.6132$$
4. **Hybrid $Q(\sigma)$ with $\sigma_1 = 0.5, \sigma_2 = 0.0$ (via $\delta_k^\sigma$ expansion):**
   - $\delta_0^\sigma = -0.20 + 0.9\big[0.5(5.00) + 0.5(4.70)\big] - 4.00 = -0.20 + 0.9(4.85) - 4.00 = +0.1650$.
   - $\delta_1^\sigma = 0.50 + 0.9\big[0 + 1.0(5.80)\big] - 5.00 = 0.50 + 5.22 - 5.00 = +0.7200$.
   - Step-1 weight: $\gamma\big[\sigma_1\rho_1 + (1-\sigma_1)\pi(A_1\mid S_1)\big] = 0.9\big[0.5(1) + 0.5(0.90)\big] = 0.8550$.
   - Target & update:
     $$G_0^{(2,\sigma)} = 4.00 + 0.1650 + 0.8550(0.7200) = 4.7806, \qquad \Delta Q(S_0, A_0) = 0.25(4.7806 - 4.00) = +0.19515$$
   Notice that $4.6132 < 4.7806 < 4.9480$: $Q(\sigma)$ smoothly interpolates between Tree Backup and Expected SARSA while remaining completely immune to the exploratory action $A_2 = a_0$.

---

### Example 6 — Exact Hand Calculation: Error Reduction Bound & Accumulating vs. Replacing Traces on a Revisited SO-101 State

This example verifies two subtle edge cases from `L09`: (a) the **$n$-step error reduction bound**, and (b) **revisited-state eligibility traces** when `so101_follower` hovers back into the same joint posture at $20\text{ Hz}$.

1. **$n$-Step Error Reduction Bound ($\gamma = 0.9$):**
   Suppose the initial value table $V_0$ for a $20\text{ Hz}$ SO-101 lift approach has worst-case error $\max_s |V_0(s) - V^\pi(s)| = 5.00$. By the Error Reduction Property, the worst-case expected return error contracts as $\gamma^n \cdot 5.00$:
   - $n = 1$: $0.9^1(5.00) = 4.5000$
   - $n = 2$: $0.9^2(5.00) = 4.0500$
   - $n = 4$: $0.9^4(5.00) = 3.2805$
2. **Accumulating vs. Replacing Traces on a Revisited State ($s_A \to s_A \to s_B \to \text{Terminal}$):**
   Due to a minor STS3215 gear slip at $20\text{ Hz}$, the arm revisits $s_A$ (`shoulder_pan = 0.00 rad`, `shoulder_lift = 0.65 rad`, `elbow_flex = 0.85 rad`, `gripper = 1.20 rad`; 12V load $= 0.42$) before moving to $s_B$ and terminating ($T = 3$, $\gamma = 0.9$, $\lambda = 0.8$, $\alpha = 0.2$):
   - Values: $V(s_A) = 1.00$, $V(s_B) = 3.00$, $V(S_3) = 0.00$; rewards $R_1 = -0.15$, $R_2 = -0.15$, $R_3 = +8.00$.
   - Offline TD errors:
     $$\delta_0 = -0.15 + 0.9(1.00) - 1.00 = -0.2500, \quad \delta_1 = -0.15 + 0.9(3.00) - 1.00 = +1.5500, \quad \delta_2 = 8.00 + 0 - 3.00 = +5.0000$$
   - **Accumulating Trace ($e_t(s_A) = \gamma\lambda e_{t-1}(s_A) + \mathbb{I}(S_t = s_A)$, $\gamma\lambda = 0.72$):**
     - $t = 0$: $e_0(s_A) = 1.0000 \implies \Delta_0 = 0.2(-0.2500)(1.0000) = -0.0500$
     - $t = 1$: $e_1(s_A) = 0.72(1.0000) + 1 = 1.7200 \implies \Delta_1 = 0.2(1.5500)(1.7200) = +0.5332$
     - $t = 2$: $e_2(s_A) = 0.72(1.7200) = 1.2384 \implies \Delta_2 = 0.2(5.0000)(1.2384) = +1.2384$
     - **Total Accumulating Update:** $\Delta V^{\text{acc}}(s_A) = -0.0500 + 0.5332 + 1.2384 = +1.7216$.
   - **Forward-View Multi-Visit Check (Every-Visit $\lambda$-Returns):**
     - Visit 1 ($t = 0$): $G_0^{(1)} = 0.7500$, $G_0^{(2)} = 2.1450$, $G_0^{(3)} = 6.1950 \implies G_0^\lambda = 0.2(0.7500) + 0.16(2.1450) + 0.64(6.1950) = 4.4580$, giving $0.2(4.4580 - 1.00) = +0.6916$.
     - Visit 2 ($t = 1$): $G_1^{(1)} = 2.5500$, $G_1^{(2)} = 7.0500 \implies G_1^\lambda = 0.2(2.5500) + 0.8(7.0500) = 6.1500$, giving $0.2(6.1500 - 1.00) = +1.0300$.
     - **Total Forward Update:** $+0.6916 + 1.0300 = +1.7216$ (**exact match with $\Delta V^{\text{acc}}(s_A)$!**).
   - **Replacing Trace ($e_t(s_A) = 1$ when $S_t = s_A$):**
     At $t = 1$, $e_1(s_A)$ resets to $1.0000$ instead of $1.7200$, and at $t = 2$, $e_2(s_A) = 0.7200$:
     $$\Delta V^{\text{rep}}(s_A) = 0.2\big[(-0.25)(1.00) + (1.55)(1.00) + (5.00)(0.72)\big] = 0.2(-0.25 + 1.55 + 3.60) = +0.9800$$
     *Robotics takeaway:* Replacing traces cap $e_t \le 1$ so repeated servo hover cycles at $20\text{ Hz}$ cannot amplify $\Delta V$ beyond $\alpha$-stability bounds.

---

### Example 7 — Runnable PyTorch Implementation ($n$-Step Expected SARSA, $Q(\sigma)$, and Forward/Backward $\text{TD}(\lambda)$ Equivalence Verifier on SO-101)

Save and run this self-contained PyTorch script (`so101_nstep_qsigma_torch.py`) to:
1. Validate 6-DOF SO-101 forward-kinematics safety ($z \ge 0.015\text{ m}$, $r \le 0.46\text{ m}$) across all 96 states using exact LeRobot joint names (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`).
2. Numerically verify the **Forward–Backward $\text{TD}(\lambda)$ Equivalence Theorem** in PyTorch across $\lambda \in \{0.0, 0.4, 0.8, 1.0\}$ (including revisited states) down to machine precision (`atol=1e-10`).
3. Benchmark a unified PyTorch **$n$-Step $Q(\sigma)$** solver across `4-Step SARSA` ($\sigma=1$), `4-Step Expected SARSA`, `4-Step Tree Backup` ($\sigma=0$), and `4-Step Q(sigma=0.5)` on the SO-101 pick-and-place task with 12V STS3215 load penalties.

```python
import torch

torch.set_default_dtype(torch.float64)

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
PAN_ANGLES = torch.linspace(-0.60, 0.60, 6)
LIFT_POSES = torch.tensor([
    [0.85, 0.95, 0.40],
    [0.65, 0.85, 0.45],
    [0.45, 0.75, 0.45],
    [0.25, 0.60, 0.40],
])


def so101_fk_torch(q: torch.Tensor) -> torch.Tensor:
    """Compute 3D SO-101 end-effector coordinates (x, y, z) in meters."""
    pan, lift, elbow, wrist_f = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    l1, l2, l3 = LINK_LENGTHS["upper_arm"], LINK_LENGTHS["forearm"], LINK_LENGTHS["wrist_to_tip"]
    t1, t2, t3 = lift, lift + elbow, lift + elbow + wrist_f
    r = l1 * torch.sin(t1) + l2 * torch.sin(t2) + l3 * torch.sin(t3)
    z = LINK_LENGTHS["base_height"] + l1 * torch.cos(t1) + l2 * torch.cos(t2) + l3 * torch.cos(t3)
    return torch.stack([r * torch.cos(pan), r * torch.sin(pan), z], dim=-1)


class SO101PickPlaceTorch:
    """96-state SO-101 reach-grasp-lift-place task at 20 Hz with 12V STS3215 load model."""

    def __init__(self, seed: int = 42):
        self.n_pan, self.n_lift = len(PAN_ANGLES), len(LIFT_POSES)
        self.n_states = 4 * self.n_pan * self.n_lift
        self.n_actions = 6  # pan-, pan+, lift-, lift+, grip_close, grip_open
        self.gen = torch.Generator().manual_seed(seed)
        self.stage = self.pan = self.lift = self.steps = 0

    def _encode(self) -> int:
        return (self.stage * self.n_pan + self.pan) * self.n_lift + self.lift

    def joint_tensor(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return all 96 state joint configurations (6-DOF) and verify FK workspace bounds."""
        qs = torch.zeros((self.n_states, len(JOINT_NAMES)))
        for st in range(4):
            grip = 0.15 if st in (2, 3) else 1.20
            for p in range(self.n_pan):
                for l in range(self.n_lift):
                    idx = (st * self.n_pan + p) * self.n_lift + l
                    qs[idx] = torch.tensor([
                        PAN_ANGLES[p], LIFT_POSES[l, 0], LIFT_POSES[l, 1],
                        LIFT_POSES[l, 2], 0.0, grip,
                    ])
        ee = so101_fk_torch(qs)
        r_reach = torch.linalg.norm(ee[:, :2], dim=-1)
        assert torch.all(ee[:, 2] >= 0.015) and torch.all(r_reach <= 0.46)
        return qs, ee

    def reset(self) -> int:
        self.stage, self.pan, self.lift, self.steps = 0, 0, 3, 0
        return self._encode()

    def step(self, action: int) -> tuple[int, float, bool]:
        self.steps += 1
        slip = torch.rand((), generator=self.gen).item() < 0.05
        eff = int(torch.randint(0, 4, (), generator=self.gen).item()) if (action < 4 and slip) else action
        if eff == 0:
            self.pan = max(0, self.pan - 1)
        elif eff == 1:
            self.pan = min(self.n_pan - 1, self.pan + 1)
        elif eff == 2:
            self.lift = max(0, self.lift - 1)
        elif eff == 3:
            self.lift = min(self.n_lift - 1, self.lift + 1)

        load_frac = 0.65 if (self.stage >= 2 and self.lift == 0) else 0.30
        reward, done = -0.05 - 0.02 * load_frac, False

        if self.stage == 0 and self.pan == 3 and self.lift == 0:
            self.stage = 1
        elif self.stage == 1 and eff == 4:
            self.stage = 2
        elif self.stage == 2 and self.pan == 5 and self.lift == 3:
            self.stage = 3
        elif self.stage == 3 and eff == 5:
            reward += 10.0
            done = True

        if self.steps >= 50:
            done = True
        return self._encode(), reward, done


def eps_greedy_probs(q_row: torch.Tensor, eps: float) -> torch.Tensor:
    """Return exact epsilon-greedy distribution pi(. | s) over discrete actions."""
    n_a = q_row.shape[0]
    probs = torch.full((n_a,), eps / n_a)
    best = torch.nonzero(q_row == q_row.max(), as_tuple=False).squeeze(-1)
    probs[best] += (1.0 - eps) / best.numel()
    return probs


def verify_td_lambda_equivalence_torch(env: SO101PickPlaceTorch, gamma: float = 0.95, alpha: float = 0.1):
    """Verify Forward-View vs Backward-View TD(lambda) offline update equality in PyTorch."""
    V0 = torch.linspace(-0.5, 0.5, env.n_states)
    gen = torch.Generator().manual_seed(7)
    traj_s, traj_r = [env.reset()], []
    for _ in range(25):
        a = int(torch.randint(0, env.n_actions, (), generator=gen).item())
        s_next, r, done = env.step(a)
        traj_r.append(r)
        traj_s.append(s_next)
        if done:
            break
    T = len(traj_r)

    for lam in (0.0, 0.4, 0.8, 1.0):
        E = torch.zeros(env.n_states)
        dV_bwd = torch.zeros(env.n_states)
        for t in range(T):
            v_next = 0.0 if t == T - 1 else V0[traj_s[t + 1]]
            delta_t = traj_r[t] + gamma * v_next - V0[traj_s[t]]
            E.mul_(gamma * lam)
            E[traj_s[t]] += 1.0
            dV_bwd.add_(alpha * delta_t * E)

        dV_fwd = torch.zeros(env.n_states)
        for t in range(T):
            g_lam = 0.0
            g_full = sum((gamma ** (k - t)) * traj_r[k] for k in range(t, T))
            for n in range(1, T - t):
                g_n = sum((gamma ** (k - t)) * traj_r[k] for k in range(t, t + n))
                g_n += (gamma ** n) * V0[traj_s[t + n]]
                g_lam += (1.0 - lam) * (lam ** (n - 1)) * g_n
            g_lam += (lam ** (T - t - 1)) * g_full
            dV_fwd[traj_s[t]] += alpha * (g_lam - V0[traj_s[t]])

        max_err = torch.max(torch.abs(dV_fwd - dV_bwd)).item()
        assert torch.allclose(dV_fwd, dV_bwd, atol=1e-10), f"Mismatch at lam={lam}: {max_err}"
        print(f"TD(lam={lam:.1f}) Forward-Backward max |dV_fwd - dV_bwd| = {max_err:.2e} [EXACT]")


def run_n_step_q_sigma_torch(
    n: int = 4,
    sigma_mode: str = "q_sigma",
    sigma_val: float = 0.5,
    episodes: int = 250,
    alpha: float = 0.25,
    gamma: float = 0.95,
    eps: float = 0.15,
    seed: int = 0,
) -> torch.Tensor:
    """Unified PyTorch n-step Q(sigma) covering SARSA, Expected SARSA, Tree Backup, and Hybrid Q(sigma)."""
    env = SO101PickPlaceTorch(seed=seed)
    gen = torch.Generator().manual_seed(seed + 100)
    Q = torch.zeros((env.n_states, env.n_actions))
    returns = torch.zeros(episodes)

    for ep in range(episodes):
        s0 = env.reset()
        p0 = eps_greedy_probs(Q[s0], eps)
        a0 = int(torch.multinomial(p0, 1, generator=gen).item())
        states, actions, rewards, pis = [s0], [a0], [0.0], [p0]
        T: int | None = None
        t = 0

        while True:
            if T is None:
                s_next, r, done = env.step(actions[t])
                returns[ep] += r
                states.append(s_next)
                rewards.append(r)
                if done:
                    T = t + 1
                    pis.append(torch.zeros(env.n_actions))
                else:
                    p_next = eps_greedy_probs(Q[s_next], eps)
                    pis.append(p_next)
                    actions.append(int(torch.multinomial(p_next, 1, generator=gen).item()))

            tau = t - n + 1
            if tau >= 0:
                h = min(tau + n, T) if T is not None else tau + n
                G = Q[states[h], actions[h]].item() if (T is None or tau + n < T) else 0.0
                for k in range(h - 1, tau - 1, -1):
                    if T is not None and k == T - 1:
                        G = rewards[k + 1]
                    else:
                        s_next, a_next = states[k + 1], actions[k + 1]
                        if sigma_mode == "sarsa":
                            sig = 1.0
                        elif sigma_mode == "expected_sarsa":
                            sig = 0.0 if k == h - 1 else 1.0
                        elif sigma_mode == "tree_backup":
                            sig = 0.0
                        else:
                            sig = sigma_val
                        v_bar = torch.dot(pis[k + 1], Q[s_next]).item()
                        pi_prob = pis[k + 1][a_next].item()
                        G = rewards[k + 1] + gamma * (
                            (sig + (1.0 - sig) * pi_prob) * G
                            + (1.0 - sig) * (v_bar - pi_prob * Q[s_next, a_next].item())
                        )

                s_tau, a_tau = states[tau], actions[tau]
                Q[s_tau, a_tau] += alpha * (G - Q[s_tau, a_tau])

            if T is not None and tau == T - 1:
                break
            t += 1

    return returns


if __name__ == "__main__":
    env = SO101PickPlaceTorch(seed=42)
    qs, ee = env.joint_tensor()
    print(f"Validated {qs.shape[0]} SO-101 6-DOF states ({', '.join(JOINT_NAMES)}): "
          f"min z={ee[:, 2].min():.3f} m, max reach={torch.linalg.norm(ee[:, :2], dim=-1).max():.3f} m\n")

    verify_td_lambda_equivalence_torch(env)
    print()

    modes = [
        ("4-Step SARSA (sig=1.0)", "sarsa", 1.0),
        ("4-Step Expected SARSA", "expected_sarsa", 0.0),
        ("4-Step Tree Backup (sig=0)", "tree_backup", 0.0),
        ("4-Step Q(sigma=0.5)", "q_sigma", 0.5),
    ]
    for label, mode, sig in modes:
        curves = torch.stack([run_n_step_q_sigma_torch(n=4, sigma_mode=mode, sigma_val=sig, seed=sd) for sd in range(5)])
        mean_curve = curves.mean(dim=0)
        print(f"{label:28s} | Ep 1-50: {mean_curve[:50].mean():6.2f} "
              f"| Ep 51-120: {mean_curve[50:120].mean():6.2f} | Ep 201-250: {mean_curve[200:].mean():6.2f}")
```

**Observed Output:**
```text
Validated 96 SO-101 6-DOF states (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper): min z=0.082 m, max reach=0.329 m

TD(lam=0.0) Forward-Backward max |dV_fwd - dV_bwd| = 0.00e+00 [EXACT]
TD(lam=0.4) Forward-Backward max |dV_fwd - dV_bwd| = 4.16e-17 [EXACT]
TD(lam=0.8) Forward-Backward max |dV_fwd - dV_bwd| = 2.78e-17 [EXACT]
TD(lam=1.0) Forward-Backward max |dV_fwd - dV_bwd| = 6.94e-17 [EXACT]

4-Step SARSA (sig=1.0)       | Ep 1-50:  -1.24 | Ep 51-120:   8.49 | Ep 201-250:   8.92
4-Step Expected SARSA        | Ep 1-50:  -0.01 | Ep 51-120:   8.30 | Ep 201-250:   8.91
4-Step Tree Backup (sig=0)   | Ep 1-50:  -2.01 | Ep 51-120:   7.73 | Ep 201-250:   9.06
4-Step Q(sigma=0.5)          | Ep 1-50:  -0.29 | Ep 51-120:   8.45 | Ep 201-250:   8.97
```

---

## 4. SO-101 Hardware Safety & Practical Tips

Deploying $n$-step bootstrapping or eligibility traces directly on physical **Feetech STS3215** servos introduces specific hardware considerations:

- **High $\lambda$ amplifies exploratory mistakes:** If $\lambda$ is close to $1.0$ and $\alpha$ is large, a lucky grasp preceded by jittery `shoulder_pan` oscillations reinforces those oscillations via $e_t(s,a)$. Prefer intermediate $\lambda \in [0.6, 0.85]$ (or $n \in [3, 5]$) so unnecessary early jitter decays cleanly.
- **Reset traces upon human intervention (`so101_leader`):** In `gym_hil` / HIL-SERL, when a human takes over on `so101_leader` to prevent a tabletop collision, zero out eligibility traces ($e_t \leftarrow 0$) or truncate the $n$-step buffer so the policy does not mistakenly credit its own risky trajectory for the human's recovery.
- **Keep action clamping & thermal monitors active:** Always clamp per-step joint increments to $|\Delta q_i| \le 0.05\text{ rad}$ at $20\text{ Hz}$, enforce $z_{\text{ee}} \ge 0.015\text{ m}$, and halt episodes if any STS3215 servo exceeds $60^\circ\text{C}$ or $80\%$ stall torque.

---

## 5. Hands-On Exercises

1. **Bootstrapping Spectrum & Variance:** Why does `SARSA(lambda = 0.8)` outperform both `SARSA(0)` and `SARSA(1.0)` during Episodes 31–80 on the SO-101 pick-and-place task?
   <details><summary>Solution</summary>
   <code>SARSA(0)</code> has minimal per-update variance but propagates the sparse $+10.0$ placement reward only one timestep per episode, starving early reaching states of signal. <code>SARSA(1.0)</code> propagates credit all the way to $t=0$ immediately, but behaves like Monte Carlo—accumulating variance from all random $\epsilon$-greedy exploratory actions along the 50-step trajectory. Intermediate $\lambda = 0.8$ geometrically blends short- and long-horizon returns, propagating reward across all 4 stages quickly while dampening distant exploratory noise.
   </details>

2. **Verify $\lambda$-Return Weights:** Show algebraically that for an infinite sequence of $n$-step returns, the weights $w_n = (1-\lambda)\lambda^{n-1}$ sum to $1$ for any $\lambda \in [0, 1)$, and verify that for a finite episode terminating at $T$, $(1-\lambda)\sum_{n=1}^{T-t-1}\lambda^{n-1} + \lambda^{T-t-1} = 1$.
   <details><summary>Solution</summary>
   For the infinite geometric series, $\sum_{n=1}^\infty (1-\lambda)\lambda^{n-1} = (1-\lambda)\sum_{k=0}^\infty \lambda^k = (1-\lambda)\frac{1}{1-\lambda} = 1$. For finite $T$, let $m = T-t-1$; the partial geometric sum is $(1-\lambda)\frac{1-\lambda^m}{1-\lambda} = 1 - \lambda^m$. Adding the terminal weight $\lambda^m$ gives $(1-\lambda^m) + \lambda^m = 1$.
   </details>

3. **Extending Example 2 ($\lambda = 0$ and $\lambda = 1$):** Using the numbers from Example 2 ($V = [0.0, 0.2, 0.5, 0.0]$, $R = [0, -0.1, -0.1, 10.0]$, $\gamma=0.9, \alpha=0.5$), compute the offline backward-view update $\Delta V(S_0)$ for $\lambda = 0$ and $\lambda = 1$, and verify they match `TD(0)` and Monte Carlo respectively.
   <details><summary>Solution</summary>
   From Example 2, $\delta_0 = 0.08$, $\delta_1 = 0.15$, $\delta_2 = 9.50$, and $G_0 = -0.1 + 0.9(-0.1) + 0.81(10.0) = 7.91$.
   <ul>
   <li>For $\lambda=0$: $e_0(S_0)=1, e_1(S_0)=e_2(S_0)=0$, so $\Delta V(S_0) = 0.5(0.08)(1) = +0.0400$, matching <code>TD(0)</code>.</li>
   <li>For $\lambda=1$: $e_0=1, e_1=0.9, e_2=0.81$, so $\Delta V(S_0) = 0.5[0.08(1) + 0.15(0.9) + 9.50(0.81)] = 0.5[0.08 + 0.135 + 7.695] = 0.5(7.91) = +3.9550$, which equals $\alpha[G_0 - V(S_0)] = 0.5(7.91 - 0) = +3.9550$.</li>
   </ul>
   </details>

4. **Choosing $\sigma_t$ in $Q(\sigma)$ for SO-101:** Suppose `so101_follower` uses an $\epsilon$-greedy policy over $6$ discrete joint actions. When is setting $\sigma_t = 0$ (Tree Backup / Expected SARSA) preferable to $\sigma_t = 1$ (SARSA), and what is its computational trade-off?
   <details><summary>Solution</summary>
   Setting $\sigma_t = 0$ eliminates variance from random $\epsilon$-greedy exploration actions in the target (especially valuable near the tabletop or when $\epsilon$ is large), producing cleaner value targets. The trade-off is evaluating $\sum_{a \in \mathcal{A}} \pi(a \mid S_{t+1}) Q(S_{t+1}, a)$ over all $|\mathcal{A}| = 6$ actions per step instead of a single sampled $Q(S_{t+1}, A_{t+1})$—negligible for 6 discrete actions, but prohibitive if $|\mathcal{A}|$ is very large or continuous without an analytical/sampled critic expectation.
   </details>

---

## 6. Key Takeaways

- **Bootstrapping sits on a depth spectrum:** $1$-step TD (`TD(0)`) minimizes per-step variance at the cost of bias and slow credit propagation; Monte Carlo is unbiased but high-variance and strictly episodic.
- **$n$-step returns & $\lambda$-returns:** $G_t^{(n)}$ bootstraps after $n$ rewards, while $G_t^\lambda = (1-\lambda)\sum_{n=1}^\infty \lambda^{n-1} G_t^{(n)}$ smoothly averages all horizons.
- **Eligibility traces enable online credit assignment:** Backward-view $\text{TD}(\lambda)$ and $\text{SARSA}(\lambda)$ combine **recency** and **frequency** via $e_t = \gamma\lambda e_{t-1} + \mathbb{I}$, matching forward-view offline updates exactly.
- **Unifying depth and width with $Q(\sigma)$:** $\sigma_t \in [0, 1]$ continuously interpolates between pure sampling ($n$-step SARSA, $\sigma_t=1$) and full policy expectation (Tree Backup, $\sigma_t=0$), with $n$-step Expected SARSA in between.

---

[← Previous: Module 08](08-q-learning-sarsa.md) · [Course Home](../index.md) · [Next: Module 10 →](10-linear-vfa.md)
