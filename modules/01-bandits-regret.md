[Course Home](../index.md) · [SO-101 Guide](../so101-guide.md) · [← Previous: SO-101 Guide](../so101-guide.md) · [Next: Module 02 →](02-contextual-bayesian-bandits.md)

# Module 01: Exploration: Bandits & Regret

**Source Lecture:** `L01_bandits_regret.pdf` · **Signature SO-101 Task:** Selecting the optimal `gripper` closing torque & approach preset across $K$ discrete grasp primitives.

> **Interactive Lab:** [Launch Notebook (01_bandits_regret.ipynb)](../notebooks/01_bandits_regret.ipynb ':ignore')

> **Interactive widget:** [UCB1 vs Thompson Sampling: SO-101 Grasp-Force Explorer](../visuals/m01-ucb-vs-thompson.html ':ignore'). It animates the arm and plots regret curves live, with sliders for c, the Beta priors, ε, K, and the reward gap.

> **Interactive widget:** [UCB1 vs Thompson Sampling: SO-101 Grasp-Force Explorer](../visuals/m01-ucb-vs-thompson.html). It animates the arm and plots regret curves live, with sliders for c, the Beta priors, ε, K, and the reward gap.

---

## Learning Objectives

By the end of this module, you will be able to:
- Formulate discrete robotic parameter selection (such as choosing among $K$ SO-101 grasp primitives) as a stateless **Multi-Armed Bandit (MAB)** with bandit feedback and bounded rewards $r \in [0, 1]$.
- Define cumulative **regret** against the oracle best arm $\mu^*$ and explain why single-sample **Greedy** commitment fails with constant probability.
- Derive high-probability confidence intervals via **Hoeffding's Inequality** and prove the $O(K^{1/3} T^{2/3} (\ln(K/\delta))^{1/3})$ regret bound of **Explore & Commit (ETC)**.
- Apply the **Optimism in the Face of Uncertainty (OFU)** principle to implement the **Upper Confidence Bound (UCB)** algorithm and derive its near-optimal $O(\sqrt{K T \ln(KT/\delta)})$ regret.
- Translate bandit exploration loops safely onto physical **Feetech STS3215** servos (`so101_follower`) without exceeding stall-torque or thermal budgets.

---

## 1. Why This Matters on the Hugging Face SO-101 Arm

When deploying a **Hugging Face SO-101** (`so101_follower`) arm on a repetitive pick-and-place station—say picking a small plastic cup or USB charger from a fixed jig—you rarely start by training a full 6-DOF continuous visuomotor policy from scratch. Instead, you often have $K$ hand-crafted or teleoperated **grasp primitives** recorded with `so101_leader`. Each primitive specifies a pre-grasp wrist orientation (`wrist_flex`, `wrist_roll`), approach height (`shoulder_lift`, `elbow_flex`, `shoulder_pan`), and a `gripper` closing angle and torque limit on **Feetech STS3215** Motor ID 6.

Even in a single fixed setup, **rewards are stochastic**:
- Backlash in the 3D-printed PLA/PETG linkage, slight foam-pad compliance on the `gripper` jaw, and micro-slip on smooth objects make each grasp succeed with an unknown probability $p_k$.
- Too little `gripper` torque drops the object; excessive torque spikes STS3215 servo load ($\tau_{\text{load}} \in [0, 1000]$), risks cracking PLA finger mounts, or triggers thermal shutdown ($> 60^\circ\text{C}$).
- Crucially, **you only observe the outcome of the primitive you actually execute** (*bandit feedback*)—you never see whether an untried primitive would have succeeded on that trial.

Should the robot keep re-running the first primitive that worked once (**exploitation**), or deliberately test alternative presets to discover a higher-yield, lower-load grasp (**exploration**)? Multi-Armed Bandits give us the exact mathematical machinery to resolve this **exploration–exploitation trade-off** with provable sample efficiency.

---

## 2. Core Theory & Mathematics

### 2.1 The Exploration–Exploitation Trade-off

Every sequential decision-maker under uncertainty faces a chicken-and-egg dilemma:
- **Exploitation:** Select the action that looks best given data collected so far, maximizing immediate reward.
- **Exploration:** Select an under-tested action, sacrificing short-term reward to gather information that improves future decisions.

Pure exploitation locks onto lucky early failures/mediocrities; pure exploration wastes trials on clearly inferior actions. We need **systematic, uncertainty-driven exploration**.

### 2.2 Multi-Armed Bandit (MAB) Interaction Protocol

A Multi-Armed Bandit strips Reinforcement Learning down to its exploration core by removing state transitions:
- **No state / no context:** Decisions do not depend on an observed state $s_t$.
- **$K$ discrete arms (actions):** $\{a_1, \dots, a_K\}$.
- **Unknown reward distributions:** Each arm $k \in \{1, \dots, K\}$ has a fixed, unknown distribution $\nu_k$ over bounded scalar rewards $r \in [0, 1]$ with unknown mean $\mu_k = \mathbb{E}_{r \sim \nu_k}[r]$.
- **Bandit (partial) feedback:** Pulling arm $I_t$ reveals only $r_t \sim \nu_{I_t}$ (i.i.d. conditioned on $I_t$), never the rewards of untried arms.

**Classical vs. Robotic Motivation:** In **online advertising** (`L01`, slide 6), each arm corresponds to a candidate ad creative and the scalar reward is its binary click-through outcome ($r_t \in \{0, 1\}$ with unknown click-through rate $\mu_k$). On the **SO-101**, each arm is a discrete `gripper`/wrist grasp preset and the reward combines grasp success with normalized 12V servo load. In both domains, counterfactual outcomes for unchosen arms remain unobserved.

**Interaction Protocol** for horizon $T$ ($t = 0, \dots, T-1$):
1. Agent selects arm $I_t \in \{1, \dots, K\}$ using historical observations $\{(I_\tau, r_\tau)\}_{\tau=0}^{t-1}$.
2. Agent observes i.i.d. scalar reward $r_t \sim \nu_{I_t}$.

```mermaid
flowchart LR
    Agent["Bandit Policy (History of Pulls & Rewards)"] -->|"Selects Arm It in 1..K"| Env["SO-101 Arm / Grasp Primitive"]
    Env -->|"Executes Gripper Command & Observes Outcome"| Reward["i.i.d. Reward rt in [0, 1]"]
    Reward -->|"Updates N(It) and Empirical Mean"| Agent
```

### 2.3 Regret: Measuring Opportunity Loss

Let $\mu^* = \max_{k \in \{1, \dots, K\}} \mu_k$ denote the mean reward of an optimal arm $I^* \in \arg\max_k \mu_k$. Because $\mu^*$ is unknown to the learner, we evaluate an algorithm via its **cumulative (expected) regret** over $T$ rounds—the expected total reward lost compared to an oracle that pulls $I^*$ on every round:

$$\text{Regret}_T = T \mu^* - \mathbb{E}\left[\sum_{t=0}^{T-1} \mu_{I_t}\right] = \mathbb{E}\left[\sum_{t=0}^{T-1} (\mu^* - \mu_{I_t})\right] = \sum_{k=1}^{K} \Delta_k\, \mathbb{E}\left[n_T(k)\right]$$

where $\Delta_k = \mu^* - \mu_k \ge 0$ is the **suboptimality gap** of arm $k$ and $n_T(k) = \sum_{t=0}^{T-1} \mathbb{I}\{I_t = k\}$ is the random number of times arm $k$ is pulled. *(Note: $\text{Regret}_T$ above is also called **pseudo-regret** in stochastic bandits; by linearity of expectation and $\mathbb{E}[r_t \mid I_t] = \mu_{I_t}$, it equals $\mathbb{E}[\sum_{t=0}^{T-1} (\mu^* - r_t)]$, isolating policy error from zero-mean reward noise.)* An algorithm is *no-regret* if $\text{Regret}_T = o(T)$, meaning average per-step regret $\text{Regret}_T / T \to 0$ as $T \to \infty$.

### 2.4 Why the Greedy Algorithm Fails

Consider the naive **Greedy Algorithm**:
1. Pull each arm $k \in \{1, \dots, K\}$ **once** ($t = 0, \dots, K-1$).
2. Commit forever ($t = K, \dots, T-1$) to $\hat{I} = \arg\max_k r_k$.

Because rewards are stochastic, a single sample can invert the true ranking. Suppose $K = 2$ with Bernoulli rewards:
- Arm $a_1$ (optimal): $P(r = 1) = 0.60$, $P(r = 0) = 0.40$ ($\mu_1 = 0.60$).
- Arm $a_2$ (suboptimal): $P(r = 1) = 0.40$, $P(r = 0) = 0.60$ ($\mu_2 = 0.40$).

The probability of observing $(r_0, r_1) = (0, 1)$ on the first two pulls is $0.40 \times 0.40 = 0.16$ (**16%**). Whenever that happens, Greedy permanently commits to $a_2$ and suffers $\Delta_2 = 0.20$ regret per step for all remaining $T - 2$ rounds, yielding **linear regret** $\text{Regret}_T \ge 0.16 \cdot 0.20 (T - 2) = \Omega(T)$. *(Edge case: ties $(0, 0)$ and $(1, 1)$ also occur with probability $0.40\cdot 0.60 + 0.60\cdot 0.40 = 0.48$; under uniform random tie-breaking, Greedy picks $a_2$ on half of those ties, raising its total bad-commitment probability to $0.16 + 0.24 = 40\%$.)*

### 2.5 Explore & Commit (ETC) Algorithm

To prevent single-sample accidents, **Explore & Commit (ETC)** separates exploration and exploitation into two rigid phases with a fixed per-arm budget $N \ge 1$ ($T \gg K$, $NK \le T$):

1. **Explore phase:** For $k = 1, \dots, K$, pull arm $k$ exactly $N$ times ($NK$ rounds total) and compute its empirical mean:
   $$\hat{\mu}_k = \frac{1}{N} \sum_{j=1}^{N} r_{k, j}$$
2. **Commit (Exploit) phase:** Identify $\hat{I} = \arg\max_{k \in \{1, \dots, K\}} \hat{\mu}_k$ (breaking ties arbitrarily). For $t = NK, \dots, T-1$, pull $\hat{I}$ exclusively.

*Edge cases:* (i) If $NK \ge T$, the algorithm never enters the commit phase and degenerates to pure uniform exploration. (ii) Choosing $N$ requires knowing the horizon $T$ in advance, so ETC is **not anytime**.

### 2.6 Hoeffding's Inequality & High-Probability Confidence Intervals

How close is $\hat{\mu}_k$ to $\mu_k$ after $N$ i.i.d. pulls? **Theorem 1 (Hoeffding's Inequality; Hoeffding, 1963)** states that for independent bounded random variables $X_1, \dots, X_N$ with $X_j \in [a_j, b_j]$ almost surely and empirical mean $\bar{X}_N = \frac{1}{N}\sum_{j=1}^N X_j$:

$$\mathbb{P}\left(|\bar{X}_N - \mathbb{E}[\bar{X}_N]| \ge \epsilon\right) \le 2 \exp\!\left(-\frac{2 N^2 \epsilon^2}{\sum_{j=1}^{N} (b_j - a_j)^2}\right)$$

Specializing to i.i.d. rewards $r_{k,1}, \dots, r_{k,N} \in [0, 1]$ gives $b_j - a_j = 1$ (if rewards instead lie in $[a, b]$, replace $2N\epsilon^2$ with $\frac{2N\epsilon^2}{(b-a)^2}$):

$$\mathbb{P}\left(|\hat{\mu}_k - \mu_k| \ge \epsilon\right) \le 2 \exp(-2 N \epsilon^2) \qquad \text{(one-sided: } \mathbb{P}(\hat{\mu}_k - \mu_k \ge \epsilon) \le \exp(-2 N \epsilon^2)\text{)}$$

Setting the right-hand side to a failure probability $\delta \in (0, 1)$ (e.g., $\delta = 0.01$ for $99\%$ confidence) and solving for $\epsilon$ gives the **single-arm confidence interval**: with probability at least $1 - \delta$,

$$|\hat{\mu}_k - \mu_k| \le \sqrt{\frac{\ln(2/\delta)}{2N}}$$

During ETC exploitation, we compare *all* $K$ arms simultaneously. Applying a **union bound** over $\{1, \dots, K\}$ with per-arm failure budget $\delta / K$:

$$\mathbb{P}\left(\exists k \in \{1, \dots, K\} : |\hat{\mu}_k - \mu_k| > \epsilon_N\right) \le \sum_{k=1}^{K} \mathbb{P}\left(|\hat{\mu}_k - \mu_k| > \epsilon_N\right) \le K \cdot \frac{\delta}{K} = \delta$$

Hence, with probability at least $1 - \delta$, **simultaneously for every arm** $k \in \{1, \dots, K\}$:

$$|\hat{\mu}_k - \mu_k| \le \epsilon_N \triangleq \sqrt{\frac{\ln(2K/\delta)}{2N}}$$

### 2.7 ETC Regret Analysis, $O(T^{2/3})$ Scaling, & Gap-Known vs. Gap-Oblivious Bounds

Assume the $(1-\delta)$-probability good event $\mathcal{E} = \{\forall k \in \{1,\dots,K\},\; |\hat{\mu}_k - \mu_k| \le \epsilon_N\}$ holds:
1. **Exploration Regret:** During the $NK$ exploration rounds, we pull every arm—including suboptimal ones—with worst-case per-round regret at most $1$ (since $r \in [0, 1]$). Exactly, exploration regret is $N \sum_{k=1}^K \Delta_k \le N(K-1) \le NK$ (since at least one arm is optimal with $\Delta_{I^*} = 0$).
2. **Exploitation Regret:** Let $\hat{I} = \arg\max_k \hat{\mu}_k$ and $I^* = \arg\max_k \mu_k$. Even if $\hat{I} \ne I^*$, we know $\hat{\mu}_{I^*} - \hat{\mu}_{\hat{I}} \le 0$ by definition of $\hat{I}$. Therefore, on event $\mathcal{E}$, the per-round exploitation regret is at most twice the confidence radius:
   $$\mu^* - \mu_{\hat{I}} = (\mu_{I^*} - \hat{\mu}_{I^*}) + \underbrace{(\hat{\mu}_{I^*} - \hat{\mu}_{\hat{I}})}_{\le 0} + (\hat{\mu}_{\hat{I}} - \mu_{\hat{I}}) \le \epsilon_N + 0 + \epsilon_N = 2\epsilon_N$$
   Over the remaining $T - NK \le T$ rounds, exploitation regret on $\mathcal{E}$ is at most $2 (T - NK) \epsilon_N \le 2 T \epsilon_N = T \sqrt{\frac{2 \ln(2K/\delta)}{N}}$.

Combining both phases (and adding $\delta T$ for the failure event $\mathcal{E}^c$, since regret on $\mathcal{E}^c$ is at most $T$, e.g. with $\delta = 1/T$ so $\delta T = 1$), total expected regret is bounded by:

$$\text{Regret}_T \le NK + T \sqrt{\frac{2 \ln(2K/\delta)}{N}} + \delta T$$

To optimize $N$, differentiate $f(N) = NK + T \sqrt{2 \ln(2K/\delta)}\, N^{-1/2}$ with respect to $N$ and set to zero (note $f''(N) = \frac{3}{4} T \sqrt{2\ln(2K/\delta)}\, N^{-5/2} > 0$, confirming a unique global minimum):

$$K - \frac{1}{2} T \sqrt{2 \ln(2K/\delta)}\, N^{-3/2} = 0 \implies N^* = \left(\frac{T}{K}\right)^{2/3} \left(\frac{\ln(2K/\delta)}{2}\right)^{1/3}$$

*(In practice, take $N_{\text{etc}} = \min(\lceil N^* \rceil, \lfloor T / K \rfloor)$ so $N_{\text{etc}} K \le T$.)* Substituting $N^*$ back yields:

$$\text{Regret}_T = O\left(K^{1/3} T^{2/3} (\ln(K/\delta))^{1/3}\right) = \tilde{O}(T^{2/3})$$

Notice the average regret $\text{Regret}_T / T = O(K^{1/3} T^{-1/3} (\ln(K/\delta))^{1/3}) \to 0$ as $T \to \infty$.

> **Why Some References Quote $O(T^{1/2})$ or $O(\ln T)$ for ETC (Gap-Aware vs. Gap-Oblivious):** As noted in `L01` (slides 39–41), if the minimum suboptimality gap $\Delta = \min_{k : \Delta_k > 0} \Delta_k$ is **known in advance**, one can pick $N = \lceil \frac{2 \ln(2K/\delta)}{\Delta^2} \rceil$ so that $2\epsilon_N < \Delta$. On the good event $\mathcal{E}$, any suboptimal arm then satisfies $\mu^* - \mu_{\hat{I}} \le 2\epsilon_N < \Delta$, forcing $\hat{I}$ to be optimal and eliminating exploitation regret altogether! That yields gap-dependent regret $O\!\left(\frac{K \ln(KT)}{\Delta}\right)$ (or $O(\sqrt{KT \ln(KT)}) = \tilde{O}(T^{1/2})$ worst-case at $\Delta \asymp \sqrt{K/T}$). However, knowing $\Delta$ before running experiments on a physical SO-101 arm is rarely realistic—without prior gap knowledge, ETC is stuck at $\tilde{O}(T^{2/3})$. Can an **adaptive, gap-oblivious** algorithm achieve $\tilde{O}(\sqrt{KT})$?

### 2.8 Statistics to Maintain & Optimism in the Face of Uncertainty (OFU)

Instead of committing irreversibly after $NK$ steps, we can maintain **anytime statistics** at every round $t$:
- $N_t(k) = \sum_{\tau=0}^{t-1} \mathbb{I}\{I_\tau = k\}$: number of times arm $k$ has been pulled prior to step $t$.
- $\hat{\mu}_t(k) = \frac{1}{N_t(k)} \sum_{\tau < t : I_\tau = k} r_\tau$: empirical mean of arm $k$ before step $t$.

Because arm $k$'s empirical mean changes **only** when its pull count $N_t(k) = n \in \{1, \dots, T\}$ increments, there are at most $KT$ distinct sample-mean pairs $(k, n)$ across the entire horizon $T$. Taking a **union bound over all $K$ arms and all $n \in \{1, \dots, T\}$** (replacing $\delta$ with $\delta / (KT)$ in Hoeffding's bound), with probability at least $1 - \delta$, simultaneously for every $t \in \{1, \dots, T\}$ and every $k \in \{1, \dots, K\}$ with $N_t(k) \ge 1$:

$$|\hat{\mu}_t(k) - \mu_k| \le b_t(k) \triangleq \sqrt{\frac{\ln(2KT/\delta)}{2 N_t(k)}}$$

The confidence interval $[\hat{\mu}_t(k) - b_t(k),\; \hat{\mu}_t(k) + b_t(k)]$ shrinks as $1/\sqrt{N_t(k)}$: rarely tried arms have **wide** intervals, while heavily tried arms have **narrow** intervals.

This motivates **Optimism in the Face of Uncertainty (OFU)**: pretend each arm's true mean sits at the **upper edge** of its confidence interval, and pick the arm with the highest Upper Confidence Bound!

```mermaid
flowchart TD
    Init["Init: Pull Each Arm k = 1..K Once (t = 0..K-1)"] --> Stats["Maintain Pull Count Nt(k) and Empirical Mean mu_hat_t(k)"]
    Stats --> UCB["Compute UCB_t(k) = mu_hat_t(k) + sqrt(ln(2KT/delta) / (2 Nt(k)))"]
    UCB --> Pick["Pick It = argmax_k UCB_t(k)"]
    Pick --> Check{"Why was It Chosen?"}
    Check -->|"Small Nt(k) -> Wide Bonus bt(k)"| Explore["Explore Uncertain Arm"]
    Check -->|"Large Nt(k) & High mu_hat_t(k)"| Exploit["Exploit Proven Good Arm"]
    Explore --> Update["Execute on SO-101, Observe rt, Update Stats"]
    Exploit --> Update
    Update -->|"t < T"| Stats
```

### 2.9 The UCB Algorithm, Per-Step Regret, & $O(\sqrt{K T \ln(KT)})$ Bound

**UCB Algorithm** (following `L01` and Wen Sun's CS4789 UCB Note):
1. **Initialize:** For $t = 0, \dots, K-1$, pull each arm once ($I_t = t + 1$), observe $r_t$, set $N_K(k) = 1$, $\hat{\mu}_K(k) = r_{k-1}$.
2. **Loop** for $t = K, \dots, T-1$:
   - Compute $\text{UCB}_t(k) = \hat{\mu}_t(k) + b_t(k)$, where $b_t(k) = \sqrt{\frac{\ln(2KT/\delta)}{2 N_t(k)}}$ *(or the horizon-free **UCB1** bonus $\sqrt{\frac{2 \ln t}{N_t(k)}}$ from Auer, Cesa-Bianchi, & Fischer, 2002 when $T$ is unknown)*.
   - Select $I_t = \arg\max_{k \in \{1, \dots, K\}} \text{UCB}_t(k)$.
   - Observe $r_t \sim \nu_{I_t}$; update $N_{t+1}(I_t) = N_t(I_t) + 1$ and $\hat{\mu}_{t+1}(I_t) = \hat{\mu}_t(I_t) + \frac{r_t - \hat{\mu}_t(I_t)}{N_{t+1}(I_t)}$.

**Intuition (Why UCB Works):** An arm $I_t$ is selected either because (1) $N_t(I_t)$ is small so its uncertainty bonus $b_t(I_t)$ is large (**exploration**), or (2) $N_t(I_t)$ is large and $\hat{\mu}_t(I_t)$ is genuinely close to $\mu^*$ (**exploitation**).

**Per-Step Regret:** On the $(1-\delta)$-probability event where $|\hat{\mu}_t(k) - \mu_k| \le b_t(k)$ holds for all $t, k$:
$$\mu^* = \mu_{I^*} \le \hat{\mu}_t(I^*) + b_t(I^*) = \text{UCB}_t(I^*) \le \text{UCB}_t(I_t) = \hat{\mu}_t(I_t) + b_t(I_t) \le \mu_{I_t} + 2 b_t(I_t)$$
Hence the instantaneous regret at step $t \ge K$ satisfies:

$$\mu^* - \mu_{I_t} \le 2 b_t(I_t) = 2 \sqrt{\frac{\ln(2KT/\delta)}{2 N_t(I_t)}} = \sqrt{\frac{2 \ln(2KT/\delta)}{N_t(I_t)}}$$

When $N_t(I_t)$ is small, per-step regret can be large (exploration); as $N_t(I_t)$ grows, per-step regret shrinks automatically!

**Cumulative Regret Proof Sketch (Clustered-Arm Trick):** Group post-initialization rounds $t \in \{K, \dots, T-1\}$ into $K$ clusters by which arm $k$ was pulled, letting $n_T(k) \ge 1$ be total pulls of arm $k$ over $t = 0, \dots, T-1$ ($\sum_{k=1}^K n_T(k) = T$). Because arm $k$ already has $N_K(k) = 1$ after initialization, its $n_T(k) - 1$ post-initialization pulls see counts $N_t(k) = 1, 2, \dots, n_T(k) - 1$. Summing the per-step bound over all post-initialization rounds gives:

$$\sum_{t=K}^{T-1} \frac{1}{\sqrt{N_t(I_t)}} = \sum_{k=1}^{K} \sum_{j=1}^{n_T(k)-1} \frac{1}{\sqrt{j}} \le \sum_{k=1}^{K} \sum_{j=1}^{n_T(k)} \frac{1}{\sqrt{j}} \le \sum_{k=1}^{K} \int_0^{n_T(k)} \frac{dx}{\sqrt{x}} = \sum_{k=1}^{K} 2\sqrt{n_T(k)}$$

Applying **Jensen's inequality** to the concave function $\sqrt{\cdot}$ (equivalently, Cauchy–Schwarz with $\sqrt{K} = \sqrt{\sum_{k=1}^K 1^2}$, since $\frac{1}{K}\sum_{k=1}^K n_T(k) = \frac{T}{K}$):

$$\sum_{k=1}^{K} \sqrt{n_T(k)} = K \left(\frac{1}{K} \sum_{k=1}^{K} \sqrt{n_T(k)}\right) \le K \sqrt{\frac{1}{K} \sum_{k=1}^{K} n_T(k)} = \sqrt{K T}$$

Adding the $K$ initialization steps (at most $K - 1 \le K$ regret) and setting $\delta = 1/T$ (so the $\delta T$ failure event adds at most $1$ to expected regret) yields:

$$\text{Regret}_T \le K + 2\sqrt{2 K T \ln(2 K T^2)} + 1 = O\left(\sqrt{K T \ln(KT)}\right)$$

**Theorem 2 (Gap-Dependent Logarithmic Regret of UCB1; Auer, Cesa-Bianchi, & Fischer, 2002):** When every suboptimal arm has strictly positive gap $\Delta_k = \mu^* - \mu_k > 0$, UCB stops pulling arm $k$ once $2 b_t(k) < \Delta_k$ (because on the good event, $\text{UCB}_t(k) \le \mu_k + 2 b_t(k) < \mu^* \le \text{UCB}_t(I^*)$). For UCB1 with bonus $\sqrt{\frac{2\ln t}{N_t(k)}}$, this yields an expected pull count $\mathbb{E}[n_T(k)] \le \frac{8 \ln T}{\Delta_k^2} + 1 + \frac{\pi^2}{3}$ and **logarithmic** gap-dependent regret:

$$\text{Regret}_T^{\text{UCB1}} \le \sum_{k : \Delta_k > 0} \left(\frac{8 \ln T}{\Delta_k} + \left(1 + \frac{\pi^2}{3}\right)\Delta_k\right) = O\!\left(\sum_{k : \Delta_k > 0} \frac{\ln T}{\Delta_k}\right)$$

Unlike ETC, UCB achieves **both** the near-optimal $\tilde{O}(\sqrt{KT})$ worst-case bound *and* the $O(\ln T)$ gap-dependent bound simultaneously—without knowing $\Delta_k$ or $T$ ahead of time!

### 2.10 Fundamental Lower Bounds & Literature Foundations

Could a cleverer bandit algorithm beat $O(\sqrt{KT})$ in the worst case or $O(\ln T)$ in the gap-dependent regime? No—two classical lower bounds prove that UCB is optimal up to constants and logarithmic factors (`L01`, slides 42–44):

1. **Theorem 3 (Minimax Lower Bound; Auer, Cesa-Bianchi, Freund, & Schapire, 2002):** For any bandit algorithm $\pi$ and any horizon $T \ge K \ge 2$, there exists a $[0, 1]$-reward bandit instance $\nu$ (constructed via Bernoulli arms with $\mu^* = \frac{1}{2} + \epsilon$ and suboptimal means $\frac{1}{2}$ where $\epsilon \asymp \sqrt{K/T}$, analyzed via Pinsker's inequality) such that:
   $$\sup_{\nu} \text{Regret}_T(\pi, \nu) = \Omega\!\left(\sqrt{KT}\right)$$
   Thus UCB's $O(\sqrt{KT \ln(KT)})$ matches the information-theoretic limit up to $\sqrt{\ln(KT)}$.

2. **Theorem 4 (Asymptotic Instance-Dependent Lower Bound; Lai & Robbins, 1985):** For any *consistent* (uniformly good) algorithm satisfying $\text{Regret}_T = o(T^\alpha)$ for all $\alpha > 0$ on every instance, and any instance with $\Delta_k > 0$:
   $$\liminf_{T \to \infty} \frac{\text{Regret}_T}{\ln T} \ge \sum_{k : \Delta_k > 0} \frac{\Delta_k}{\text{KL}(\nu_k \,\|\, \nu^*)}$$
   For Bernoulli rewards, Pinsker's inequality gives $\text{KL}(\nu_k \,\|\, \nu^*) \ge 2(\mu^* - \mu_k)^2 = 2\Delta_k^2$, confirming that UCB1's $O(\sum_{k:\Delta_k>0} \frac{\ln T}{\Delta_k})$ scaling is instance-optimal up to constant factors.

**Core References (`L01_bandits_regret.pdf`):**
- Hoeffding, W. (1963). *Probability inequalities for sums of bounded random variables*. JASA, 58(301), 13–30.
- Lai, T. L., & Robbins, H. (1985). *Asymptotically efficient adaptive allocation rules*. Advances in Applied Mathematics, 6(1), 4–22.
- Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002). *Finite-time analysis of the multiarmed bandit problem*. Machine Learning, 47(2–3), 235–256.
- Auer, P., Cesa-Bianchi, N., Freund, Y., & Schapire, R. E. (2002). *The nonstochastic multiarmed bandit problem*. SIAM J. Comput., 32(1), 48–77.
- Sun, W. *CS4789 UCB Note*: [UCB_note_new.pdf](https://wensun.github.io/CS4789_data/UCB_note_new.pdf) (referenced in `L01` slide 61).

---

## 3. Worked SO-101 Examples

### Example 1 — SO-101 Problem Formulation (Grasp Primitive Selection)

Suppose a physical `so101_follower` arm sits at a fixed tabletop packaging station. A delicate cylinder rests at known target coordinates $p_{\text{obj}} = (0.276, 0.000, 0.054)\text{ m}$ relative to the base. We have $K = 4$ candidate grasp primitives—each specifying target angles $q^{\text{cmd}} \in \mathbb{R}^6$ (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`) and a Feetech STS3215 torque limit fraction for Motor ID 6 (`gripper`):

| Arm $k$ | Primitive Name | `(wrist_flex, wrist_roll, gripper)` (rad) | Torque Limit (`gripper`) | Expected Behavior |
| :---: | :--- | :---: | :---: | :--- |
| $1$ | `pinch_light` | `(0.78, 0.00, 0.25)` | $35\%$ | Gentle pinch; slips often |
| $2$ | `pinch_firm` | `(0.78, 0.00, 0.14)` | $65\%$ | Reliable pinch; moderate load |
| $3$ | `side_roll` | `(0.65, 1.57, 0.18)` | $55\%$ | Sideways jaw alignment ($90^\circ$ roll) |
| $4$ | `power_crush` | `(0.80, 0.00, 0.04)` | $90\%$ | High stall load; risks squishing cup |

- **State:** Stateless ($|\mathcal{S}| = 1$); every trial resets to the same pre-grasp pose $q_{\text{pre}} = [0.0, 0.35, 0.75, 0.45, 0.0, 1.20]^\top\text{ rad}$.
- **Action Space:** $\mathcal{A} = \{1, 2, 3, 4\}$ (discrete choice of grasp primitive executed via `so101_forward_kinematics`-verified waypoints).
- **Reward $r_t \in [0, 1]$:** If the object drops ($0$), $r_t = 0$. If lifted cleanly ($1$), we subtract a normalized STS3215 servo load penalty $\alpha_{\text{load}} \cdot (\tau_{\text{load}} / 1000)$ so $r_t = \text{clip}(1 - \text{load\_pen} + \varepsilon_t,\, 0,\, 1)$.
- **Constraints:** Forward kinematics must satisfy $z_{\text{ee}} \ge 0.015\text{ m}$ (tabletop Z-floor) and $r_{\text{ee}} \le 0.46\text{ m}$, and STS3215 temperature must remain $T_{\text{servo}} \le 60^\circ\text{C}$.

### Example 2 — Step-by-Step Numerical Walkthrough (UCB over 6 Trials)

Let $K = 3$ primitives (`pinch_light`, `pinch_firm`, `side_roll`) with horizon $T = 100$ and $\delta = 0.05$. First compute the constant numerator inside the UCB bonus:

$$\ln\!\left(\frac{2KT}{\delta}\right) = \ln\!\left(\frac{2 \cdot 3 \cdot 100}{0.05}\right) = \ln(12000) \approx 9.3927$$

**Initialization ($t = 0, 1, 2$):** Pull each arm once in order:
- $t = 0$: Pull Arm 1 (`gripper = 0.25 rad`), observe partial-lift reward $r_0 = 0.45 \implies N_3(1)=1,\, \hat{\mu}_3(1)=0.4500$.
- $t = 1$: Pull Arm 2 (`gripper = 0.14 rad`), observe clean grasp $r_1 = 0.90 \implies N_3(2)=1,\, \hat{\mu}_3(2)=0.9000$.
- $t = 2$: Pull Arm 3 (`wrist_roll = 1.57 rad`), observe $r_2 = 0.85 \implies N_3(3)=1,\, \hat{\mu}_3(3)=0.8500$.

**Step $t = 3$:** Each arm has $N_3(k) = 1$, so every bonus is $b_3(k) = \sqrt{9.3927 / (2 \cdot 1)} = 2.1671$:
- $\text{UCB}_3(1) = 0.4500 + 2.1671 = 2.6171$
- $\text{UCB}_3(2) = 0.9000 + 2.1671 = \mathbf{3.0671}$ $\leftarrow$ **Pick $I_3 = 2$** (`pinch_firm`)
- $\text{UCB}_3(3) = 0.8500 + 2.1671 = 3.0171$

Suppose the cup slips on $t = 3$: $r_3 = 0.00$. Update Arm 2: $N_4(2) = 2$, $\hat{\mu}_4(2) = \frac{0.90 + 0.00}{2} = 0.4500$.

**Step $t = 4$:** Arm 2's bonus shrinks to $b_4(2) = \sqrt{9.3927 / (2 \cdot 2)} = 1.5324$, while Arms 1 and 3 remain at $2.1671$:
- $\text{UCB}_4(1) = 0.4500 + 2.1671 = 2.6171$
- $\text{UCB}_4(2) = 0.4500 + 1.5324 = 1.9824$
- $\text{UCB}_4(3) = 0.8500 + 2.1671 = \mathbf{3.0171}$ $\leftarrow$ **Pick $I_4 = 3$** (`side_roll`)

Suppose $r_4 = 0.88$. Update Arm 3: $N_5(3) = 2$, $\hat{\mu}_5(3) = \frac{0.85 + 0.88}{2} = 0.8650$.

**Step $t = 5$:** Now $b_5(3) = 1.5324$, while Arm 1 still has only $N_5(1) = 1$ ($b_5(1) = 2.1671$):
- $\text{UCB}_5(1) = 0.4500 + 2.1671 = \mathbf{2.6171}$ $\leftarrow$ **Pick $I_5 = 1$** (`pinch_light`)
- $\text{UCB}_5(2) = 0.4500 + 1.5324 = 1.9824$
- $\text{UCB}_5(3) = 0.8650 + 1.5324 = 2.3974$

Observe OFU in action: even though $\hat{\mu}_5(3) = 0.8650 > \hat{\mu}_5(1) = 0.4500$, UCB selects Arm 1 at $t = 5$ because $N_5(1) = 1$ leaves high uncertainty about its true mean!

### Example 3 — Runnable Python Implementation (Greedy vs. ETC vs. UCB on SO-101)

This self-contained NumPy script uses the exact SO-101 joint order, link lengths, and tabletop safety checks from `SO101SimEnv` (`so101-guide.md`) to benchmark Greedy, ETC, and UCB across $T = 3000$ grasp trials.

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


def so101_forward_kinematics(q: np.ndarray) -> np.ndarray:
    """Compute 3D end-effector position (x, y, z) in meters from joint angles q (6,)."""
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


# K = 4 grasp primitives: [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]
PRIMITIVES = [
    {"name": "pinch_light", "q_cmd": np.array([0.0, 0.72, 1.10, 0.78, 0.00, 0.25]), "p_grasp": 0.48, "load_pen": 0.05},
    {"name": "pinch_firm",  "q_cmd": np.array([0.0, 0.72, 1.10, 0.78, 0.00, 0.14]), "p_grasp": 0.84, "load_pen": 0.10},
    {"name": "side_roll",   "q_cmd": np.array([0.0, 0.75, 1.05, 0.65, 1.57, 0.18]), "p_grasp": 0.67, "load_pen": 0.08},
    {"name": "power_crush", "q_cmd": np.array([0.0, 0.70, 1.14, 0.80, 0.00, 0.04]), "p_grasp": 0.78, "load_pen": 0.26},
]

for p in PRIMITIVES:
    ee = so101_forward_kinematics(p["q_cmd"])
    assert ee[2] >= 0.015, f"{p['name']} violates SO-101 table Z-floor!"

TRUE_MEANS = np.array([p["p_grasp"] * (1.0 - p["load_pen"]) for p in PRIMITIVES])
MU_STAR = float(TRUE_MEANS.max())
K = len(PRIMITIVES)


def pull_grasp_arm(arm: int, rng: np.random.Generator) -> float:
    p = PRIMITIVES[arm]
    if rng.random() >= p["p_grasp"]:
        return 0.0  # object slipped out of gripper jaws
    return float(np.clip(1.0 - p["load_pen"] + rng.normal(0.0, 0.03), 0.0, 1.0))


def simulate_greedy(T: int, rng: np.random.Generator) -> float:
    first = np.array([pull_grasp_arm(k, rng) for k in range(K)])
    committed = int(np.argmax(first))
    regret = sum(MU_STAR - TRUE_MEANS[k] for k in range(K))
    for _ in range(K, T):
        _ = pull_grasp_arm(committed, rng)
        regret += MU_STAR - TRUE_MEANS[committed]
    return regret


def simulate_etc(T: int, N: int, rng: np.random.Generator) -> float:
    counts, means = np.zeros(K, dtype=int), np.zeros(K)
    regret, explore_steps, committed = 0.0, min(N * K, T), 0
    for t in range(T):
        arm = t % K if t < explore_steps else committed
        r = pull_grasp_arm(arm, rng)
        counts[arm] += 1
        means[arm] += (r - means[arm]) / counts[arm]
        if t == explore_steps - 1:
            committed = int(np.argmax(means))
        regret += MU_STAR - TRUE_MEANS[arm]
    return regret


def simulate_ucb(T: int, delta: float, rng: np.random.Generator) -> tuple[float, np.ndarray]:
    counts, means = np.zeros(K, dtype=int), np.zeros(K)
    regret = 0.0
    for t in range(T):
        if t < K:
            arm = t
        else:
            bonus = np.sqrt(np.log(2.0 * K * T / delta) / (2.0 * counts))
            arm = int(np.argmax(means + bonus))
        r = pull_grasp_arm(arm, rng)
        counts[arm] += 1
        means[arm] += (r - means[arm]) / counts[arm]
        regret += MU_STAR - TRUE_MEANS[arm]
    return regret, counts


if __name__ == "__main__":
    T, delta, n_seeds = 3000, 0.05, 50
    N_etc = int(np.ceil(((T / K) ** (2 / 3)) * (0.5 * np.log(2 * K / delta)) ** (1 / 3)))
    g_reg = np.mean([simulate_greedy(T, np.random.default_rng(s)) for s in range(n_seeds)])
    e_reg = np.mean([simulate_etc(T, N_etc, np.random.default_rng(s)) for s in range(n_seeds)])
    u_runs = [simulate_ucb(T, delta, np.random.default_rng(s)) for s in range(n_seeds)]
    u_reg = np.mean([v[0] for v in u_runs])
    avg_pulls = np.mean([v[1] for v in u_runs], axis=0)

    print(f"True means: {np.round(TRUE_MEANS, 4)} (best: {PRIMITIVES[int(np.argmax(TRUE_MEANS))]['name']})")
    print(f"T={T}, N_etc={N_etc} -> Greedy={g_reg:.1f}, ETC={e_reg:.1f}, UCB={u_reg:.1f}")
    print(f"UCB mean pulls per arm: {np.round(avg_pulls, 1)}")
```

Running this script produces:
- `Greedy = 472.2` cumulative regret (single-sample locks onto suboptimal `pinch_light` or `power_crush` on unlucky seeds).
- `ETC = 69.9` cumulative regret ($N_{\text{etc}} = 113$ pulls per arm spends $452$ fixed exploration trials before committing).
- `UCB = 61.9` cumulative regret, allocating $2645.5$ of $3000$ pulls ($88.2\%$) to optimal `pinch_firm` while pruning `pinch_light` down to just $46.8$ pulls.

### Example 4 — Algorithm Comparison & Real-World LeRobot Case (ETC vs. UCB)

| Property | Explore & Commit (ETC) | Upper Confidence Bound (UCB) | SO-101 Practical Implication |
| :--- | :--- | :--- | :--- |
| **Regret Scaling** | $O(K^{1/3} T^{2/3} (\ln(K/\delta))^{1/3})$ | $O(\sqrt{K T \ln(KT/\delta)})$ | UCB dominates for long production runs ($T \gg 1000$). |
| **Horizon $T$ Needed?** | Yes, to set $N^*$ | Optional (UCB1 uses $\sqrt{2\ln t / N_t(k)}$) | UCB runs open-ended on a live cell without pre-committing $T$. |
| **Bad Arm Pruning** | Pulls worst arm full $N$ times | Stops pulling bad arms early | Saves physical wear on `power_crush` / `gripper` gears. |
| **Parallel / Batched** | Trivial (all exploration upfront) | Sequential (updates every trial) | ETC suits offline data collection with `lerobot-record`. |

**Bridging to Physical `so101_follower` & `gym_hil`:** On real hardware, you can wrap each primitive as a short scripted trajectory executed at $20\text{ Hz}$ over the USB-to-Serial BusLinker, reading `observation.state` (Motor IDs 1–6 positions) and `present_load` / `present_temperature` from Motor ID 6 (`gripper`). In `gym_hil`, the exact same UCB loop can select among $K$ pre-trained ACT/Diffusion checkpoints or gripper stiffness presets before handing control to continuous **HIL-SERL** fine-tuning.

### Example 5 — Numerical Budget Sizing: ETC vs. UCB1 on 12V STS3215 Grasp Primitives

Suppose an SO-101 cell runs at $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$/step), where each grasp-and-lift trial executes a $40$-step trajectory ($2.0\text{ s}$/trial) over an automated shift of $T = 10{,}000$ trials ($400{,}000$ control steps). We test $K = 4$ primitives whose 12V Feetech STS3215 Motor ID 6 (`gripper`) loads $\tau_{\text{load}} \in [0, 1000]$ yield reward $r = \text{success} \cdot (1 - 0.35 \cdot \tau_{\text{load}} / 1000)$:

| Arm $k$ | Primitive | `gripper` (rad) | Success Prob $p_k$ | STS3215 Load $\tau_{\text{load}}$ | Conditional Reward $r_{\text{succ}}$ | True Mean $\mu_k$ | Gap $\Delta_k = \mu^* - \mu_k$ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $1$ | `pinch_light` | $0.28\text{ rad}$ | $0.50$ | $140 / 1000$ | $1 - 0.35(0.14) = 0.9510$ | $0.47550$ | $0.34146$ |
| $2$ | `pinch_firm` | $0.15\text{ rad}$ | $0.92$ | $320 / 1000$ | $1 - 0.35(0.32) = 0.8880$ | $\mathbf{0.81696}$ | $0.00000$ |
| $3$ | `side_roll` | $0.18\text{ rad}$ | $0.72$ | $260 / 1000$ | $1 - 0.35(0.26) = 0.9090$ | $0.65448$ | $0.16248$ |
| $4$ | `power_crush` | $0.05\text{ rad}$ | $0.85$ | $780 / 1000$ | $1 - 0.35(0.78) = 0.7270$ | $0.61795$ | $0.19901$ |

1. **ETC Optimal Exploration Count ($\delta = 0.05$):**
   $$\ln\!\left(\frac{2K}{\delta}\right) = \ln\!\left(\frac{8}{0.05}\right) = \ln(160) \approx 5.075174$$
   $$N^* = \left(\frac{10000}{4}\right)^{2/3} \left(\frac{5.075174}{2}\right)^{1/3} = (2500)^{2/3} (2.537587)^{1/3} \approx 184.2016 \times 1.363977 \approx 251.25 \implies N_{\text{etc}} = 252$$
   Total exploration trials are $N_{\text{etc}} K = 252 \times 4 = 1008$ trials ($40{,}320$ steps at $20\text{ Hz}$), forcing `power_crush` to stall at $\tau_{\text{load}} = 780$ for $252$ full trials ($504\text{ s}$).
2. **ETC Confidence Width & Worst-Case Bound:**
   $$\epsilon_{252} = \sqrt{\frac{5.075174}{2 \cdot 252}} \approx 0.100348, \qquad 2\epsilon_{252} \approx 0.200697$$
   Notice $2\epsilon_{252} = 0.2007 > \Delta_3 = 0.16248$, so the worst-case $95\%$ guarantee still permits committing to `side_roll`! Summing worst-case exploration regret $N_{\text{etc}}(K-1) = 756$ (exact: $252(0.34146 + 0.16248 + 0.19901) = 177.14$), worst-case exploitation regret $(10000 - 1008)(0.200697) = 1804.66$, and failure term $\delta T = 500$ gives an ETC worst-case upper bound of $756 + 1804.66 + 500 = \mathbf{3060.66}$.
3. **UCB Worst-Case vs. UCB1 Gap-Dependent Bound ($\ln 10000 \approx 9.21034$):**
   - **UCB Hoeffding worst-case bound** ($\delta = 1/T = 10^{-4}$):
     $$K + 2\sqrt{2KT \ln(2KT^2)} + 1 = 4 + 2\sqrt{80{,}000 \ln(8 \times 10^8)} + 1 \approx \mathbf{2566.26}$$
   - **UCB1 gap-dependent pull ceiling** $\mathbb{E}[n_T(k)] \le \frac{8\ln T}{\Delta_k^2} + 1 + \frac{\pi^2}{3}$ (with $1 + \frac{\pi^2}{3} \approx 4.2899$):
     - `pinch_light`: $\frac{8(9.21034)}{0.34146^2} + 4.2899 = 631.95 + 4.29 = 636.24$ pulls $\implies 636.24 \times 0.34146 = 217.25$ regret.
     - `side_roll`: $\frac{8(9.21034)}{0.16248^2} + 4.2899 = 2791.04 + 4.29 = 2795.33$ pulls $\implies 2795.33 \times 0.16248 = 454.18$ regret.
     - `power_crush`: $\frac{8(9.21034)}{0.19901^2} + 4.2899 = 1860.44 + 4.29 = 1864.73$ pulls $\implies 1864.73 \times 0.19901 = 371.10$ regret.
     Total UCB1 gap-dependent upper bound is $217.25 + 454.18 + 371.10 = \mathbf{1042.54}$—nearly $3\times$ tighter than ETC's $3060.66$!

### Example 6 — Exact 5-Step Hand Trace of Horizon-Free UCB1 with Scaled 12V Load & 20 Hz Settle Telemetry

Real SO-101 telemetry is not natively in $[0, 1]$. Suppose $K = 3$ primitives (`pinch_light`, `pinch_firm`, `side_roll`, with true means $\mu = [0.5800,\, 0.8200,\, 0.7000]$, so $\mu^* = 0.8200$) produce a composite reward combining grasp success $s_t \in \{0, 1\}$, 12V STS3215 load $\tau_{\text{load}} \in [100, 800]$, and $20\text{ Hz}$ grasp-settle duration $m_t \in [10, 40]$ steps ($0.5\text{ s}$–$2.0\text{ s}$), linearly normalized into $[0, 1]$:

$$r_t = 0.6\, s_t + 0.2 \left(1 - \frac{\tau_{\text{load}} - 100}{700}\right) + 0.2 \left(1 - \frac{m_t - 10}{30}\right) \in [0, 1]$$

We run horizon-free **UCB1**, picking $I_t = \arg\max_k \left[\hat{\mu}_t(k) + \sqrt{\frac{2\ln t}{N_t(k)}}\right]$ for $t \ge K$:

- **Initialization ($t = 0, 1, 2$):**
  - $t = 0$ (Arm 1, `gripper = 0.28 rad`): $s_0=1$, $\tau_{\text{load}}=170$, $m_0=16$ ($0.80\text{ s}$) $\implies r_0 = 0.6 + 0.2(0.90) + 0.2(0.80) = 0.9400$.
  - $t = 1$ (Arm 2, `gripper = 0.15 rad`): $s_1=1$, $\tau_{\text{load}}=310$, $m_1=13$ ($0.65\text{ s}$) $\implies r_1 = 0.6 + 0.2(0.70) + 0.2(0.90) = 0.9200$.
  - $t = 2$ (Arm 3, `wrist_roll = 1.57 rad`): $s_2=1$, $\tau_{\text{load}}=240$, $m_2=22$ ($1.10\text{ s}$) $\implies r_2 = 0.6 + 0.2(0.80) + 0.2(0.60) = 0.8800$.
  Initial counts $N_3 = [1, 1, 1]$, means $\hat{\mu}_3 = [0.9400, 0.9200, 0.8800]$, cumulative regret $\Delta_1 + \Delta_2 + \Delta_3 = 0.2400 + 0.0000 + 0.1200 = 0.3600$.

- **Step $t = 3$:** Bonus $\sqrt{2\ln 3 / 1} = \sqrt{2.19722 / 1} = 1.4823$ for all arms:
  - $\text{UCB1}_3 = [0.9400 + 1.4823,\; 0.9200 + 1.4823,\; 0.8800 + 1.4823] = [\mathbf{2.4223},\; 2.4023,\; 2.3623] \implies I_3 = 1$.
  - Arm 1 slips ($s_3=0, \tau_{\text{load}}=520, m_3=34$): $r_3 = 0 + 0.2(0.40) + 0.2(0.20) = 0.1200$.
  - Update: $N_4 = [2, 1, 1]$, $\hat{\mu}_4(1) = \frac{0.9400 + 0.1200}{2} = 0.5300$, cumulative regret $= 0.3600 + 0.2400 = 0.6000$.

- **Step $t = 4$:** Bonuses $b_4(1) = \sqrt{2\ln 4 / 2} = 1.1774$, $b_4(2) = b_4(3) = \sqrt{2\ln 4 / 1} = 1.6651$:
  - $\text{UCB1}_4 = [0.5300 + 1.1774,\; 0.9200 + 1.6651,\; 0.8800 + 1.6651] = [1.7074,\; \mathbf{2.5851},\; 2.5451] \implies I_4 = 2$.
  - Arm 2 succeeds ($s_4=1, \tau_{\text{load}}=240, m_4=19$): $r_4 = 0.6 + 0.2(0.80) + 0.2(0.70) = 0.9000$.
  - Update: $N_5 = [2, 2, 1]$, $\hat{\mu}_5(2) = \frac{0.9200 + 0.9000}{2} = 0.9100$, cumulative regret $= 0.6000$.

- **Step $t = 5$:** Bonuses $b_5(1) = b_5(2) = \sqrt{2\ln 5 / 2} = 1.2686$, $b_5(3) = \sqrt{2\ln 5 / 1} = 1.7941$:
  - $\text{UCB1}_5 = [0.5300 + 1.2686,\; 0.9100 + 1.2686,\; 0.8800 + 1.7941] = [1.7986,\; 2.1786,\; \mathbf{2.6741}] \implies I_5 = 3$.
  - Arm 3 succeeds ($s_5=1, \tau_{\text{load}}=310, m_5=13$): $r_5 = 0.6 + 0.2(0.70) + 0.2(0.90) = 0.9200$.
  - Update: $N_6 = [2, 2, 2]$, $\hat{\mu}_6(3) = \frac{0.8800 + 0.9200}{2} = 0.9000$, cumulative regret $= 0.6000 + 0.1200 = 0.7200$.

- **Step $t = 6$:** All counts equal $2$, so $b_6(k) = \sqrt{2\ln 6 / 2} = 1.3386$:
  - $\text{UCB1}_6 = [0.5300 + 1.3386,\; 0.9100 + 1.3386,\; 0.9000 + 1.3386] = [1.8686,\; \mathbf{2.2486},\; 2.2386] \implies I_6 = 2$.
  - Arm 2 succeeds ($s_6=1, \tau_{\text{load}}=380, m_6=16$): $r_6 = 0.6 + 0.2(0.60) + 0.2(0.80) = 0.8800$.
  - Update: $N_7 = [2, 3, 2]$, $\hat{\mu}_7(2) = \frac{2(0.9100) + 0.8800}{3} = 0.9000$, cumulative regret $= 0.7200$.

- **Step $t = 7$:** Now $\hat{\mu}_7(2) = \hat{\mu}_7(3) = 0.9000$, yet $b_7(1)=b_7(3)=\sqrt{2\ln 7 / 2} = 1.3950$ while $b_7(2)=\sqrt{2\ln 7 / 3} = 1.1390$:
  - $\text{UCB1}_7 = [0.5300 + 1.3950,\; 0.9000 + 1.1390,\; 0.9000 + 1.3950] = [1.9250,\; 2.0390,\; \mathbf{2.2950}] \implies I_7 = 3$.
  - Arm 3 slips ($s_7=0, \tau_{\text{load}}=450, m_7=28$): $r_7 = 0 + 0.2(0.50) + 0.2(0.40) = 0.1800$.
  - Update: $N_8 = [2, 3, 3]$, $\hat{\mu}_8(3) = \frac{2(0.9000) + 0.1800}{3} = 0.6600$, cumulative regret $= 0.7200 + 0.1200 = \mathbf{0.8400}$.

Notice how UCB1 used the tie-breaking optimism bonus at $t=7$ to re-verify Arm 3, caught a slip, and dropped $\hat{\mu}_8(3)$ from $0.9000$ to $0.6600$—setting up Arm 2 (`pinch_firm`) to dominate from $t = 8$ onward.

### Example 7 — Runnable PyTorch Implementation (Empirical-Mean, UCB1, & Gradient Bandit on SO-101)

This self-contained PyTorch script implements differentiable SO-101 forward kinematics using the exact `so101_follower` joint order (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`) and benchmarks **Empirical-Mean (Greedy)**, **UCB1** (both tight Hoeffding $c = \sqrt{1/2}$ and Auer $c = \sqrt{2}$), and an autograd **Gradient Bandit** (softmax preferences trained with `torch.optim.SGD` and a running average reward baseline) over $K = 4$ `gripper` presets:

```python
import math
import torch

JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]
LINK_LENGTHS = {
    "base_height": 0.115, "upper_arm": 0.116,
    "forearm": 0.135, "wrist_to_tip": 0.134,
}


def so101_forward_kinematics_torch(q: torch.Tensor) -> torch.Tensor:
    """Differentiable SO-101 FK: q (..., 6) -> ee_xyz (..., 3) in meters."""
    pan, lift, elbow, wrist_f = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    t1, t2, t3 = lift, lift + elbow, lift + elbow + wrist_f
    r = (LINK_LENGTHS["upper_arm"] * torch.sin(t1)
         + LINK_LENGTHS["forearm"] * torch.sin(t2)
         + LINK_LENGTHS["wrist_to_tip"] * torch.sin(t3))
    z = (LINK_LENGTHS["base_height"]
         + LINK_LENGTHS["upper_arm"] * torch.cos(t1)
         + LINK_LENGTHS["forearm"] * torch.cos(t2)
         + LINK_LENGTHS["wrist_to_tip"] * torch.cos(t3))
    return torch.stack([r * torch.cos(pan), r * torch.sin(pan), z], dim=-1)


# [shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper] (rad)
Q_PRESETS = torch.tensor([
    [0.00, 0.72, 1.10, 0.78, 0.00, 0.28],  # pinch_light
    [0.00, 0.72, 1.10, 0.78, 0.00, 0.15],  # pinch_firm
    [0.00, 0.75, 1.05, 0.65, 1.57, 0.18],  # side_roll
    [0.00, 0.70, 1.14, 0.80, 0.00, 0.05],  # power_crush
], dtype=torch.float32)
PRESET_NAMES = ["pinch_light", "pinch_firm", "side_roll", "power_crush"]
P_GRASP = torch.tensor([0.52, 0.82, 0.70, 0.78], dtype=torch.float32)
LOAD_NORM = torch.tensor([0.14, 0.28, 0.24, 0.76], dtype=torch.float32)  # 12V STS3215 load / 1000
ALPHA_LOAD = 0.35

ee_pos = so101_forward_kinematics_torch(Q_PRESETS)
assert torch.all(ee_pos[:, 2] >= 0.015), "SO-101 tabletop Z-floor violated!"
assert torch.all(torch.linalg.norm(ee_pos[:, :2], dim=-1) <= 0.46), "SO-101 reach bound exceeded!"

TRUE_MEANS = P_GRASP * (1.0 - ALPHA_LOAD * LOAD_NORM)
MU_STAR = float(TRUE_MEANS.max().item())
K = len(PRESET_NAMES)


def pull_preset(arm: int, gen: torch.Generator) -> float:
    if torch.rand((), generator=gen).item() >= float(P_GRASP[arm].item()):
        return 0.0
    noise = torch.randn((), generator=gen).item() * 0.025
    base = 1.0 - ALPHA_LOAD * float(LOAD_NORM[arm].item())
    return float(max(0.0, min(1.0, base + noise)))


def run_empirical_mean(T: int, gen: torch.Generator) -> tuple[float, torch.Tensor]:
    counts = torch.zeros(K, dtype=torch.long)
    means = torch.zeros(K, dtype=torch.float32)
    regret = 0.0
    for t in range(T):
        arm = t if t < K else int(torch.argmax(means).item())
        r = pull_preset(arm, gen)
        counts[arm] += 1
        means[arm] += (r - means[arm]) / counts[arm].float()
        regret += MU_STAR - float(TRUE_MEANS[arm].item())
    return regret, counts


def run_ucb1(T: int, gen: torch.Generator, c: float = math.sqrt(0.5)) -> tuple[float, torch.Tensor]:
    counts = torch.zeros(K, dtype=torch.long)
    means = torch.zeros(K, dtype=torch.float32)
    regret = 0.0
    for t in range(T):
        if t < K:
            arm = t
        else:
            bonus = c * torch.sqrt(math.log(t) / counts.float())
            arm = int(torch.argmax(means + bonus).item())
        r = pull_preset(arm, gen)
        counts[arm] += 1
        means[arm] += (r - means[arm]) / counts[arm].float()
        regret += MU_STAR - float(TRUE_MEANS[arm].item())
    return regret, counts


def run_gradient_bandit(T: int, gen: torch.Generator, lr: float = 0.20) -> tuple[float, torch.Tensor]:
    prefs = torch.nn.Parameter(torch.zeros(K, dtype=torch.float32))
    opt = torch.optim.SGD([prefs], lr=lr)
    counts = torch.zeros(K, dtype=torch.long)
    avg_reward = 0.0
    regret = 0.0
    for t in range(T):
        log_probs = torch.log_softmax(prefs, dim=0)
        arm = int(torch.multinomial(log_probs.detach().exp(), num_samples=1, generator=gen).item())
        r = pull_preset(arm, gen)
        counts[arm] += 1
        avg_reward += (r - avg_reward) / (t + 1)

        opt.zero_grad()
        loss = -(r - avg_reward) * log_probs[arm]
        loss.backward()
        opt.step()

        regret += MU_STAR - float(TRUE_MEANS[arm].item())
    return regret, counts


if __name__ == "__main__":
    T_sim, n_seeds = 2500, 30
    emp_res = [run_empirical_mean(T_sim, torch.Generator().manual_seed(s)) for s in range(n_seeds)]
    ucb_tight = [run_ucb1(T_sim, torch.Generator().manual_seed(s), c=math.sqrt(0.5)) for s in range(n_seeds)]
    ucb_std = [run_ucb1(T_sim, torch.Generator().manual_seed(s), c=math.sqrt(2.0)) for s in range(n_seeds)]
    grad_res = [run_gradient_bandit(T_sim, torch.Generator().manual_seed(s)) for s in range(n_seeds)]

    print(f"True means: {[round(x, 4) for x in TRUE_MEANS.tolist()]} (best: {PRESET_NAMES[int(torch.argmax(TRUE_MEANS))]})")
    for label, res in [
        ("Empirical-Mean (Greedy)", emp_res),
        ("UCB1 (Hoeffding c=sqrt(1/2))", ucb_tight),
        ("UCB1 (Auer c=sqrt(2))", ucb_std),
        ("Gradient Bandit (SGD)", grad_res),
    ]:
        avg_reg = sum(x[0] for x in res) / n_seeds
        avg_pulls = [round(v, 1) for v in torch.stack([x[1] for x in res]).float().mean(0).tolist()]
        print(f"{label:28s}: regret={avg_reg:6.1f}, pulls={avg_pulls}")
```

Running this PyTorch benchmark across $30$ seeds ($T = 2500$ trials) produces:
- `Empirical-Mean (Greedy)`: **`118.4`** regret (`[3.8, 1479.1, 764.2, 252.9]` pulls — frequently commits prematurely to suboptimal `side_roll` or `power_crush`).
- `UCB1 (Auer c=sqrt(2))`: **`109.9`** regret (`[126.7, 1732.8, 410.5, 230.0]` pulls — conservative bonus keeps testing inferior arms longer at moderate horizons).
- `UCB1 (Hoeffding c=sqrt(1/2))`: **`45.0`** regret (`[41.6, 2169.3, 197.3, 91.8]` pulls — allocates $86.8\%$ of trials to optimal `pinch_firm`).
- `Gradient Bandit (SGD)`: **`33.7`** regret (`[49.1, 2277.0, 108.3, 65.6]` pulls — smoothly shifts softmax logits onto `pinch_firm` via baseline-subtracted policy gradients).

---

## 4. SO-101 Hardware Safety & Practical Tips

- **Cap `gripper` closing target & torque before running UCB:** A bad arm with a very small `gripper` angle (`0.04 rad`) and high torque limit will repeatedly stall against hard objects during exploration. Clamp `gripper` to the object's safe minimum diameter and enforce `torque_limit <= 0.75` of the 12V STS3215 stall rating ($30\text{ kg}\cdot\text{cm}$).
- **Monitor STS3215 thermal & load telemetry after every pull:** During back-to-back UCB trials, poll Motor ID 6 (`gripper`) and ID 2 (`shoulder_lift`, which carries the arm's weight) for `present_temperature` and `present_load`. Pause the bandit loop if $T_{\text{servo}} > 60^\circ\text{C}$ or sustained load $> 80\%$.
- **Enforce workspace Z-floor on every primitive:** Before adding a candidate primitive to $\{1, \dots, K\}$, verify `so101_forward_kinematics(q_cmd)[2] >= 0.015` m and reach $r_{\text{ee}} \le 0.46\text{ m}$ so exploratory pulls never drive the jaw into the tabletop.
- **Keep an E-stop on the 12V follower bus:** Early exploration pulls untested combinations of `wrist_flex`, `wrist_roll`, and `gripper`—always keep a hardware switch on the 12V power rail.

---

## 5. Hands-On Exercises

1. **Greedy Failure Probability:** Suppose an SO-101 arm chooses between two primitives: `pinch_firm` (Bernoulli reward with $\mu_1 = 0.75$) and `pinch_light` ($\mu_2 = 0.45$). Using the Greedy algorithm (1 pull each, then commit), compute the exact probability that Greedy commits permanently to `pinch_light`, and compute its expected regret at $T = 1000$.
   <details><summary>Solution</summary>

   Greedy commits to `pinch_light` whenever `pinch_firm` returns $0$ (prob. $1 - 0.75 = 0.25$) **and** `pinch_light` returns $1$ (prob. $0.45$). Because pulls are independent:
   $$P(\text{commit to arm } 2) = 0.25 \times 0.45 = 0.1125\;(11.25\%)$$
   On the first two pulls ($t=0,1$), arm 1 incurs $0$ regret and arm 2 incurs $\Delta_2 = 0.75 - 0.45 = 0.30$. Over the remaining $998$ rounds, Greedy incurs $\Delta_2 = 0.30$ with probability $0.1125$ (ignoring ties when both give $0$ or $1$, or breaking ties 50/50—note that if ties break uniformly at random, tie probability is $0.75\cdot 0.45 + 0.25\cdot 0.55 = 0.475$, adding $\frac{1}{2}(0.475) = 0.2375$!). Specifically, with fair tie-breaking, $P(\text{commit to } 2) = 0.1125 + 0.2375 = 0.35$, giving $\text{Regret}_{1000} = 0.30 + 998 \cdot 0.35 \cdot 0.30 = 105.09$. (Without tie-induced bad commits, strict $(0,1)$ inversion alone already yields $0.30 + 998 \cdot 0.1125 \cdot 0.30 = 33.98$, still linear in $T$!)
   </details>

2. **Sizing Hoeffding Confidence & ETC Budget:** You want to evaluate $K = 5$ `gripper` primitives with Explore & Commit over $T = 2500$ trials at confidence $1 - \delta = 0.99$ ($\delta = 0.01$).
   - (a) Compute the optimal exploration count $N^*$ using the Hoeffding-optimized ETC formula.
   - (b) With that $N^*$, what is the $99\%$-confidence half-width $\epsilon_{N^*}$ on every arm's empirical mean?
   <details><summary>Solution</summary>

   - (a) $\ln(2K/\delta) = \ln(10 / 0.01) = \ln(1000) \approx 6.9078$. Plugging into $N^* = (T/K)^{2/3} (\ln(2K/\delta)/2)^{1/3}$:
     $$N^* = (500)^{2/3} \cdot (3.4539)^{1/3} \approx 62.996 \times 1.5116 \approx 95.2 \implies N^* = 95\text{ pulls/arm}$$
     (Total exploration rounds $NK = 475$ out of $2500$.)
   - (b) $\epsilon_{95} = \sqrt{\frac{\ln(1000)}{2 \cdot 95}} = \sqrt{\frac{6.9078}{190}} \approx 0.1907$. So with $99\%$ probability, every empirical mean is within $\pm 0.1907$ of its true mean.
   </details>

3. **Hand-Tracing One UCB Step:** Continuing Example 2 right after $t = 5$ (where Arm 1 returned $r_5 = 0.10$), we have $N_6 = [2, 2, 2]$ and $\hat{\mu}_6 = [0.2750, 0.4500, 0.8650]$ with $\ln(2KT/\delta) = 9.3927$. Which arm does UCB select at $t = 6$?
   <details><summary>Solution</summary>

   Since all three arms now have $N_6(k) = 2$, each receives the same bonus $b_6(k) = \sqrt{9.3927 / (2 \cdot 2)} = 1.5324$:
   - $\text{UCB}_6(1) = 0.2750 + 1.5324 = 1.8074$
   - $\text{UCB}_6(2) = 0.4500 + 1.5324 = 1.9824$
   - $\text{UCB}_6(3) = 0.8650 + 1.5324 = \mathbf{2.3974}$
   UCB selects **Arm 3 (`side_roll`)** because uncertainty bonuses are tied and Arm 3 has the highest empirical mean.
   </details>

4. **Modifying the SO-101 Bandit Script (Anytime UCB1):** Modify `simulate_ucb` in Example 3 to replace the horizon-dependent bonus $\sqrt{\frac{\ln(2KT/\delta)}{2N_t(k)}}$ with the horizon-free UCB1 bonus $\sqrt{\frac{2 \ln t}{N_t(k)}}$ (and also test $\sqrt{\frac{\ln t}{2 N_t(k)}}$). Compare cumulative regret at $T = 3000$ and explain why tighter Hoeffding constants change empirical regret while preserving $O(\sqrt{KT\ln T})$ scaling.
   <details><summary>Solution</summary>

   Replace the `bonus` line inside `simulate_ucb` with:
   ```python
   bonus = np.sqrt(np.log(t + 1) / (2.0 * counts))  # or 2.0 * np.log(t + 1) / counts
   ```
   A smaller numerator inside the square root shrinks the confidence width $b_t(k)$, causing UCB to stop re-checking clearly inferior arms (`pinch_light`, `power_crush`) sooner at finite horizons like $T = 3000$, lowering empirical regret while maintaining $O(\sqrt{K T \ln T})$ asymptotic scaling (provided the constant remains large enough to prevent premature under-exploration on hard instances with tiny gaps $\Delta_k$).
   </details>

---

## 6. Key Takeaways

- **Stateless Exploration Core:** A Multi-Armed Bandit models repeated selection among $K$ actions (`gripper` presets) under stochastic, partial feedback ($r_t \in [0, 1]$) with no state transitions.
- **Greedy Fails Linearly:** Committing after $1$ pull per arm fails with constant probability whenever a bad arm gets lucky early, incurring $\Omega(T)$ regret.
- **Explore & Commit (ETC):** Using Hoeffding's inequality and a union bound across $K$ arms yields an $O(K^{1/3} T^{2/3} (\ln(K/\delta))^{1/3})$ regret guarantee when $N$ is tuned as $O((T/K)^{2/3})$, though it wastes $N$ pulls on bad arms.
- **Optimism in the Face of Uncertainty (UCB):** Adding an uncertainty bonus $b_t(k) \propto 1/\sqrt{N_t(k)}$ to $\hat{\mu}_t(k)$ automatically balances exploring under-sampled arms and exploiting proven winners, achieving near-optimal $O(\sqrt{KT \ln(KT)})$ regret.
- **Next Step:** Real SO-101 tasks depend on *context*—object width, material, and target coordinates from cameras or encoders. In **Module 02**, we introduce **Contextual & Bayesian Bandits** (LinUCB & Thompson Sampling).

---

[← Previous: SO-101 Guide](../so101-guide.md) · [Course Home](../index.md) · [Next: Module 02 →](02-contextual-bayesian-bandits.md)
