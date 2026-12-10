[Course Home](../index.md) · [SO-101 Guide](../so101-guide.md) · [← Previous: Module 14](14-reinforce-actor-critic.md) · [Next: Module 16 →](16-imitation-irl.md)

# Module 15: Trust Regions, PPO, TD3 & Soft Actor-Critic (SAC)

> **Source Lecture:** `L15_trust_region_ppo.pdf` · **Signature SO-101 Task:** Continuous 6-DOF manipulation with PPO & SAC (the exact backbone of LeRobot HIL-SERL)

> **Interactive Lab:** [Launch Notebook (15_trust_region_ppo.ipynb)](../notebooks/15_trust_region_ppo.ipynb ':ignore')

---

## Learning Objectives

By the end of this module, you will be able to:
1. Explain why unconstrained policy-iteration and vanilla policy-gradient steps cause catastrophic performance collapse via state-distribution shift, and how **Conservative Policy Iteration (CPI)** and **KL trust regions** prevent it.
2. Derive the **Natural Policy Gradient (NPG)** step $F^{-1}g$ from a first-order objective and second-order KL Fisher approximation, and understand **TRPO backtracking line search**.
3. Formulate **Proximal Policy Optimization (PPO)** with its clipped surrogate objective $L^{\text{CLIP}}$ and compute **Generalized Advantage Estimation (GAE)** across the bias-variance $\lambda$ spectrum.
4. Contrast on-policy trust-region methods with off-policy continuous actor-critics—deriving **DPG**, **DDPG**, and the three stability fixes in **TD3** (clipped double-Q, target policy smoothing, delayed actor updates).
5. Derive the **Maximum-Entropy RL** objective and **Soft Actor-Critic (SAC)** (twin critics, reparameterized `tanh`-squashed Gaussian with Jacobian correction, automatic temperature $\alpha$ tuning), and map SAC directly onto **Hugging Face LeRobot HIL-SERL** on the SO-101 arm.

---

## 1. Why This Matters on the Hugging Face SO-101 Arm

Moving from discrete grid actions to smooth 6-DOF control on the **Hugging Face LeRobot SO-101** (`so101_follower`) means outputting continuous position deltas across all six **Feetech STS3215** servos (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`) at $20\text{ Hz}$. Two hardware realities make the algorithms in this module indispensable:

1. **Policy collapse destroys physical hardware:** On a 6-DOF manipulator, an overly large policy update can suddenly flip `shoulder_lift` and `elbow_flex` from smooth tabletop reaching to violent oscillation or table impact. **Trust regions (TRPO)** and **clipped surrogates (PPO)** bound how far the new policy $\pi_\theta$ can stray from $\pi_{\theta_{\text{old}}}$, making sim pre-training in `gym_hil` stable and predictable.
2. **Physical robot minutes are scarce:** PPO is on-policy—it discards batches after a few gradient epochs, requiring hundreds of thousands of steps in simulation. On a real `so101_follower` wired over USB-serial, you cannot run a million rollouts without overheating STS3215 servos. **Off-policy continuous actor-critics (TD3 and SAC)** reuse every transition stored in a replay buffer, and **SAC** specifically forms the core learner inside LeRobot's **HIL-SERL** (*Human-in-the-Loop Sample-Efficient RL*), where human interventions from `so101_leader` mix with autonomous rollouts to master real-world grasping in minutes.

---

## 2. Core Theory & Mathematics

### 2.0 Recap: Policy Gradient Theorem, Baselines, Advantage & Bootstrapped Critics

For a stochastic policy $\pi_\theta(a \mid s)$ in an infinite-horizon discounted MDP, the **Policy Gradient Theorem** gives:

$$\nabla_\theta J(\theta) = \mathbb{E}_{s \sim d^{\pi_\theta},\, a \sim \pi_\theta(\cdot \mid s)}\!\left[\nabla_\theta \log \pi_\theta(a \mid s)\, Q^{\pi_\theta}(s, a)\right].$$

**REINFORCE** replaces $Q^{\pi_\theta}(s_t, a_t)$ with the Monte Carlo return $G_t$, which is unbiased but suffers from **high variance**. Subtracting any action-independent **baseline** $b(s)$ leaves the gradient unbiased because:

$$\mathbb{E}_{a \sim \pi_\theta(\cdot \mid s)}\!\left[\nabla_\theta \log \pi_\theta(a \mid s)\, b(s)\right] = b(s)\sum_a \nabla_\theta \pi_\theta(a \mid s) = b(s)\,\nabla_\theta(1) = 0.$$

Choosing $b(s) = V^{\pi_\theta}(s)$ yields the **Advantage Function** $A^{\pi_\theta}(s, a) = Q^{\pi_\theta}(s, a) - V^{\pi_\theta}(s)$—measuring how much better action $a$ is than the policy's average value in state $s$. Crucially, under the true value function $V^\pi$, the 1-step TD error $\delta_t = r_t + \gamma V^\pi(s_{t+1}) - V^\pi(s_t)$ is an **unbiased estimate** of the advantage:

$$\mathbb{E}_{s_{t+1}}\!\left[\delta_t \mid s_t, a_t\right] = \mathbb{E}\!\left[r_t + \gamma V^\pi(s_{t+1}) \mid s_t, a_t\right] - V^\pi(s_t) = Q^\pi(s_t, a_t) - V^\pi(s_t) = A^\pi(s_t, a_t).$$

This motivates **Actor-Critic** methods, where a parameterized **critic** estimates $V$, $Q$, or $A$ via **bootstrapped** TD targets (1-step TD(0), multi-step $n$-step returns, or $\text{TD}(\lambda)$ forward/backward views—for example, linear function approximation $Q_w(s, a) = \phi(s, a)^\top w$ updated by linear TD(0)). By convention (Silver), if an estimator relies purely on Monte Carlo returns $G_t$ without bootstrapping, it is a baseline rather than a critic.

### 2.1 Why Large Policy Steps Collapse & Conservative Policy Iteration (CPI)

Consider standard **Policy Iteration (PI)**: starting from an initial policy $\pi_0$ (deterministic or stochastic), at each iteration $t = 0, \dots, T$ we evaluate $Q^{\pi_t}(s, a)$ for all $(s, a)$ and take a greedy update. By the **Performance Difference Lemma**, the expected return gap between a candidate policy $\pi'$ and current policy $\pi$ is:

$$J(\pi') - J(\pi) = \frac{1}{1 - \gamma}\,\mathbb{E}_{s \sim d^{\pi'},\, a \sim \pi'(\cdot \mid s)}\!\left[A^\pi(s, a)\right],$$

where $d^{\pi'}(s) = (1 - \gamma)\sum_{t=0}^\infty \gamma^t P(s_t = s \mid \pi')$ is the discounted state-visitation distribution under the **new** policy $\pi'$. In **Approximate Policy Iteration (API)**, we estimate $\hat{A}^{\pi_t}$ via function approximation (e.g., direct regression) and jump to an approximate greedy policy $\hat{\pi}(s) = \arg\max_a \hat{A}^{\pi_t}(s, a)$. Because $\hat{\pi}$ shifts $d^{\pi_t} \to d^{\hat{\pi}}$, approximation errors in newly visited states compound, producing severe oscillations in the advantage function and **no monotonic improvement**.

**Conservative Policy Iteration (CPI)** (Kakade & Langford, 2002) prevents large distribution jumps by forming an incremental stochastic mixture between the current policy and the approximate greedy policy:

$$\pi_{t+1}(a \mid s) = (1 - \alpha)\,\pi_t(a \mid s) + \alpha\,\hat{\pi}(a \mid s), \qquad \alpha \in (0, 1].$$

For sufficiently small $\alpha$, the state-visitation shift $\|d^{\pi_{t+1}} - d^{\pi_t}\|_1$ is bounded by $O(\alpha)$, restoring **monotonic improvement** until termination. However, CPI has a fatal practical flaw for deep RL: iterating $T$ steps requires storing and evaluating a growing mixture of all past neural networks $\pi_0, \pi_1, \dots, \pi_T$ in memory.

### 2.2 KL-Divergence & Trust-Region Formulation

Instead of retaining a mixture of old networks, we keep a single parameterized policy $\pi_\theta$ and constrain its **Kullback–Leibler (KL) divergence** from $\pi_{\theta_t}$. For distributions $P$ and $Q$, KL divergence measures the expected excess surprise from using $Q$ as a model when the true distribution is $P$:

$$D_{\text{KL}}(P \,\|\, Q) = \sum_x P(x)\,\log \frac{P(x)}{Q(x)} = \mathbb{E}_{x \sim P}\!\left[\log \frac{P(x)}{Q(x)}\right] \ge 0.$$

Note that KL divergence is **asymmetric** ($D_{\text{KL}}(P \,\|\, Q) \ne D_{\text{KL}}(Q \,\|\, P)$). Crucially, computing the KL divergence across full trajectories $\tau = (s_0, a_0, s_1, a_1, \dots)$ simplifies cleanly because the environment dynamics cancel:
- **Finite horizon $H$:** Since $p_\theta(\tau) = p_0(s_0)\prod_{h=0}^{H-1} \pi_\theta(a_h \mid s_h)\,P(s_{h+1} \mid s_h, a_h)$, the initial-state distribution $p_0(s_0)$ and transition probabilities $P(s_{h+1} \mid s_h, a_h)$ appear identically in numerator and denominator and **cancel in the log-ratio**:
  $$D_{\text{KL}}\big(p_{\theta_t}(\tau) \,\|\, p_\theta(\tau)\big) = \mathbb{E}_{\tau \sim p_{\theta_t}}\!\left[\sum_{h=0}^{H-1} \log \frac{\pi_{\theta_t}(a_h \mid s_h)}{\pi_\theta(a_h \mid s_h)}\right] = \sum_{h=0}^{H-1} \mathbb{E}_{s_h \sim d_h^{\pi_{\theta_t}}}\!\Big[D_{\text{KL}}\big(\pi_{\theta_t}(\cdot \mid s_h) \,\|\, \pi_\theta(\cdot \mid s_h)\big)\Big].$$
- **Infinite horizon (random stopping time):** Following the random-rollout formulation where the trajectory stops at step $L \sim \text{Geom}(1 - \gamma)$ (so each step $h$ is reached with probability $\gamma^h$ and stops with probability $1-\gamma$), the stopping factors cancel in the likelihood ratio, yielding:
  $$D_{\text{KL}}\big(p_{\theta_t}(\tau) \,\|\, p_\theta(\tau)\big) = \sum_{h=0}^{\infty} \gamma^h\,\mathbb{E}_{s_h}\!\Big[D_{\text{KL}}\big(\pi_{\theta_t}(\cdot \mid s_h) \,\|\, \pi_\theta(\cdot \mid s_h)\big)\Big] = \frac{1}{1 - \gamma}\,\bar{D}_{\text{KL}}(\theta_t \,\|\, \theta),$$
  where $\bar{D}_{\text{KL}}(\theta_t \,\|\, \theta) = \mathbb{E}_{s \sim d^{\pi_{\theta_t}}}\!\big[D_{\text{KL}}\big(\pi_{\theta_t}(\cdot \mid s) \,\|\, \pi_\theta(\cdot \mid s)\big)\big]$.

Because both the trajectory distribution and transition dynamics $P(s' \mid s, a)$ are unknown, we replace the unknown distribution $d^{\pi_\theta}$ in the Performance Difference Lemma with the current sampling distribution $d^{\pi_{\theta_t}}$ via importance sampling, forming the **local trust-region surrogate problem**:

$$\max_{\theta}\; L_{\theta_t}(\theta) = \mathbb{E}_{s \sim d^{\pi_{\theta_t}},\, a \sim \pi_{\theta_t}}\!\left[\frac{\pi_\theta(a \mid s)}{\pi_{\theta_t}(a \mid s)}\, A^{\pi_{\theta_t}}(s, a)\right] \qquad \text{subject to} \qquad \bar{D}_{\text{KL}}(\theta_t \,\|\, \theta) \le \delta.$$

### 2.3 Natural Policy Gradient (NPG) & TRPO Backtracking Line Search

Let $\theta = \theta_t + \Delta\theta$. Since $L_{\theta_t}(\theta_t) = \mathbb{E}[A^{\pi_{\theta_t}}(s,a)] = 0$, expanding the objective to **first order** around $\theta_t$ gives:

$$L_{\theta_t}(\theta_t + \Delta\theta) \approx g^\top \Delta\theta, \qquad g = \nabla_\theta L_{\theta_t}(\theta)\big|_{\theta=\theta_t} = \mathbb{E}_{s \sim d^{\pi_{\theta_t}},\, a \sim \pi_{\theta_t}}\!\left[\nabla_\theta \log \pi_\theta(a \mid s)\big|_{\theta_t}\, A^{\pi_{\theta_t}}(s, a)\right].$$

Next, expand the KL constraint $\bar{D}_{\text{KL}}(\theta_t \,\|\, \theta)$ to **second order** around $\theta = \theta_t$:
1. **Zeroth-order term:** $\bar{D}_{\text{KL}}(\theta_t \,\|\, \theta_t) = 0$.
2. **First-order gradient vanishes:** Separating $\mathbb{E}_{s \sim d^{\pi_{\theta_t}}}$ and $\mathbb{E}_{a \sim \pi_{\theta_t}}$ and bringing $\nabla_\theta$ inside the sum over actions:
   $$\nabla_\theta \bar{D}_{\text{KL}}(\theta_t \,\|\, \theta)\big|_{\theta_t} = -\mathbb{E}_{s}\!\left[\sum_a \pi_{\theta_t}(a \mid s)\,\frac{\nabla_\theta \pi_\theta(a \mid s)}{\pi_\theta(a \mid s)}\Big|_{\theta_t}\right] = -\mathbb{E}_{s}\!\left[\nabla_\theta \sum_a \pi_\theta(a \mid s)\Big|_{\theta_t}\right] = -\mathbb{E}_{s}[\nabla_\theta (1)] = 0.$$
3. **Second-order Hessian (Fisher Information Matrix):** Differentiating $-\log \pi_\theta(a \mid s)$ twice gives $-\nabla_\theta^2 \log \pi_\theta = -\frac{\nabla_\theta^2 \pi_\theta}{\pi_\theta} + \nabla_\theta \log \pi_\theta\,\nabla_\theta \log \pi_\theta^\top$. Under $\mathbb{E}_{a \sim \pi_{\theta_t}}$, the first term becomes $\sum_a \nabla_\theta^2 \pi_\theta(a \mid s) = \nabla_\theta^2 (1) = 0$, leaving purely the **Fisher Information Matrix (FIM)** $F$:
   $$F = \mathbb{E}_{s \sim d^{\pi_{\theta_t}},\, a \sim \pi_{\theta_t}}\!\left[\nabla_\theta \log \pi_\theta(a \mid s)\,\nabla_\theta \log \pi_\theta(a \mid s)^\top\right]\Big|_{\theta=\theta_t} \succeq 0,$$
   which is always positive semi-definite since $v^\top F v = \mathbb{E}[(v^\top \nabla_\theta \log \pi_\theta)^2] \ge 0$ for any $v$, and is easy to estimate using score-function gradients.

Dropping positive scaling constants ($1/(1-\gamma)$ in the objective does not change the maximizer, and $2(1-\gamma)$ in the trajectory KL constraint is absorbed into $\delta$), the quadratic trust-region subproblem becomes:

$$\max_{\Delta\theta}\; g^\top \Delta\theta \qquad \text{subject to} \qquad \frac{1}{2}\,\Delta\theta^\top F\,\Delta\theta \le \delta.$$

**Solving via Whitening Geometry or Lagrange Multipliers:**
- **Whitening geometry:** Using the eigendecomposition $F = U \Sigma U^\top$ (so $F^{1/2} = U \sqrt{\Sigma}\, U^\top$) and defining $\tilde{\Delta} = F^{1/2}\Delta\theta$, the objective becomes $(F^{-1/2}g)^\top \tilde{\Delta}$ over the Euclidean ball $\|\tilde{\Delta}\|_2 \le \sqrt{2\delta}$. Maximizing an inner product over a ball aligns $\tilde{\Delta}$ with $F^{-1/2}g$ at maximum radius—unlike plain gradient ascent, in the original (elliptical) parameter space $\Delta\theta^*$ is **not parallel to $g$** unless $F \propto I$.
- **Lagrange multipliers:** Setting $\nabla_{\Delta\theta}\big(g^\top \Delta\theta - \lambda(\frac{1}{2}\Delta\theta^\top F \Delta\theta - \delta)\big) = 0$ yields the identical closed-form **Natural Policy Gradient (NPG)** step:

$$\Delta\theta^* = \eta\, F^{-1} g, \qquad \eta = \sqrt{\frac{2\delta}{g^\top F^{-1} g}},$$

where $\delta$ is typically chosen small ($\delta \in [10^{-3}, 10^{-2}]$) and $F$ is replaced by $(F + \lambda I)$ (Tikhonov damping) or a pseudo-inverse if singular. Here $F$ preconditions $g$ so steps are uniform in *distribution space* rather than raw parameter space.

Because the quadratic Taylor expansion only approximates the true KL, **TRPO** (*Trust Region Policy Optimization*, Schulman et al., 2015) solves $Fx = g$ iteratively via **conjugate gradient** (avoiding explicit $O(|\theta|^3)$ inversion of $F$) and runs a **backtracking line search**:

$$\theta_{t+1} = \theta_t + \beta^j \Delta\theta^*, \qquad \beta \in (0, 1),$$

selecting the smallest $j \in \{0, 1, 2, \dots\}$ such that the exact surrogate improves ($L_{\theta_t}(\theta_{t+1}) > 0$) **and** the true empirical KL satisfies $\bar{D}_{\text{KL}}(\theta_t \,\|\, \theta_{t+1}) \le \delta$.

> **NPG Practical Caveats:** While NPG generally converges faster than vanilla policy gradients, (1) computing and inverting $F$ explicitly is prohibitive for large neural networks, and (2) **near-zero eigenvalues of $F$** blow up $F^{-1}$ and the step size $\eta$, allowing large parameter jumps even under a small KL threshold $\delta$.

### 2.4 Proximal Policy Optimization (PPO): KL Penalty, Clipped Surrogate & Trade-offs

For large neural policies, computing Fisher-vector products and running conjugate gradient + line search at every update is complex. **PPO** (Schulman et al., 2017) keeps optimization strictly **first-order** via minibatch stochastic gradient ascent. One variant (**PPO-Penalty**) moves the KL divergence directly into the objective as a soft regularization penalty $\hat{\mathbb{E}}_t[r_t(\theta)\hat{A}_t - \beta\, D_{\text{KL}}(\pi_{\theta_{\text{old}}}(\cdot \mid s_t)\,\|\,\pi_\theta(\cdot \mid s_t))]$, while the standard variant (**PPO-Clip**) uses the **clipped surrogate objective**. Defining the probability ratio $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$, PPO-Clip maximizes:

$$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t\!\left[\min\!\Big(r_t(\theta)\,\hat{A}_t,\;\text{clip}\big(r_t(\theta),\, 1 - \epsilon,\, 1 + \epsilon\big)\,\hat{A}_t\Big)\right], \qquad \epsilon \in [0.1, 0.2].$$

- When $\hat{A}_t > 0$ (action better than average), increasing $\pi_\theta(a_t \mid s_t)$ helps, but the objective flattens once $r_t(\theta) > 1 + \epsilon$ so the gradient becomes zero—preventing excessive over-commitment.
- When $\hat{A}_t < 0$ (action worse than average), decreasing $\pi_\theta(a_t \mid s_t)$ helps, but the objective flattens once $r_t(\theta) < 1 - \epsilon$.
- Taking $\min(\cdot, \cdot)$ yields a **pessimistic lower bound** on the unclipped surrogate.

PPO collects a batch with $\pi_{\theta_{\text{old}}}$, runs $K$ epochs of minibatch ascent on $L^{\text{CLIP}}(\theta) - c_1 L^{\text{VF}}(\theta) + c_2 \mathcal{H}(\pi_\theta(\cdot \mid s_t))$, and **discards the batch** afterward—keeping learning effectively on-policy because large off-policy corrections become invalid once $r_t$ drifts outside $[1-\epsilon, 1+\epsilon]$.

| PPO Strengths (Pros) | PPO Limitations & Failure Modes (Cons) |
| :--- | :--- |
| First-order optimization (no conjugate gradient or Fisher-vector products) | Still sample-inefficient vs. off-policy SAC; discards batch (no replay buffer) |
| Fast wall-clock training with GPU/TPU minibatch SGD across $K$ epochs | **No true trust-region guarantee:** clipping is a heuristic and can still drift/oscillate |
| Simpler implementation, fewer moving parts, robust hyperparameters | Introduces **bias from clipping** and from per-minibatch advantage normalization |
| Stable updates via clipping / target-KL early stopping out of the box | **Exploration collapse** if entropy drops early; **critic lag / bootstrap bias** via value–policy coupling; high variance on long horizons |

### 2.5 Generalized Advantage Estimation (GAE)

PPO and actor-critic updates require an advantage estimate $\hat{A}_t$ at every timestep. Starting from the critic's 1-step TD residual $\delta_t^V = r_t + \gamma V(s_{t+1}) - V(s_t)$, the $n$-step advantage sums $n$ real rewards before bootstrapping with the critic (a telescoping sum of TD errors):

$$\hat{A}_t^{(n)} = \sum_{l=0}^{n-1} \gamma^l \delta_{t+l}^V = -V(s_t) + r_t + \gamma r_{t+1} + \dots + \gamma^{n-1} r_{t+n-1} + \gamma^n V(s_{t+n}).$$

**GAE** (Schulman et al., ICLR 2016) avoids picking a single horizon $n$ by taking the $\text{TD}(\lambda)$ exponentially weighted average across all $n \ge 1$:

$$\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = (1 - \lambda)\sum_{n=1}^{\infty} \lambda^{n-1}\hat{A}_t^{(n)} = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}^V = \delta_t^V + \gamma \lambda (1 - d_t)\,\hat{A}_{t+1}^{\text{GAE}(\gamma, \lambda)},$$

computed efficiently in a **single backward pass** over the collected rollout ($d_t \in \{0, 1\}$ indicates episode termination). Here $\gamma$ defines the MDP's objective horizon, while $\lambda \in [0, 1]$ purely trades bias against variance:
- $\lambda = 0$ ($n = 1$): $\hat{A}_t = \delta_t^V$ (1-step TD error; lowest variance, biased by critic error in $V$).
- $\lambda = 1$ ($n = \infty$): $\hat{A}_t = \sum_{l=0}^\infty \gamma^l r_{t+l} - V(s_t)$ (Monte Carlo return minus baseline; unbiased under exact $\gamma$, high variance).

### 2.6 Continuous Actions: Deterministic Policy Gradient (DPG) & DDPG

Q-learning and DQN require computing $\max_a Q(s, a)$ in every target. On the 6-DOF SO-101 arm, discretizing each joint into $k = 100$ bins yields $100^6 = 10^{12}$ discrete actions ($10^{14}$ for 7-DOF)—completely intractable. **Deterministic Policy Gradient (DPG)** (Silver et al., ICML 2014) replaces the $\max_a$ search by maintaining a deterministic actor $a = \mu_\theta(s)$ that tracks the maximizer and climbs the critic $Q_w(s, a)$ via the chain rule:

$$\nabla_\theta J(\mu_\theta) = \mathbb{E}_{s \sim \rho^\mu}\!\left[\nabla_\theta \mu_\theta(s)\,\nabla_a Q^\mu(s, a)\big|_{a = \mu_\theta(s)}\right].$$

By the DPG theorem, this gradient is exact with the true $Q^\mu$ on the actor's own state distribution; in practice, however, *"the actor goes where the critic is high, right or wrong."* **DDPG** (*Deep Deterministic Policy Gradient*, Lillicrap et al., ICLR 2016) adapts DQN to continuous control by pairing DPG with:
1. An off-policy **Replay Buffer** $\mathcal{D}$ storing $(s_t, a_t, r_t, s_{t+1}, d_t)$ generated with external exploration noise $a_t = \mu_\theta(s_t) + \mathcal{N}_t$.
2. Slow **Polyak-averaged target networks** ($\theta' \leftarrow \tau\theta + (1-\tau)\theta'$, $w' \leftarrow \tau w + (1-\tau)w'$ with $\tau \ll 1$) instead of DQN's periodic hard copy, computing the critic target $y_t = r_t + \gamma(1 - d_t)\,Q_{w'}(s_{t+1}, \mu_{\theta'}(s_{t+1}))$.

However, DDPG is famously delicate: it suffers from **two moving targets** (the actor chases a moving critic while the critic's target shifts with the target actor) and severe Q-value **overestimation** whenever the actor exploits positive approximation spikes in $Q_w(s, a)$.

### 2.7 Twin Delayed DDPG (TD3)

**TD3** (Fujimoto et al., ICML 2018) stabilizes DDPG with three targeted fixes:

1. **Clipped Double Q-Learning:** Train two independent critics $Q_{w_1}, Q_{w_2}$ (and target critics $Q_{w'_1}, Q_{w'_2}$) and take their minimum in the Bellman target:
   $$y_t = r_t + \gamma (1 - d_t)\,\min_{i=1,2} Q_{w'_i}(s_{t+1}, \tilde{a}_{t+1}).$$
   By **Jensen's inequality**, $\mathbb{E}[\min(\hat{Q}_1, \hat{Q}_2)] \le \min(\mathbb{E}[\hat{Q}_1], \mathbb{E}[\hat{Q}_2])$, so the minimum of two unbiased estimates is slightly biased *low*—counteracting positive overestimation bias.
2. **Target Policy Smoothing:** Add clipped Gaussian noise to the target action so the critic fits a smoothed value surface rather than a sharp spike the actor can exploit:
   $$\tilde{a}_{t+1} = \text{clip}\!\Big(\mu_{\theta'}(s_{t+1}) + \text{clip}(\varepsilon,\, -c,\, c),\; a_{\text{low}},\, a_{\text{high}}\Big), \qquad \varepsilon \sim \mathcal{N}(0, \sigma^2 I).$$
3. **Delayed Policy Updates:** Update the actor $\mu_\theta$ and target networks only once every $d$ critic updates (typically $d = 2$), giving the critics time to settle and minimize TD error before the policy shifts.

### 2.8 Maximum-Entropy RL, Soft Actor-Critic (SAC) & LeRobot HIL-SERL

Rather than separating external exploration noise from a deterministic actor, **Maximum-Entropy RL** (Ziebart, 2010; Haarnoja et al., ICML 2018) pays the policy in the currency of reward for staying uncertain while succeeding:

$$J(\pi) = \sum_{t=0}^\infty \mathbb{E}_{(s_t, a_t) \sim \rho_\pi}\!\Big[\gamma^t \big(r(s_t, a_t) + \alpha\,\mathcal{H}(\pi(\cdot \mid s_t))\big)\Big], \qquad \mathcal{H}(\pi(\cdot \mid s)) = -\mathbb{E}_{a \sim \pi}[\log \pi(a \mid s)].$$

Crucially, the temperature $\alpha \ge 0$ **decides which problem is solved, not merely how much to explore**. In the soft Bellman backup, $\max_a Q(s, a)$ becomes a smooth log-sum-exp, and the greedy policy becomes a Boltzmann distribution:

$$V^*(s) = \alpha \log \int_{\mathcal{A}} \exp\!\left(\frac{Q^*(s, a)}{\alpha}\right) da, \qquad \pi^*(a \mid s) = \frac{\exp(Q^*(s, a)/\alpha)}{\int_{\mathcal{A}} \exp(Q^*(s, a')/\alpha)\,da'}.$$

Taking $\alpha \to 0$ recovers ordinary hard-max value iteration, whereas $\alpha \to \infty$ drives $\pi^*$ toward the uniform policy.

**Soft Actor-Critic (SAC)** (Haarnoja et al., ICML 2018) implements maximum-entropy RL off-policy with twin critics $Q_{w_1}, Q_{w_2}$ (as in TD3) and a stochastic Gaussian actor $\pi_\phi$:
- **Twin-Critic Soft Target** (sampling fresh next actions $a'_{t+1} \sim \pi_\phi(\cdot \mid s_{t+1})$ from the current actor):
  $$y_t = r_t + \gamma(1 - d_t)\!\left(\min_{i=1,2} Q_{w'_i}(s_{t+1}, a'_{t+1}) - \alpha \log \pi_\phi(a'_{t+1} \mid s_{t+1})\right).$$
- **Reparameterized Actor Objective:** Sample $u = \mu_\phi(s) + \sigma_\phi(s) \odot \varepsilon$ with $\varepsilon \sim \mathcal{N}(0, I)$, squash to bounded joint commands via $a = f_\phi(\varepsilon; s) = \tanh(u) \in (-1, 1)^6$, and **minimize** the actor loss (equivalently maximizing $\min Q - \alpha \log \pi$):
  $$L_\pi(\phi) = \mathbb{E}_{s \sim \mathcal{D},\, \varepsilon \sim \mathcal{N}}\!\left[\alpha \log \pi_\phi\big(f_\phi(\varepsilon; s) \mid s\big) - \min_{i=1,2} Q_{w_i}\big(s, f_\phi(\varepsilon; s)\big)\right].$$
- **Tanh Jacobian Correction:** Because $a_i = \tanh(u_i)$ is a nonlinear change of variables, omitting the Jacobian leaves $\log \pi_\phi$ invalid as a log-density; subtracting $\log\left|\det \frac{\partial a}{\partial u}\right| = \sum_{i=1}^d \log(1 - \tanh^2(u_i))$ gives:
  $$\log \pi_\phi(a \mid s) = \log \mathcal{N}\big(u \mid \mu_\phi(s), \text{diag}(\sigma_\phi^2(s))\big) - \sum_{i=1}^d \log\big(1 - \tanh^2(u_i)\big),$$
  implemented numerically stably without `1 - tanh^2` underflow as $\log(1 - \tanh^2(u_i)) = 2\big(\log 2 - u_i - \text{softplus}(-2u_i)\big)$.
- **Automatic Temperature Tuning:** Minimize $J(\alpha) = \mathbb{E}_{a_t \sim \pi_\phi}\!\left[-\alpha\big(\log \pi_\phi(a_t \mid s_t) + \bar{\mathcal{H}}\big)\right]$ (in practice over $\log\alpha$) to hold empirical entropy near a target $\bar{\mathcal{H}} = -\dim(\mathcal{A})$ (e.g., $-6$ for 6-DOF SO-101).

**Connection to Hugging Face HIL-SERL:** LeRobot's `hilserl` workflow runs **distributed SAC** directly between a learner process and a robot actor. Human teleoperation demonstrations from `so101_leader` initialize an offline replay buffer, while live `so101_follower` rollouts (plus real-time human interventions when the arm drifts) fill an online buffer. SAC samples 50/50 from both buffers, updating twin critics and the `tanh`-squashed actor at high UTD (update-to-data) ratios—turning a fragile RL loop into sample-efficient physical robot learning.

```mermaid
flowchart LR
    subgraph ON["On-Policy Trust Region (TRPO / PPO)"]
        P1["Rollout Policy pi_old on gym_hil"] --> P2["Compute GAE Advantages A_hat"]
        P2 --> P3["Optimize L_CLIP or NPG F^-1 g + Line Search"]
        P3 --> P4["Discard Batch & Sync pi_old"]
        P4 --> P1
    end
    subgraph OFF["Off-Policy Maximum-Entropy (SAC / HIL-SERL)"]
        S1["so101_follower Rollouts + so101_leader Interventions"] --> S2["Offline + Online Replay Buffers D"]
        S2 --> S3["Twin Critics: min Q_i - alpha log pi"]
        S3 --> S4["Reparameterized tanh Actor + Auto-alpha"]
        S4 --> S1
    end
```

---

## 3. Worked SO-101 Examples

### Example 1 — SO-101 Problem Formulation (6-DOF Continuous Tabletop Reach)

Consider training a continuous policy on `SO101SimEnv` (and `gym_hil` / `so101_follower`) to move the gripper tip to a target block $p_{\text{target}} \in \mathbb{R}^3$:

- **State $\mathcal{S} \subseteq \mathbb{R}^{18}$:** $s_t = [q_t,\, \dot{q}_t,\, p_{\text{ee}}(q_t),\, p_{\text{target}} - p_{\text{ee}}(q_t)]^\top$, where $q_t \in \mathbb{R}^6$ holds exact joint angles (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`) in radians, $\dot{q}_t \in \mathbb{R}^6$ holds velocities (rad/s), and $p_{\text{ee}} = (x, y, z)$ comes from forward kinematics.
- **Action $\mathcal{A} = [-1, 1]^6$:** Normalized joint-position deltas scaled by $\delta_{\max} = 0.06\text{ rad}$ at $20\text{ Hz}$ ($\Delta q_t = 0.06\, a_t$), clamped to physical `JOINT_LOW` / `JOINT_HIGH` limits (e.g., `shoulder_pan` $\in [-1.92, 1.92]$, `gripper` $\in [0.00, 1.75]$).
- **Reward $r(s_t, a_t)$:** Dense distance shaping, quadratic effort penalty, table-collision penalty, and sparse reach bonus:
  $$r_t = -\|p_{\text{ee}}(q_{t+1}) - p_{\text{target}}\|_2 - 0.005\|a_t\|_2^2 - \mathbb{I}(z_{\text{ee}} < 0.015) + 3.0\,\mathbb{I}(\|p_{\text{ee}} - p_{\text{target}}\|_2 < 0.025).$$
- **Safety Constraints:** Reject downward pitch updates (`shoulder_lift`, `elbow_flex`, `wrist_flex`) whenever forward kinematics places $z_{\text{ee}} < 0.015\text{ m}$ above the tabletop.

---

### Example 2 — Step-by-Step Numerical Walkthrough (GAE, PPO Clip & SAC Jacobian Target)

Let $\gamma = 0.99$ and $\lambda = 0.95$.

**Part A — GAE & PPO Clipped Surrogate:** Suppose a 2-step SO-101 sub-trajectory produces rewards $r_0 = -0.18$, $r_1 = -0.09$ with critic predictions $V(s_0) = -0.80$, $V(s_1) = -0.65$, $V(s_2) = -0.50$ (non-terminal).
1. **TD residuals:**
   $$\delta_0^V = r_0 + \gamma V(s_1) - V(s_0) = -0.18 + 0.99(-0.65) - (-0.80) = -0.0235,$$
   $$\delta_1^V = r_1 + \gamma V(s_2) - V(s_1) = -0.09 + 0.99(-0.50) - (-0.65) = +0.0650.$$
2. **Backward GAE pass:**
   $$\hat{A}_1 = \delta_1^V = +0.0650, \qquad \hat{A}_0 = \delta_0^V + \gamma\lambda \hat{A}_1 = -0.0235 + (0.99)(0.95)(0.0650) = +0.037633.$$
   Notice how GAE sees past the slight 1-step dip $\delta_0^V < 0$ to assign positive credit $\hat{A}_0 > 0$ because step 1 made strong progress!
3. **PPO clipping ($\epsilon = 0.2$):** Suppose an epoch shifts the ratio at $t=0$ to $r_0(\theta) = 1.32 > 1 + \epsilon = 1.20$.
   - Unclipped term: $1.32 \times 0.037633 = 0.049675$.
   - Clipped term: $\text{clip}(1.32, 0.80, 1.20) \times 0.037633 = 1.20 \times 0.037633 = 0.045159$.
   - $L_0^{\text{CLIP}} = \min(0.049675, 0.045159) = 0.045159$ (gradient wrt $\theta$ is now zero).
   - Conversely, for a bad action with $\hat{A}_t = -0.15$ and ratio $r_t(\theta) = 0.70 < 0.80$: unclipped $= -0.1050$, clipped $= 0.80(-0.15) = -0.1200$, so $\min(-0.1050, -0.1200) = -0.1200$ (pessimistic bound).

**Part B — SAC Tanh Jacobian & Twin-Q Soft Target:** For `shoulder_lift` ($d=1$ illustration), suppose the actor outputs $\mu = 0.50$, $\sigma = 0.40$, samples pre-squash $u = 0.80$, and executes $a = \tanh(0.80) = 0.664037$.
1. **Gaussian log-density of $u$:**
   $$\log \mathcal{N}(0.80 \mid 0.50, 0.40^2) = -\frac{1}{2}\left(\frac{0.80 - 0.50}{0.40}\right)^2 - \log(0.40\sqrt{2\pi}) = -0.28125 - 0.002648 = -0.283898.$$
2. **Jacobian correction:** $\log(1 - \tanh^2(0.80)) = \log(1 - 0.664037^2) = -0.581507$, giving corrected log-density:
   $$\log \pi_\phi(a \mid s) = -0.283898 - (-0.581507) = +0.297609.$$
3. **Twin-Q soft target:** Given $r = -0.12$, $\alpha = 0.20$, and target critics $Q_{w'_1} = -1.20$, $Q_{w'_2} = -1.05$:
   $$y = r + \gamma\big(\min(-1.20, -1.05) - \alpha \log \pi_\phi(a \mid s)\big) = -0.12 + 0.99\big(-1.20 - 0.20(0.297609)\big) = -1.366927.$$

---

### Example 3 — Runnable Python Implementation (PPO-Clip + GAE on 6-DOF SO-101)

Save and run this self-contained PyTorch + NumPy script (`so101_ppo_gae.py`) to train a 6-DOF continuous PPO-Clip + GAE policy across `shoulder_pan` through `gripper`:

```python
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]
JOINT_LOW = np.array([-1.92, -1.75, -1.69, -1.66, -2.74, 0.00], dtype=np.float32)
JOINT_HIGH = np.array([1.92, 1.75, 1.69, 1.66, 2.74, 1.75], dtype=np.float32)


def so101_fk(q: np.ndarray) -> np.ndarray:
    pan, lift, elbow, wrist_f = q[0], q[1], q[2], q[3]
    t1, t2, t3 = lift, lift + elbow, lift + elbow + wrist_f
    r = 0.116 * np.sin(t1) + 0.135 * np.sin(t2) + 0.134 * np.sin(t3)
    z = 0.115 + 0.116 * np.cos(t1) + 0.135 * np.cos(t2) + 0.134 * np.cos(t3)
    return np.array([r * np.cos(pan), r * np.sin(pan), z], dtype=np.float32)


class SO101ReachEnv:
    def __init__(self, max_steps: int = 60, step_scale: float = 0.06):
        self.max_steps, self.step_scale = max_steps, step_scale
        self.target = np.array([0.24, 0.08, 0.08], dtype=np.float32)
        self.reset()

    def reset(self) -> np.ndarray:
        self.q = np.array([0.0, 0.35, 0.75, 0.45, 0.0, 1.20], dtype=np.float32)
        self.steps = 0
        return self._obs()

    def _obs(self) -> np.ndarray:
        ee = so101_fk(self.q)
        return np.concatenate([self.q, ee, self.target - ee]).astype(np.float32)

    def step(self, action: np.ndarray):
        a = np.clip(action, -1.0, 1.0)
        prev_q = self.q.copy()
        nq = np.clip(self.q + self.step_scale * a, JOINT_LOW, JOINT_HIGH)
        if so101_fk(nq)[2] < 0.015:  # tabletop safety Z-floor
            nq[1:4] = prev_q[1:4]
        self.q = nq
        self.steps += 1
        dist = float(np.linalg.norm(so101_fk(self.q) - self.target))
        reward = -dist - 0.005 * float(np.sum(a ** 2)) + (3.0 if dist < 0.025 else 0.0)
        done = (dist < 0.025) or (self.steps >= self.max_steps)
        return self._obs(), reward, done, dist


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 12, act_dim: int = 6):
        super().__init__()
        self.pi_net = nn.Sequential(
            nn.Linear(obs_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh()
        )
        self.mu = nn.Linear(64, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.0))
        self.v_net = nn.Sequential(
            nn.Linear(obs_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1)
        )

    def dist(self, x: torch.Tensor):
        mu = torch.tanh(self.mu(self.pi_net(x)))
        std = torch.exp(self.log_std.clamp(-3.0, 0.0))
        return torch.distributions.Normal(mu, std)

    def value(self, x: torch.Tensor) -> torch.Tensor:
        return self.v_net(x).squeeze(-1)


def train_ppo(iters: int = 35, batch_steps: int = 240, gamma: float = 0.99, lam: float = 0.95, clip_eps: float = 0.2):
    torch.manual_seed(7)
    np.random.seed(7)
    env, ac = SO101ReachEnv(), ActorCritic()
    opt = torch.optim.Adam(ac.parameters(), lr=3e-3)

    for it in range(iters):
        obs_b, act_b, logp_b, rew_b, val_b, done_b, dists = [], [], [], [], [], [], []
        s = env.reset()
        for _ in range(batch_steps):
            st = torch.as_tensor(s).unsqueeze(0)
            with torch.no_grad():
                d = ac.dist(st)
                a = d.sample()
                lp = d.log_prob(a).sum(-1)
                v = ac.value(st)
            ns, r, done, dist = env.step(a.squeeze(0).numpy())
            obs_b.append(s); act_b.append(a.squeeze(0).numpy()); logp_b.append(lp.item())
            rew_b.append(r); val_b.append(v.item()); done_b.append(float(done)); dists.append(dist)
            s = env.reset() if done else ns

        with torch.no_grad():
            last_v = ac.value(torch.as_tensor(s).unsqueeze(0)).item()
        adv = np.zeros(len(rew_b), dtype=np.float32)
        gae = 0.0
        for t in reversed(range(len(rew_b))):
            nv = last_v if t == len(rew_b) - 1 else val_b[t + 1]
            nt = 1.0 - done_b[t]
            delta = rew_b[t] + gamma * nv * nt - val_b[t]
            gae = delta + gamma * lam * nt * gae
            adv[t] = gae

        ret = adv + np.array(val_b, dtype=np.float32)
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
        obs_t = torch.as_tensor(np.array(obs_b))
        act_t = torch.as_tensor(np.array(act_b))
        old_lp = torch.as_tensor(np.array(logp_b, dtype=np.float32))
        adv_t, ret_t = torch.as_tensor(adv_n), torch.as_tensor(ret)

        for _ in range(6):
            d = ac.dist(obs_t)
            ratio = torch.exp(d.log_prob(act_t).sum(-1) - old_lp)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
            loss = -torch.min(surr1, surr2).mean() + 0.5 * F.mse_loss(ac.value(obs_t), ret_t) - 0.002 * d.entropy().sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        if it in (0, 17, 34):
            print(f"iter {it:2d}: mean_rew={np.mean(rew_b):.3f}, min_dist={np.min(dists):.3f} m")


if __name__ == "__main__":
    train_ppo()
```

Observed CPU output (`~5.9 s`):
```text
iter  0: mean_rew=-0.197, min_dist=0.130 m
iter 17: mean_rew=-0.154, min_dist=0.065 m
iter 34: mean_rew=0.010, min_dist=0.011 m
```

---

### Example 4 — Algorithm Comparison & Real-World LeRobot HIL-SERL Case

When deploying RL on the SO-101 across simulation (`gym_hil`) and physical hardware (`so101_follower`), choosing between **PPO**, **TD3**, and **SAC** comes down to sample budget, exploration stability, and human demonstration reuse:

| Dimension | TRPO / PPO | TD3 | SAC (LeRobot HIL-SERL Backbone) |
| :--- | :--- | :--- | :--- |
| **Data Regime** | On-policy (batch discarded after $K$ epochs) | Off-policy (replay buffer $\mathcal{D}$) | Off-policy (offline demo + online replay buffers) |
| **Continuous Action Mechanism** | Stochastic Gaussian + KL/Clip bound | Deterministic $\mu_\theta(s)$ + additive noise | Stochastic `tanh`-squashed Gaussian + Jacobian |
| **Overestimation Control** | Critic $V(s)$ + clipped ratio $r_t$ | Twin $Q_{\min}$ + target smoothing + delay | Twin $Q_{\min}$ + entropy term $-\alpha \log \pi$ |
| **Sim Pre-training (`gym_hil`)** | Strong out-of-the-box; scales across parallel envs | High sample efficiency; sensitive to noise scale $\sigma$ | High sample efficiency; auto-$\alpha$ tunes exploration |
| **Physical `so101_follower` RL** | Too sample-hungry ($\sim 10^5\text{–}10^6$ steps) | Viable, but fixed Gaussian noise risks jitter | **Best fit:** off-policy + human `so101_leader` demos |

In **LeRobot HIL-SERL**, a short $10\text{–}15$ demo dataset recorded with `so101_leader` seeds the offline replay buffer. During online training at $10\text{–}20\text{ Hz}$, SAC updates its twin critics and `tanh`-squashed actor multiple gradient steps per real environment step. Whenever `so101_follower` approaches a workspace hazard or misses a grasp, the human nudges `so101_leader` to take over; those intervention transitions enter the replay buffer immediately without any importance-sampling instability—impossible in standard on-policy PPO.

---

### Example 5 — Natural Policy Gradient (NPG) & TRPO Line Search on SO-101 (`shoulder_lift`, `elbow_flex`)

Suppose a 2-joint STS3215 policy (`shoulder_lift`, `elbow_flex`) running at $20\text{ Hz}$ ($\Delta q_{\max} = 0.06\text{ rad}$) has policy gradient $g = [0.18,\; 0.06]^\top$ and diagonal Fisher Information Matrix $F = \text{diag}(9.0,\; 1.0)$ (high curvature on `shoulder_lift`, which carries $48\%$ load on the 12V bus, versus flatter variance on `elbow_flex` at $22\%$ load). Let the trust-region bound be $\delta = 0.005$:

1. **NPG preconditioned direction $F^{-1}g$:**
   $$F^{-1}g = \begin{bmatrix} 0.18 / 9.0 \\ 0.06 / 1.0 \end{bmatrix} = \begin{bmatrix} 0.020 \\ 0.060 \end{bmatrix}, \qquad g^\top F^{-1} g = 0.18(0.020) + 0.06(0.060) = 0.0072.$$
   Notice how $F^{-1}$ damps the sensitive `shoulder_lift` parameter by $9\times$ relative to `elbow_flex`—rotating the update direction away from $g$.

2. **Exact quadratic step size $\eta$ and candidate step $\Delta\theta^*$:**
   $$\eta = \sqrt{\frac{2\delta}{g^\top F^{-1}g}} = \sqrt{\frac{0.010}{0.0072}} = 1.178511, \qquad \Delta\theta^* = \eta\, F^{-1}g = \begin{bmatrix} 0.023570 \\ 0.070711 \end{bmatrix}\text{ rad}.$$
   By contrast, a **vanilla PG** step of identical Euclidean norm $\|\Delta\theta^*\|_2 = 0.074536$ along $g$ gives $\Delta\theta_{\text{PG}} = [0.070711,\; 0.023570]^\top\text{ rad}$, yielding quadratic KL $\frac{1}{2}\Delta\theta_{\text{PG}}^\top F\Delta\theta_{\text{PG}} = \frac{1}{2}\big(9.0(0.070711)^2 + 1.0(0.023570)^2\big) = 0.022778$—exceeding the $\delta = 0.005$ budget by $4.56\times$ and risking a sharp `shoulder_lift` jerk on the 12V STS3215 bus.

3. **TRPO backtracking line search ($\beta = 0.5$):** Suppose evaluating the true nonlinear empirical KL at $j = 0$ ($\beta^0 = 1$) yields $\bar{D}_{\text{KL}}(\theta_t \,\|\, \theta_t + \Delta\theta^*) = 0.0064 > \delta = 0.005$. TRPO rejects $j = 0$ and tries $j = 1$ ($\beta^1 = 0.5$):
   $$\Delta\theta_1 = 0.5\,\Delta\theta^* = \begin{bmatrix} 0.011785 \\ 0.035355 \end{bmatrix}\text{ rad},$$
   which gives $\bar{D}_{\text{KL}} = 0.0017 \le 0.005$ and $L_{\theta_t}(\theta_t + \Delta\theta_1) = +0.0041 > 0$. TRPO accepts $j = 1$.

---

### Example 6 — TD3 Smoothing, Clipped Double-Q & SAC Auto-$\alpha$ on 6-DOF SO-101

Consider a $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$) off-policy transition across all six SO-101 joints (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`), where 12V STS3215 servo loads at $s_{t+1}$ are $[18\%,\, 54\%,\, 41\%,\, 26\%,\, 12\%,\, 35\%]$, $r_t = -0.140$, $d_t = 0$, and $\gamma = 0.99$.

**Part A — TD3 Target Policy Smoothing & Clipped Double-Q:**
Suppose the target actor predicts normalized $20\text{ Hz}$ deltas $\mu_{\theta'}(s_{t+1}) = [0.25,\; -0.40,\; 0.30,\; 0.15,\; -0.10,\; 0.85]^\top$ (corresponding to $0.06\,\mu_{\theta'}\text{ rad}$), and sampled smoothing noise is $\varepsilon = [0.12,\; -0.62,\; 0.08,\; -0.18,\; 0.55,\; 0.30]^\top$ with noise clip $c = 0.50$ and action bounds $[-1.0, 1.0]$:
1. Clip noise to $[-0.50, 0.50]$: $\text{clip}(\varepsilon, -0.50, 0.50) = [0.12,\; -0.50,\; 0.08,\; -0.18,\; 0.50,\; 0.30]^\top$.
2. Add to $\mu_{\theta'}(s_{t+1})$ and clip to $[-1.0, 1.0]$:
   $$\tilde{a}_{t+1} = \text{clip}\big([0.37,\; -0.90,\; 0.38,\; -0.03,\; 0.40,\; 1.15]^\top,\; -1.0,\; 1.0\big) = [0.37,\; -0.90,\; 0.38,\; -0.03,\; 0.40,\; 1.00]^\top.$$
   Notice `gripper` saturates cleanly at $+1.00$ ($+0.06\text{ rad}$/step).
3. Twin target critics return $Q_{w'_1}(s_{t+1}, \tilde{a}_{t+1}) = -1.42$ and $Q_{w'_2}(s_{t+1}, \tilde{a}_{t+1}) = -1.68$:
   $$y_t^{\text{TD3}} = -0.140 + 0.99\,\min(-1.42,\; -1.68) = -0.140 + 0.99(-1.68) = -1.8032.$$

**Part B — SAC Auto-Entropy ($\log\alpha$) Update for 6-DOF Control:**
For 6-DOF SO-101, target entropy is $\bar{\mathcal{H}} = -\dim(\mathcal{A}) = -6.0$. Starting at $\alpha = 0.20$ ($\log\alpha = \ln(0.20) = -1.609438$) with learning rate $\eta_\alpha = 0.05$ on $J(\log\alpha) = -\log\alpha\,\mathbb{E}[\log\pi_\phi(a_t\mid s_t) + \bar{\mathcal{H}}]$:
- **Case 1 (Broad exploration, $\mathbb{E}[\log\pi_\phi] = +4.20$, so $\hat{\mathcal{H}} = -4.20 > -6.0$):**
  $$\frac{\partial J}{\partial \log\alpha} = -(4.20 - 6.0) = +1.80 \implies \log\alpha' = -1.609438 - 0.05(1.80) = -1.699438 \implies \alpha' = 0.182786.$$
  SAC lowers $\alpha$ to curb unnecessary servo dithering on the 12V bus.
- **Case 2 (Narrow/collapsed policy, $\mathbb{E}[\log\pi_\phi] = +7.50$, so $\hat{\mathcal{H}} = -7.50 < -6.0$):**
  $$\frac{\partial J}{\partial \log\alpha} = -(7.50 - 6.0) = -1.50 \implies \log\alpha' = -1.609438 - 0.05(-1.50) = -1.534438 \implies \alpha' = 0.215577.$$
  SAC raises $\alpha$ to restore exploration before premature convergence.

---

### Example 7 — Runnable PyTorch Implementation (SAC with Auto-Entropy & Twin Critics vs. PPO on 6-DOF SO-101)

Save and run this self-contained `float32` PyTorch script (`so101_sac_vs_ppo.py`) to compare off-policy **SAC** (twin critics, Polyak targets, `tanh`-squashed Gaussian with exact Jacobian correction, and automatic $\alpha$ tuning) against **PPO-Clip + GAE** under an identical $2{,}400$-step ($20\text{ Hz}$, $120\text{ s}$) SO-101 interaction budget:

```python
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]
JOINT_LOW = np.array([-1.92, -1.75, -1.69, -1.66, -2.74, 0.00], dtype=np.float32)
JOINT_HIGH = np.array([1.92, 1.75, 1.69, 1.66, 2.74, 1.75], dtype=np.float32)


def so101_fk(q: np.ndarray) -> np.ndarray:
    pan, lift, elbow, wrist_f = q[0], q[1], q[2], q[3]
    t1, t2, t3 = lift, lift + elbow, lift + elbow + wrist_f
    r = 0.116 * np.sin(t1) + 0.135 * np.sin(t2) + 0.134 * np.sin(t3)
    z = 0.115 + 0.116 * np.cos(t1) + 0.135 * np.cos(t2) + 0.134 * np.cos(t3)
    return np.array([r * np.cos(pan), r * np.sin(pan), z], dtype=np.float32)


class SO101ReachEnv:
    def __init__(self, max_steps: int = 60, step_scale: float = 0.06):
        self.max_steps = max_steps
        self.step_scale = np.float32(step_scale)
        self.target = np.array([0.24, 0.08, 0.08], dtype=np.float32)
        self.reset()

    def reset(self) -> np.ndarray:
        self.q = np.array([0.0, 0.35, 0.75, 0.45, 0.0, 1.20], dtype=np.float32)
        self.steps = 0
        return self._obs()

    def _obs(self) -> np.ndarray:
        ee = so101_fk(self.q)
        return np.concatenate([self.q, ee, self.target - ee]).astype(np.float32)

    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        prev_q = self.q.copy()
        nq = np.clip(self.q + self.step_scale * a, JOINT_LOW, JOINT_HIGH).astype(np.float32)
        if so101_fk(nq)[2] < 0.015:
            nq[1:4] = prev_q[1:4]
        self.q = nq
        self.steps += 1
        dist = float(np.linalg.norm(so101_fk(self.q) - self.target))
        reward = float(np.float32(-dist - 0.005 * float(np.sum(a ** 2)) + (3.0 if dist < 0.025 else 0.0)))
        done = (dist < 0.025) or (self.steps >= self.max_steps)
        return self._obs(), reward, done, dist


class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, cap: int = 10000):
        self.s = np.zeros((cap, obs_dim), dtype=np.float32)
        self.a = np.zeros((cap, act_dim), dtype=np.float32)
        self.r = np.zeros((cap, 1), dtype=np.float32)
        self.ns = np.zeros((cap, obs_dim), dtype=np.float32)
        self.d = np.zeros((cap, 1), dtype=np.float32)
        self.cap, self.ptr, self.size = cap, 0, 0

    def add(self, s, a, r, ns, d):
        self.s[self.ptr], self.a[self.ptr] = s, a
        self.r[self.ptr, 0] = r
        self.ns[self.ptr], self.d[self.ptr, 0] = ns, float(d)
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.s[idx]),
            torch.from_numpy(self.a[idx]),
            torch.from_numpy(self.r[idx]),
            torch.from_numpy(self.ns[idx]),
            torch.from_numpy(self.d[idx]),
        )


class SquashedGaussianActor(nn.Module):
    def __init__(self, obs_dim: int = 12, act_dim: int = 6):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.mu = nn.Linear(64, act_dim)
        self.log_std = nn.Linear(64, act_dim)

    def forward(self, obs: torch.Tensor):
        h = self.net(obs)
        return self.mu(h), torch.exp(self.log_std(h).clamp(-5.0, 2.0))

    def sample(self, obs: torch.Tensor, deterministic: bool = False):
        mu, std = self(obs)
        if deterministic:
            return torch.tanh(mu), None
        dist = torch.distributions.Normal(mu, std)
        u = dist.rsample()
        a = torch.tanh(u)
        log_det = (2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))).sum(-1, keepdim=True)
        return a, dist.log_prob(u).sum(-1, keepdim=True) - log_det


class TwinQCritic(nn.Module):
    def __init__(self, obs_dim: int = 12, act_dim: int = 6):
        super().__init__()
        def mlp():
            return nn.Sequential(
                nn.Linear(obs_dim + act_dim, 64), nn.ReLU(),
                nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1),
            )
        self.q1, self.q2 = mlp(), mlp()

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)


def eval_policy(env: SO101ReachEnv, act_fn):
    s = env.reset()
    tot_r, min_d = 0.0, 1e9
    for _ in range(env.max_steps):
        s, r, done, d = env.step(act_fn(s))
        tot_r += r
        min_d = min(min_d, d)
        if done:
            break
    return tot_r, min_d, env.q.copy()


def train_sac(total_steps: int = 2400, batch_size: int = 64, gamma: float = 0.99, tau: float = 0.01):
    torch.manual_seed(7)
    np.random.seed(7)
    env = SO101ReachEnv()
    actor, critic, target_critic = SquashedGaussianActor(), TwinQCritic(), TwinQCritic()
    target_critic.load_state_dict(critic.state_dict())
    log_alpha = torch.tensor(math.log(0.2), dtype=torch.float32, requires_grad=True)
    target_entropy = -float(len(JOINT_NAMES))

    opt_a = torch.optim.Adam(actor.parameters(), lr=2e-3)
    opt_c = torch.optim.Adam(critic.parameters(), lr=2e-3)
    opt_alpha = torch.optim.Adam([log_alpha], lr=1e-3)
    buf = ReplayBuffer(12, 6)

    s = env.reset()
    for step in range(1, total_steps + 1):
        if step <= 240:
            a_np = np.random.uniform(-1.0, 1.0, size=6).astype(np.float32)
        else:
            with torch.no_grad():
                a_np = actor.sample(torch.from_numpy(s).unsqueeze(0))[0].squeeze(0).numpy().astype(np.float32)
        ns, r, done, _ = env.step(a_np)
        buf.add(s, a_np, r, ns, done and (env.steps < env.max_steps))
        s = env.reset() if done else ns

        if buf.size >= batch_size and step > 240:
            sb, ab, rb, nsb, db = buf.sample(batch_size)
            alpha = log_alpha.exp().detach()
            with torch.no_grad():
                na, nlogp = actor.sample(nsb)
                tq1, tq2 = target_critic(nsb, na)
                y = rb + gamma * (1.0 - db) * (torch.min(tq1, tq2) - alpha * nlogp)
            q1, q2 = critic(sb, ab)
            c_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
            opt_c.zero_grad(); c_loss.backward(); opt_c.step()

            pa, logp = actor.sample(sb)
            pq1, pq2 = critic(sb, pa)
            a_loss = (alpha * logp - torch.min(pq1, pq2)).mean()
            opt_a.zero_grad(); a_loss.backward(); opt_a.step()

            alpha_loss = -(log_alpha * (logp.detach() + target_entropy)).mean()
            opt_alpha.zero_grad(); alpha_loss.backward(); opt_alpha.step()

            with torch.no_grad():
                for p, tp in zip(critic.parameters(), target_critic.parameters()):
                    tp.data.mul_(1.0 - tau).add_(tau * p.data)

        if step in (600, 1200, 2400):
            ret, md, _ = eval_policy(
                SO101ReachEnv(),
                lambda x: actor.sample(torch.from_numpy(x).unsqueeze(0), True)[0].squeeze(0).detach().numpy(),
            )
            print(f"SAC step {step:4d}: eval_ret={ret:+.3f}, min_dist={md:.4f} m, alpha={log_alpha.exp().item():.4f}")

    return eval_policy(
        SO101ReachEnv(),
        lambda x: actor.sample(torch.from_numpy(x).unsqueeze(0), True)[0].squeeze(0).detach().numpy(),
    )


class PPOActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 12, act_dim: int = 6):
        super().__init__()
        self.pi = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh())
        self.mu = nn.Linear(64, act_dim)
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.0, dtype=torch.float32))
        self.v = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))

    def dist(self, x: torch.Tensor):
        return torch.distributions.Normal(torch.tanh(self.mu(self.pi(x))), torch.exp(self.log_std.clamp(-3.0, 0.0)))


def train_ppo_matched(total_steps: int = 2400, batch_steps: int = 240, gamma: float = 0.99, lam: float = 0.95):
    torch.manual_seed(7)
    np.random.seed(7)
    env, ac = SO101ReachEnv(), PPOActorCritic()
    opt = torch.optim.Adam(ac.parameters(), lr=3e-3)
    for _ in range(total_steps // batch_steps):
        obs_b, act_b, lp_b, rew_b, val_b, done_b = [], [], [], [], [], []
        s = env.reset()
        for _ in range(batch_steps):
            st = torch.from_numpy(s).unsqueeze(0)
            with torch.no_grad():
                d = ac.dist(st); a = d.sample(); lp = d.log_prob(a).sum(-1); v = ac.v(st).squeeze(-1)
            a_np = a.squeeze(0).numpy().astype(np.float32)
            ns, r, done, _ = env.step(a_np)
            obs_b.append(s); act_b.append(a_np); lp_b.append(lp.item())
            rew_b.append(r); val_b.append(v.item()); done_b.append(float(done))
            s = env.reset() if done else ns
        with torch.no_grad():
            last_v = ac.v(torch.from_numpy(s).unsqueeze(0)).item()
        adv = np.zeros(batch_steps, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(batch_steps)):
            nv = last_v if t == batch_steps - 1 else val_b[t + 1]
            nt = 1.0 - done_b[t]
            gae = (rew_b[t] + gamma * nv * nt - val_b[t]) + gamma * lam * nt * gae
            adv[t] = gae
        ret_t = torch.from_numpy(adv + np.array(val_b, dtype=np.float32))
        adv_t = torch.from_numpy(((adv - adv.mean()) / (adv.std() + 1e-8)).astype(np.float32))
        obs_t = torch.from_numpy(np.asarray(obs_b, dtype=np.float32))
        act_t = torch.from_numpy(np.asarray(act_b, dtype=np.float32))
        old_lp = torch.from_numpy(np.asarray(lp_b, dtype=np.float32))
        for _ in range(6):
            d = ac.dist(obs_t)
            ratio = torch.exp(d.log_prob(act_t).sum(-1) - old_lp)
            loss = (
                -torch.min(ratio * adv_t, torch.clamp(ratio, 0.8, 1.2) * adv_t).mean()
                + 0.5 * F.mse_loss(ac.v(obs_t).squeeze(-1), ret_t)
                - 0.002 * d.entropy().sum(-1).mean()
            )
            opt.zero_grad(); loss.backward(); opt.step()
    ret, md, final_q = eval_policy(
        SO101ReachEnv(),
        lambda x: torch.tanh(ac.mu(ac.pi(torch.from_numpy(x).unsqueeze(0)))).squeeze(0).detach().numpy(),
    )
    print(f"PPO step {total_steps:4d}: eval_ret={ret:+.3f}, min_dist={md:.4f} m")
    return ret, md, final_q


if __name__ == "__main__":
    t0 = time.time()
    _, _, sac_q = train_sac()
    _, _, ppo_q = train_ppo_matched()
    print(f"Final joint angles after 2,400 env steps ({time.time() - t0:.2f} s CPU):")
    for name, qs, qp in zip(JOINT_NAMES, sac_q, ppo_q):
        print(f"  {name:14s}: SAC={qs:+.3f} rad | PPO={qp:+.3f} rad")
```

Observed CPU output (`~14.7 s`):
```text
SAC step  600: eval_ret=-6.730, min_dist=0.0302 m, alpha=0.1395
SAC step 1200: eval_ret=-5.729, min_dist=0.0469 m, alpha=0.0770
SAC step 2400: eval_ret=-4.242, min_dist=0.0441 m, alpha=0.0250
PPO step 2400: eval_ret=-10.692, min_dist=0.1550 m
Final joint angles after 2,400 env steps (14.66 s CPU):
  shoulder_pan  : SAC=+0.283 rad | PPO=-0.562 rad
  shoulder_lift : SAC=+0.891 rad | PPO=+0.676 rad
  elbow_flex    : SAC=+1.054 rad | PPO=+1.220 rad
  wrist_flex    : SAC=+0.748 rad | PPO=+1.204 rad
  wrist_roll    : SAC=-0.235 rad | PPO=-0.401 rad
  gripper       : SAC=+1.220 rad | PPO=+0.831 rad
```

Under an identical $2{,}400$-step ($2$-minute at $20\text{ Hz}$) physical robot budget, off-policy SAC reaches within $4.4\text{ cm}$ (`eval_ret = -4.242`) while on-policy PPO is still $15.5\text{ cm}$ away (`eval_ret = -10.692`), explaining why LeRobot HIL-SERL uses SAC on real SO-101 hardware.

---

## 4. SO-101 Hardware Safety & Practical Tips

- **Prevent servo chatter from exploration noise or high $\alpha$:** Unbounded exploration noise in DDPG/TD3 or a stuck high entropy temperature $\alpha$ causes rapid sign flips on `shoulder_pan` and `wrist_roll`. Always enforce `tanh`-bounded actions, clamp per-step deltas to $|\Delta q_i| \le 0.05\text{ rad}$ at $20\text{ Hz}$, and initialize target entropy to $\bar{\mathcal{H}} = -\dim(\mathcal{A}) = -6$ (or slightly lower, e.g., $-4$, for smoother trajectories).
- **Guard against critic spikes on physical contact:** During grasping or table contact, sudden reward transitions can spike TD errors in twin critics. Use Huber / Smooth-L1 critic loss or gradient-norm clipping alongside `min(Q1, Q2)` so the actor never commands maximum-torque slams on the 12V STS3215 bus.
- **Thermal & load monitoring during off-policy UTD updates:** Because SAC runs asynchronous learner updates while the `so101_follower` actor streams $20\text{ Hz}$ commands, monitor STS3215 temperature ($< 60^\circ\text{C}$) and sustained load ($< 80\%$) and keep a physical 12V E-stop switch within reach—especially when resetting episodes automatically between trials.
- **Avoid premature variance collapse in PPO:** If PPO's `log_std` collapses early during `gym_hil` sim pre-training, the policy stops discovering valid grasp alignments before sim-to-real transfer. Keep a small entropy bonus ($c_2 \approx 10^{-3}$) and monitor approximate KL ($\hat{D}_{\text{KL}} \le 0.02\text{–}0.05$) as an early-stopping check per minibatch epoch.

---

## 5. Hands-On Exercises

1. **CPI Memory Bottleneck vs. KL Trust Region:** Suppose you run Conservative Policy Iteration for $T = 500$ iterations using a 2M-parameter policy network, versus PPO with a single policy network. Explain mathematically why CPI's mixture $\pi_{t+1} = (1-\alpha)\pi_t + \alpha\hat{\pi}$ prevents distribution collapse, and state the two practical reasons KL trust regions / PPO replace it in deep robotics.
   <details>
   <summary>Solution</summary>
   CPI limits the shift in state-visitation distribution $d^{\pi_{t+1}}$ relative to $d^{\pi_t}$ by mixing only a small fraction $\alpha$ of the greedy policy $\hat{\pi}$ at each step, keeping approximation errors in $\hat{A}^{\pi_t}$ bounded so monotonic improvement holds. However, (1) CPI must store and run forward passes through all $T = 500$ historical neural networks ($1\text{B}$ parameters in memory/inference), and (2) evaluating a mixture doesn't yield a single compact parameterized network for smooth $20\text{ Hz}$ robot control. KL trust regions and PPO constrain $\bar{D}_{\text{KL}}(\pi_{\theta_t} \| \pi_\theta)$ directly within one policy $\pi_\theta$.
   </details>

2. **GAE & PPO Clip Sign Check:** At timestep $t$ on the SO-101 arm, suppose $\hat{A}_t = -0.25$ (the wrist moved away from the block) and $r_t(\theta) = 0.72$ with $\epsilon = 0.2$. Compute $L_t^{\text{CLIP}}(\theta)$ and find $\nabla_\theta L_t^{\text{CLIP}}(\theta)$. What happens if instead $r_t(\theta) = 1.15$?
   <details>
   <summary>Solution</summary>
   For $r_t = 0.72 < 1 - \epsilon = 0.80$ and $\hat{A}_t = -0.25$:
   - Unclipped: $0.72 \times (-0.25) = -0.180$.
   - Clipped: $\text{clip}(0.72, 0.80, 1.20) \times (-0.25) = 0.80 \times (-0.25) = -0.200$.
   - $L_t^{\text{CLIP}} = \min(-0.180, -0.200) = -0.200$. Because the clipped branch is active and independent of $\theta$, $\nabla_\theta L_t^{\text{CLIP}}(\theta) = 0$ (stopping further probability reduction).
   If $r_t = 1.15$: unclipped $= 1.15(-0.25) = -0.2875$, clipped $= 1.15(-0.25) = -0.2875$, so $L_t^{\text{CLIP}} = -0.2875$ and the gradient remains active to push down the bad action's probability.
   </details>

3. **Why TD3 Uses All Three Fixes Together:** Suppose you implement DDPG on `SO101SimEnv` and add *only* clipped double-Q (`min(Q1, Q2)`) without target policy smoothing or delayed actor updates. What failure mode can still occur on `shoulder_lift` and `elbow_flex`?
   <details>
   <summary>Solution</summary>
   Even with two critics, if the critic surface has a narrow high-value spike around a specific joint angle, the deterministic actor $\mu_\theta(s)$ will still lock onto that spike unless target policy smoothing blurs the value across neighboring actions $\tilde{a}' = \mu_{\theta'}(s') + \text{clip}(\varepsilon, -c, c)$. Moreover, updating the actor on every critic step causes $\mu_\theta$ to chase a noisy, unconverged critic; delaying actor updates ($d=2$) lets the twin critics reduce TD error first.
   </details>

4. **Modifying Example 3 for Continuous Gripper Control & KL Early Stopping:** Extend `train_ppo` in Example 3 to compute the empirical approximate KL $\hat{D}_{\text{KL}} \approx \mathbb{E}[(r_t - 1) - \log r_t]$ inside the $6$-epoch loop and `break` early if $\hat{D}_{\text{KL}} > 0.03$. Verify why `(r - 1) - log(r)` is always non-negative.
   <details>
   <summary>Solution</summary>
   Inside the `for _ in range(6):` loop, after computing `log_ratio = d.log_prob(act_t).sum(-1) - old_lp` and `ratio = torch.exp(log_ratio)`:
   ```python
   with torch.no_grad():
       approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
   if approx_kl > 0.03:
       break
   ```
   By the tangent inequality $e^x \ge 1 + x$ (setting $x = \log r_t$), $r_t - 1 - \log r_t \ge 0$ for all $r_t > 0$, with equality iff $r_t = 1$. This unbiased, low-variance Schulman KL estimator acts as a lightweight safety brake complementing PPO clipping.
   </details>

---

## 6. Key Takeaways

- **Distribution shift breaks naive policy iteration:** Bounding $\bar{D}_{\text{KL}}(\pi_{\theta_t} \| \pi_\theta) \le \delta$ stabilizes updates without storing CPI's mixture of past neural networks.
- **Natural PG & TRPO:** Second-order KL approximation introduces the Fisher Information Matrix $F$, yielding $\Delta\theta^* \propto F^{-1}g$ followed by a backtracking line search to enforce the true nonlinear KL constraint.
- **PPO + GAE:** First-order clipped ratios $L^{\text{CLIP}}$ paired with $\text{GAE}(\gamma, \lambda)$ advantages provide a simple, robust on-policy workhorse for continuous sim pre-training (`gym_hil`).
- **TD3 & SAC for sample-efficient robotics:** TD3 stabilizes deterministic continuous actor-critics via twin-Q minimization, target smoothing, and delayed actor updates, while **SAC** adds maximum-entropy stochasticity (`tanh`-squashed Gaussian with Jacobian correction and auto-tuned $\alpha$) to power real-world **LeRobot HIL-SERL** on the 6-DOF SO-101 arm.

[← Previous: Module 14](14-reinforce-actor-critic.md) · [Course Home](../index.md) · [Next: Module 16 →](16-imitation-irl.md)
