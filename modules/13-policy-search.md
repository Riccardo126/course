[Course Home](../index.md) · [SO-101 Guide](../so101-guide.md) · [← Previous: Module 12](12-model-based-rl.md) · [Next: Module 14 →](14-reinforce-actor-critic.md)

# Module 13: Policy Search & Policy Gradient Theorem

> **Source Lecture:** `L13_policy_search.pdf` · **Signature SO-101 Task:** Directly optimizing continuous Gaussian joint policies $\pi_\theta(a \mid q)$ without $\arg\max$ over $\mathbb{R}^6$

> **Interactive Lab:** [Launch Notebook (13_policy_search.ipynb)](../notebooks/13_policy_search.ipynb ':ignore')

---

## Learning Objectives

By the end of this module, you will be able to:
1. Diagnose why **policy-from-value** methods break down on continuous, aliased, or high-DOF robotic manipulators like the Hugging Face SO-101 arm.
2. Formalize **policy-based RL** using parameterized policies $\pi_\theta(a \mid s)$ and define the episodic, average-value, and average-reward policy objectives $J(\theta)$.
3. Compare **gradient-free policy optimization** (CEM, CMA-ES, Evolution Strategies) and **Finite Differences Policy Gradient** against analytic gradient ascent in high-dimensional parameter spaces.
4. Derive the **Likelihood Ratio Trick** and **Score Function** $\nabla_\theta \log \pi_\theta(a \mid s)$ for **Softmax** (discrete) and **Gaussian** (continuous) policies without requiring a transition dynamics model $P(s' \mid s, a)$.
5. State and interpret the **Policy Gradient Theorem** in both finite-horizon and infinite-horizon discounted settings, and implement a continuous 6-DOF Gaussian policy gradient loop on `SO101SimEnv`.

---

## 1. Why This Matters on the Hugging Face SO-101 Arm

Every action on a physical **Hugging Face LeRobot SO-101** (`so101_follower`) arm is a 6-dimensional continuous vector commanding six **Feetech STS3215** smart serial servos:

$$a_t = \big[\Delta q_{\text{shoulder\_pan}},\; \Delta q_{\text{shoulder\_lift}},\; \Delta q_{\text{elbow\_flex}},\; \Delta q_{\text{wrist\_flex}},\; \Delta q_{\text{wrist\_roll}},\; \Delta q_{\text{gripper}}\big]^\top \in [-1, 1]^6$$

In value-based RL (Modules 07–11), we learned an action-value estimate $Q_w(s, a)$ and extracted a policy by taking $\arg\max_a Q_w(s, a)$. On discrete gridworlds with 4 actions, that $\arg\max$ is trivial. On the SO-101 arm running a $20\text{ Hz}$ control loop ($\Delta t = 0.05\text{ s}$):
- Discretizing each of the 6 joints into just $10$ bins yields $10^6 = 1{,}000{,}000$ discrete actions per step—far too large for tabular or DQN argmax evaluation within $50\text{ ms}$.
- Discretizing coarsely causes jerky, stepped trajectories that shake the 3D-printed PLA/PETG links and heat up the STS3215 gearboxes.
- Small approximation errors in $Q_w(s, a)$ can abruptly flip the winning $\arg\max$ joint direction, causing violent oscillations on the 12V follower bus.

**Policy Search** skips the $\arg\max$ bottleneck entirely. Instead of deriving a policy indirectly from values, we parameterize a continuous stochastic controller directly—for example, a 6-DOF multivariate Gaussian $\pi_\theta(a \mid s) = \mathcal{N}(\mu_\theta(s), \Sigma)$—and adjust $\theta$ smoothly via gradient ascent on expected task return $J(\theta)$. This direct parameterization is the mathematical foundation behind modern LeRobot continuous-control algorithms (REINFORCE, PPO, SAC, and HIL-SERL).

---

## 2. Core Theory & Mathematics

### 2.0 Bridge from Model-Based RL: Simulation Lemma & the Reality Gap

In Module 12, we learned transition dynamics $\hat{P}(s' \mid s, a)$ from interaction tuples $\{s, a, s'\}$—for example via empirical indicator counts $\hat{P}(s' \mid s, a) = \frac{\sum_i \mathbb{I}(s_i=s,\, a_i=a,\, s'_i=s')}{\sum_i \mathbb{I}(s_i=s,\, a_i=a)}$, least-squares, or maximum likelihood—and planned using Value Iteration, Policy Iteration, LQR, Q-planning, Dyna-Q, decision-time Rollout Planning (averaging simulated trajectories from the current state without fitting a full $V$), or Monte-Carlo Tree Search (accumulating tree value estimates). When raw states are unobserved (a POMDP, such as camera-only manipulation), **Hafner et al. (2019)** (*"Learning Latent Dynamics for Planning from Pixels"*, ICML / PlaNet) showed that a recurrent latent dynamics model can infer a compact latent state and plan directly in latent space.

However, planning on an estimated dynamics model $\hat{M}$ exposes a fundamental bottleneck formalized by the **Simulation Lemma**. Suppose we step in the true dynamics $M$ for one step and then roll out in the simulator $\hat{M}$: at each single step the action distribution $\pi(a \mid s)$ is identical, and only the next-state distribution differs. Applying this one-step recursion across horizon $T$ yields a telescoping bound on the performance gap between the simulator value $V_{\hat{M}}^\pi(s_0)$ and real-world value $V_M^\pi(s_0)$:

$$V_M^\pi(s_0) - V_{\hat{M}}^\pi(s_0) = \sum_{t=0}^{T-1} \mathbb{E}_{s_t, a_t \sim M, \pi}\!\Big[\mathbb{E}_{s'_{t+1} \sim P_M(\cdot \mid s_t, a_t)}\big[V_{\hat{M}}^\pi(s'_{t+1})\big] - \mathbb{E}_{\hat{s}'_{t+1} \sim P_{\hat{M}}(\cdot \mid s_t, a_t)}\big[V_{\hat{M}}^\pi(\hat{s}'_{t+1})\big]\Big]$$

Thus, policy performance mismatch is bounded by the total model disagreement measured along the real trajectory (compounding quadratically with horizon $O(H^2 \epsilon_{\text{model}})$ or $(1-\gamma)^{-2} \epsilon_{\text{model}}$ in the worst case). On physical robots like the SO-101, closing this **reality gap** requires fine-tuning, progressive neural networks, improved system identification (e.g., calibrating Feetech STS3215 friction and backlash), or dynamics randomization. Even then, both model-based planners and model-free value methods suffer when we extract a policy indirectly from a value function $\arg\max_a Q(s, a)$—motivating direct **Policy Search**.

### 2.1 Problems with Policy-from-Value

Extracting a greedy or $\varepsilon$-greedy policy $\pi(s) = \arg\max_{a \in \mathcal{A}} Q_w(s, a)$ suffers from three structural failures in robotics:

1. **Intractable $\arg\max$ over Continuous or Large Action Spaces:** Evaluating $\max_{a \in \mathbb{R}^6} Q_w(s, a)$ at every control step requires solving a separate non-convex optimization problem inside the $20\text{ Hz}$ real-time loop.
2. **Inability to Represent Stochastic Optimal Policies (Feature Aliasing):** When observations are incomplete or features alias distinct physical states, the best policy may be *inherently stochastic*. Consider the aliased 3-state corridor from `L13_policy_search.pdf` (States $S_1, S_2, S_3$ with goal to the right of $S_3$, reward $-1$/step, actions `left`/`right`, where action effects are reversed in $S_2$: `left` moves right to $S_3$ and `right` moves left to $S_1$). If linear features depend only on action, $\phi(s, \text{right}) = [1, 0]^\top$ and $\phi(s, \text{left}) = [0, 1]^\top$, then:
   $$Q_w(s, a) = w^\top \phi(s, a) = \begin{cases} w_{\text{right}} & \text{if } a = \text{right} \\ w_{\text{left}} & \text{if } a = \text{left} \end{cases}$$
   If $w_{\text{right}} > w_{\text{left}}$, deterministic $\arg\max$ chooses `right` everywhere and oscillates endlessly between $S_1$ and $S_2$ ($V(S_1) = -\infty$); even $\varepsilon$-greedy with small $\varepsilon$ escapes $S_2$ with probability $\varepsilon/2$ per step, giving poor return $-\Theta(1/\varepsilon)$ (e.g., $V(S_1) = -82.11$ at $p = 0.05$ or $-44.21$ at $p = 0.95$). By contrast, a stochastic parameterized policy $\pi(\text{right} \mid s) = p \in (0, 1)$ reliably traverses the corridor, achieving $V(S_1) = -12.00$ at $p = 0.50$ and optimal return $V(S_1) = -11.66$ at $p^* \approx 0.5858$! On the SO-101, visual occlusion of the `gripper` behind a target cube creates similar state aliasing.
3. **Dramatic Policy Oscillations from Small Value Changes (Wen Sun):** Because $\arg\max$ is a discontinuous step operator, an infinitesimal change in $Q_w(s, a_1)$ vs. $Q_w(s, a_2)$ near a decision boundary can flip the chosen action completely from one update to the next—abruptly shifting the state visitation distribution $d^\pi(s)$ and inducing violent policy chattering.

### 2.2 Parameterized Policy $\pi_\theta(a \mid s)$ & Policy Objectives $J(\theta)$

In **Policy-Based RL** (following David Silver's formulation), we directly parameterize a conditional action distribution $a \sim \pi_\theta(s)$—written $p(a \mid s, \theta)$ or $\pi_\theta(a \mid s)$—with parameter vector $\theta \in \mathbb{R}^n$:

$$\pi_\theta(a \mid s) = \mathbb{P}(A_t = a \mid S_t = s; \theta)$$

How do we measure the quality of $\theta$? Depending on the task structure, we maximize one of three standard objective functions $J(\theta)$:

1. **Episodic tasks (start-state value, undiscounted or discounted):**
   $$J_1(\theta) = V^{\pi_\theta}(s_0) = \mathbb{E}_{\pi_\theta}\!\left[\sum_{t=0}^{T-1} \gamma^t R_{t+1} \;\middle|\; S_0 = s_0\right]$$
2. **Continuing tasks (average value under stationary distribution $d^{\pi_\theta}(s)$):**
   $$J_{\text{avV}}(\theta) = \sum_{s \in \mathcal{S}} d^{\pi_\theta}(s)\, V^{\pi_\theta}(s)$$
3. **Continuing tasks (average reward per timestep; Sutton & Barto §10.4):**
   $$J_{\text{avR}}(\theta) = \sum_{s \in \mathcal{S}} d^{\pi_\theta}(s) \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s)\, R_s^a$$

> **Why Sutton & Barto §10.4 Deprecates the Discounted Setting for Continuing Function Approximation:** In continuing tasks without a privileged start state $s_0$, discounting weights transient early steps differently from long-run steady-state behavior. Under an ergodic Markov chain with stationary distribution $d^{\pi_\theta} = d^{\pi_\theta} P^{\pi_\theta}$, multiplying the Bellman equation $V^{\pi_\theta}(s) = R^{\pi_\theta}(s) + \gamma \sum_{s'} P^{\pi_\theta}(s' \mid s) V^{\pi_\theta}(s')$ by $d^{\pi_\theta}(s)$ and summing over $s$ yields $(1 - \gamma)\, J_{\text{avV}}(\theta) = J_{\text{avR}}(\theta)$—meaning average reward per timestep $J_{\text{avR}}(\theta)$ captures steady-state performance directly without arbitrary $\gamma$ distortion.

### 2.3 Policy Optimization Landscape: Gradient-Free vs. Policy Gradient

To maximize $J(\theta)$ over $\theta \in \mathbb{R}^n$, we have two broad families:

- **Gradient-Free (Black-Box) Optimization:** Hill climbing, Nelder-Mead Simplex, Genetic Algorithms, Cross-Entropy Method (CEM), Covariance Matrix Adaptation (CMA-ES), and **Evolution Strategies (ES)** (Salimans et al., 2017 / OpenAI ES, which rivaled standard RL on Atari and MuJoCo when massively parallelized). These methods sample candidate parameter vectors $\theta_i \sim \mathcal{N}(\mu, \Sigma)$, evaluate full-episode returns, and refit $\mu, \Sigma$ toward top-performing perturbations. They work for *any* policy parameterization (including non-differentiable controllers), but are typically sample inefficient and require higher outcome variability across rollouts to distinguish good directions.
- **Policy Gradient Ascent:** Update parameters along the ascent direction:
  $$\theta_{k+1} = \theta_k + \alpha \nabla_\theta J(\theta_k)$$
  Because $J(\theta)$ is generally **non-concave** in $\theta$ (due to nonlinear kinematics, multi-step products of action probabilities, and neural network layers), gradient ascent is guaranteed to converge to a **local maximum** (or stationary point)—global optimality is guaranteed *only* if $J(\theta)$ is concave in $\theta$.

### 2.4 Finite Differences Policy Gradient

Before deriving analytic gradients, the simplest way to estimate $\nabla_\theta J(\theta)$ is **finite differences**: perturb each parameter coordinate $\theta_k$ ($k = 1, \dots, n$) by a small step $\epsilon > 0$ along unit vector $e_k$:

$$\text{Forward: } \frac{\partial J(\theta)}{\partial \theta_k} \approx \frac{J(\theta + \epsilon e_k) - J(\theta)}{\epsilon}, \qquad \text{Central: } \frac{\partial J(\theta)}{\partial \theta_k} \approx \frac{J(\theta + \epsilon e_k) - J(\theta - \epsilon e_k)}{2\epsilon}$$

- **Bias–Variance Trade-Off & Common Random Numbers (CRN):** By Taylor expansion, forward differences suffer $O(\epsilon)$ truncation bias, whereas central differences cancel the quadratic error term down to $O(\epsilon^2)$ bias. However, both suffer from return noise $\sigma_R$ amplified by $1/\epsilon$, giving estimator variance $\propto \sigma_R^2 / \epsilon^2$. To prevent noise from dominating, practitioners average over many rollouts or reduce randomness via **Common Random Numbers (CRN)**—evaluating $\theta + \epsilon e_k$ and $\theta - \epsilon e_k$ under the exact same random seed so shared stochastic disturbances cancel.
- **Strengths & Robotics Case Study — Kohl & Stone (2004):** Works for arbitrary, non-differentiable policies. **Kohl & Stone (ICRA 2004)** famously used finite-difference policy gradient to optimize a 12-parameter elliptical gait generator on physical Sony AIBO quadrupeds—demonstrating a crucial robotics lesson: optimizing for **speed only** yielded fast but unstable gaits, whereas optimizing for **speed and stability** converged cleanly to reliable locomotion (mirroring the SO-101 trade-off between reaching speed and `table_collision` / servo load penalties).
- **Weaknesses:** Requires $n + 1$ (forward) or $2n$ (central) policy evaluations *per gradient step*. For a 6-DOF SO-101 neural policy with $n = 50{,}000$ weights, a single update would require $100{,}000$ rollouts!

### 2.5 Differentiable Policy Classes

To compute gradients *analytically* without perturbing every weight, $\pi_\theta(a \mid s)$ must be differentiable with respect to $\theta$:

- **Discrete Actions — Softmax Policy:** Using linear features $f_\theta(s, a) = \phi(s, a)^\top \theta$ (analogous to a multi-class classifier) or a neural network logit $f_\theta(s, a)$:
  $$\pi_\theta(a \mid s) = \frac{\exp\big(f_\theta(s, a)\big)}{\sum_{a' \in \mathcal{A}} \exp\big(f_\theta(s, a')\big)}$$
  Taking the logarithm gives $\log \pi_\theta(a \mid s) = f_\theta(s, a) - \log \sum_{a'} \exp(f_\theta(s, a'))$. Differentiating via the chain rule yields:
  $$\nabla_\theta \log \pi_\theta(a \mid s) = \nabla_\theta f_\theta(s, a) - \sum_{a' \in \mathcal{A}} \frac{\exp(f_\theta(s, a'))}{\sum_{a''} \exp(f_\theta(s, a''))}\, \nabla_\theta f_\theta(s, a') = \nabla_\theta f_\theta(s, a) - \mathbb{E}_{a' \sim \pi_\theta(\cdot \mid s)}\!\big[\nabla_\theta f_\theta(s, a')\big]$$
  In the linear case $f_\theta(s, a) = \phi(s, a)^\top \theta$, this simplifies to the observed feature minus the policy-expected feature:
  $$\nabla_\theta \log \pi_\theta(a \mid s) = \phi(s, a) - \mathbb{E}_{a' \sim \pi_\theta(\cdot \mid s)}\!\big[\phi(s, a')\big]$$
- **Continuous Actions — Gaussian Policy (SO-101 Standard):** For $a \in \mathbb{R}^d$ (with $d=6$ on SO-101), let the mean be $\mu_\theta(s)$ (e.g., $\theta^\top \phi(s)$ or a neural net) and diagonal covariance $\Sigma = \operatorname{diag}(\sigma_1^2, \dots, \sigma_d^2)$ parameterized by log-standard-deviations $\psi_j = \log \sigma_j$:
  $$\pi_{\theta,\psi}(a \mid s) = \frac{1}{(2\pi)^{d/2}|\Sigma|^{1/2}} \exp\!\left(-\frac{1}{2}(a - \mu_\theta(s))^\top \Sigma^{-1} (a - \mu_\theta(s))\right)$$
  Taking the logarithm gives $\log \pi_{\theta,\psi}(a \mid s) = -\frac{1}{2}(a - \mu_\theta(s))^\top \Sigma^{-1} (a - \mu_\theta(s)) - \sum_{j=1}^d \psi_j - \frac{d}{2}\log(2\pi)$. Differentiating with respect to **both** mean parameters $\theta$ and log-scale parameters $\psi_j$ gives:
  $$\nabla_\theta \log \pi_{\theta,\psi}(a \mid s) = \nabla_\theta \mu_\theta(s)\, \Sigma^{-1}\big(a - \mu_\theta(s)\big), \qquad \frac{\partial \log \pi_{\theta,\psi}(a \mid s)}{\partial \psi_j} = \frac{\big(a_j - \mu_{\theta,j}(s)\big)^2}{\sigma_j^2} - 1$$
  Notice the intuitive behavior of the variance score: if a high-reward action lands *close* to the mean ($|a_j - \mu_j| < \sigma_j$), the score is negative and tightens $\sigma_j$; if it lands *far* from the mean ($|a_j - \mu_j| > \sigma_j$), it widens $\sigma_j$ to encourage exploration. For a linear mean $\mu_\theta(s) = W \phi(s)$ with isotropic variance $\Sigma = \sigma^2 I_d$, the mean score simplifies to the outer product $\nabla_W \log \pi_W(a \mid s) = \frac{1}{\sigma^2}(a - W\phi(s))\,\phi(s)^\top$.

- **Zero-Mean Score Identity (Fundamental Lemma):** For *any* smooth normalized policy $\pi_\theta(a \mid s)$ whose support does not depend on $\theta$, the expected score function is identically zero:
  $$\mathbb{E}_{a \sim \pi_\theta(\cdot \mid s)}\!\big[\nabla_\theta \log \pi_\theta(a \mid s)\big] = \int \pi_\theta(a \mid s) \frac{\nabla_\theta \pi_\theta(a \mid s)}{\pi_\theta(a \mid s)}\, da = \nabla_\theta \int \pi_\theta(a \mid s)\, da = \nabla_\theta 1 = \mathbf{0}$$

### 2.6 The Likelihood Ratio Trick & Score Function

Consider a trajectory $\tau = (s_0, a_0, r_0, \dots, s_{T-1}, a_{T-1}, r_{T-1}, s_T)$ with total return $R(\tau) = \sum_{t=0}^{T-1} r_t$. Its probability under $\pi_\theta$ (following Pieter Abbeel's derivation) is:

$$P(\tau \mid \theta) = \mu_0(s_0) \prod_{t=0}^{T-1} \pi_\theta(a_t \mid s_t)\, P(s_{t+1} \mid s_t, a_t)$$

We want $\nabla_\theta J(\theta) = \nabla_\theta \sum_\tau P(\tau \mid \theta) R(\tau)$. Notice that $R(\tau)$ does **not** depend directly on $\theta$, and we cannot differentiate $P(\tau \mid \theta)$ directly if the environment dynamics $P(s_{t+1} \mid s_t, a_t)$ are unknown. Applying the **Likelihood Ratio Trick** (multiply and divide by $P(\tau \mid \theta)$, using $\nabla_\theta \log P = \frac{\nabla_\theta P}{P}$):

$$\begin{aligned}
\nabla_\theta J(\theta) &= \sum_{\tau} \nabla_\theta P(\tau \mid \theta)\, R(\tau) \\
&= \sum_{\tau} P(\tau \mid \theta)\, \frac{\nabla_\theta P(\tau \mid \theta)}{P(\tau \mid \theta)}\, R(\tau) \\
&= \sum_{\tau} P(\tau \mid \theta)\, \nabla_\theta \log P(\tau \mid \theta)\, R(\tau) \\
&= \mathbb{E}_{\tau \sim P(\cdot \mid \theta)}\!\Big[\nabla_\theta \log P(\tau \mid \theta)\, R(\tau)\Big]
\end{aligned}$$

**Equivalent Importance Sampling Derivation:** The exact same identity arises by rewriting $J(\theta)$ as an expectation under a fixed sampling policy $\theta_{\text{old}}$ via importance sampling:

$$J(\theta) = \mathbb{E}_{\tau \sim P(\cdot \mid \theta_{\text{old}})}\!\left[\frac{P(\tau \mid \theta)}{P(\tau \mid \theta_{\text{old}})}\, R(\tau)\right] \implies \left.\nabla_\theta J(\theta)\right|_{\theta=\theta_{\text{old}}} = \mathbb{E}_{\tau \sim P(\cdot \mid \theta_{\text{old}})}\!\left[\frac{\nabla_\theta P(\tau \mid \theta_{\text{old}})}{P(\tau \mid \theta_{\text{old}})}\, R(\tau)\right] = \mathbb{E}_{\tau \sim P(\cdot \mid \theta_{\text{old}})}\!\Big[\nabla_\theta \log P(\tau \mid \theta_{\text{old}})\, R(\tau)\Big]$$

This importance-sampling view generalizes directly to off-policy policy gradients and the TRPO/PPO surrogate objectives studied in Module 15.

Now expand $\log P(\tau \mid \theta)$:

$$\log P(\tau \mid \theta) = \log \mu_0(s_0) + \sum_{t=0}^{T-1} \log \pi_\theta(a_t \mid s_t) + \sum_{t=0}^{T-1} \log P(s_{t+1} \mid s_t, a_t)$$

Because neither $\mu_0(s_0)$ nor the physical transition dynamics $P(s_{t+1} \mid s_t, a_t)$ depend on $\theta$, their gradients vanish identically! We obtain:

$$\nabla_\theta \log P(\tau \mid \theta) = \sum_{t=0}^{T-1} \underbrace{\nabla_\theta \log \pi_\theta(a_t \mid s_t)}_{\text{Score Function}}$$

> **Regularity Edge Case (Support & Action Clipping):** Interchanging $\nabla_\theta$ with $\sum_\tau$ (or $\int d\tau$) requires that the support $\{a : \pi_\theta(a \mid s) > 0\}$ not vary discontinuously with $\theta$. If hard clipping $\operatorname{clip}(a, -1, 1)$ were folded into the policy's probability density itself, boundary mass would create non-differentiable Dirac spikes. Keeping $\pi_\theta(a \mid s)$ as an unconstrained Gaussian and applying joint-limit clipping inside the environment dynamics $P(s' \mid s, a)$ (as in `SO101SimEnv`) keeps the score function exact.

**Do we need a transition model to compute $\nabla_\theta J(\theta)$? No!** Given $m$ sampled trajectories $\{\tau^{(i)}\}_{i=1}^m$, the unbiased empirical Likelihood Ratio Policy Gradient estimator is:

$$\hat{g} = \frac{1}{m} \sum_{i=1}^{m} R(\tau^{(i)}) \sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta\big(a_t^{(i)} \mid s_t^{(i)}\big)$$

### 2.7 Visualizing the Policy Gradient

What does $\theta \leftarrow \theta + \alpha \hat{g}$ actually do geometrically (Emma Brunskill's intuition)?
- Every term $\nabla_\theta \log \pi_\theta(a_t^{(i)} \mid s_t^{(i)})$ points in the direction in parameter space that increases the log-probability of sampling action $a_t^{(i)}$ at state $s_t^{(i)}$.
- Multiplying by $R(\tau^{(i)})$ weights each trajectory's score vector by **how good the trajectory was**:
  - High positive $R(\tau^{(i)})$ pulls $\theta$ strongly toward increasing $\log P(\tau^{(i)} \mid \theta)$.
  - Negative $R(\tau^{(i)})$ pushes $\theta$ *away* from $\tau^{(i)}$, suppressing poor joint motions.
- **Reward-Shift Variance Edge Case:** Notice that if all returns are strictly positive (e.g., shifting rewards by $+C$), the estimator pushes *up* the log-probability of every sampled trajectory proportionally to $R(\tau^{(i)})$, relying on relative magnitude differences to normalize probabilities—which inflates gradient variance and motivates subtracting a baseline (Module 14).

```mermaid
flowchart LR
    P["Gaussian Policy pi_theta(a | q)"] -->|"Sample m rollouts tau^(i)"| E["SO-101 Arm / SO101SimEnv"]
    E -->|"Collect states, actions, return R(tau^(i))"| S["Score Function: sum_t grad_theta log pi_theta(a_t | s_t)"]
    S -->|"Weight by trajectory quality R(tau^(i))"| G["Empirical Gradient g_hat = (1/m) sum_i R(tau^(i)) * Score(tau^(i))"]
    G -->|"Ascent: theta <- theta + alpha * g_hat"| P
```

### 2.8 The Policy Gradient Theorem (Finite & Infinite Horizon)

The **Policy Gradient Theorem** (Sutton et al., 2000) generalizes the likelihood ratio derivation from noisy whole-trajectory returns $R(\tau)$ to exact step-wise **action-values** $Q^{\pi_\theta}(s, a)$ under the current policy:

- **Infinite-Horizon Discounted Setting** (with normalized discounted state-occupancy distribution $d^{\pi_\theta}(s) = (1-\gamma)\sum_{t=0}^{\infty} \gamma^t \mathbb{P}(S_t = s \mid S_0 = s_0, \pi_\theta)$, or unnormalized $\eta(s) = \frac{1}{1-\gamma} d^{\pi_\theta}(s)$ absorbing the constant factor $\frac{1}{1-\gamma}$):
  $$\nabla_\theta J(\theta) \propto \mathbb{E}_{s \sim d^{\pi_\theta},\; a \sim \pi_\theta(\cdot \mid s)}\!\Big[\nabla_\theta \log \pi_\theta(a \mid s)\, Q^{\pi_\theta}(s, a)\Big] = \sum_{s \in \mathcal{S}} d^{\pi_\theta}(s) \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s)\, \nabla_\theta \log \pi_\theta(a \mid s)\, Q^{\pi_\theta}(s, a)$$
  (specifically $\nabla_\theta V^{\pi_\theta}(s_0) = \frac{1}{1-\gamma}\,\mathbb{E}_{s \sim d^{\pi_\theta}, a \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(a \mid s)\, Q^{\pi_\theta}(s, a)]$).
- **Finite-Horizon Setting** (for horizon $T$):
  $$\nabla_\theta J(\theta) = \sum_{t=0}^{T-1} \mathbb{E}_{s_t, a_t \sim \pi_\theta}\!\Big[\nabla_\theta \log \pi_\theta(a_t \mid s_t)\, Q_t^{\pi_\theta}(s_t, a_t)\Big]$$

**Proof Sketch (Two Views):**
1. *Infinite-Horizon Bellman Unrolling (Sutton et al., 2000):* Differentiating $V^{\pi_\theta}(s) = \sum_a \pi_\theta(a \mid s) Q^{\pi_\theta}(s, a)$ with the product rule gives:
   $$\nabla_\theta V^{\pi_\theta}(s) = \sum_a \Big[\nabla_\theta \pi_\theta(a \mid s)\, Q^{\pi_\theta}(s, a) + \pi_\theta(a \mid s)\, \gamma \sum_{s'} P(s' \mid s, a)\, \nabla_\theta V^{\pi_\theta}(s')\Big]$$
   Unrolling $\nabla_\theta V^{\pi_\theta}(s')$ recursively over $t = 0, 1, 2, \dots$ replaces the second term with discounted multi-step transition probabilities $\sum_{t=0}^\infty \gamma^t \mathbb{P}(S_t = x \mid S_0 = s_0, \pi_\theta)$, yielding $\sum_x \eta(x) \sum_a \pi_\theta(a \mid x) \nabla_\theta \log \pi_\theta(a \mid x) Q^{\pi_\theta}(x, a)$ without ever differentiating $P(s' \mid s, a)$.
2. *Finite-Horizon Causality Reduction:* Starting from the Likelihood Ratio gradient $\mathbb{E}\big[\sum_{t=0}^{T-1} \nabla_\theta \log \pi_\theta(a_t \mid s_t) \sum_{k=0}^{T-1} r_k\big]$, split $\sum_{k=0}^{T-1} r_k = \sum_{k=0}^{t-1} r_k + \sum_{k=t}^{T-1} r_k$. Past rewards $r_k$ ($k < t$) are measurable before $a_t$ is sampled, so by the Zero-Mean Score Identity conditioned on the history $(s_0, a_0, \dots, s_t)$, $\mathbb{E}_{a_t \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(a_t \mid s_t) \sum_{k=0}^{t-1} r_k] = 0$. The remaining future return $\sum_{k=t}^{T-1} r_k$ has conditional expectation $Q_t^{\pi_\theta}(s_t, a_t)$ given $(s_t, a_t)$.

Notice the practical message: we want to slowly nudge $\pi_\theta$ so that probability mass shifts onto actions with large $Q^{\pi_\theta}(s, a)$—even when the transition model $P(s' \mid s, a)$ is unknown or non-differentiable! In **Module 14**, we turn this theorem into **REINFORCE** (with reward-to-go and variance-reducing baselines) and **Actor-Critic** methods that learn $\hat{Q}_w(s, a)$.

---

## 3. Worked SO-101 Examples

### Example 1 — SO-101 Problem Formulation (6-DOF Gaussian Reaching Policy)

Consider tabletop target reaching on `SO101SimEnv` without solving inverse kinematics or taking $\arg\max$ over $\mathbb{R}^6$:

- **State ($s_t \in \mathbb{R}^{18}$):** $s_t = [q_t,\; \dot{q}_t,\; p_{\text{ee}}(q_t),\; p_{\text{target}} - p_{\text{ee}}(q_t)]^\top$, where $q_t \in \mathbb{R}^6$ indexes `[shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]`.
- **Action ($a_t \in [-1, 1]^6$):** Normalized joint position increments scaled by `step_scale = 0.06` rad/step ($q_{t+1} = \operatorname{clip}(q_t + 0.06\, a_t,\; q_{\text{low}}, q_{\text{high}})$).
- **Parameterized Policy:** A linear-Gaussian policy over 4-D task features $\phi(s_t) = \big[(p_{\text{target}} - p_{\text{ee}})/0.25,\; 1.0\big]^\top \in \mathbb{R}^4$:
  $$\pi_W(a_t \mid s_t) = \mathcal{N}\!\left(W\phi(s_t),\; \sigma^2 I_6\right), \quad W \in \mathbb{R}^{6 \times 4}\text{ ($n = 24$ parameters)}$$
- **Reward & Constraints:** Per step at $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$):
  $$r_t = -\|p_{\text{ee}} - p_{\text{target}}\|_2 - 0.02\|a_t\|_2^2 - 1.0\,\mathbb{I}[z_{\text{ee}} < 0.015\text{ m}] + 5.0\,\mathbb{I}[\|p_{\text{ee}} - p_{\text{target}}\|_2 < 0.025\text{ m}]$$
  subject to joint limits `JOINT_LOW` / `JOINT_HIGH` and the $z \ge 0.015\text{ m}$ tabletop safety floor.

---

### Example 2 — Step-by-Step Numerical Walkthrough

To see the Likelihood Ratio update by hand, consider controlling a 2-joint planar slice of the SO-101—`shoulder_lift` ($q_1$) and `elbow_flex` ($q_2$)—with fixed Gaussian exploration $\sigma = 0.04\text{ rad}$ ($\sigma^2 = 0.0016\text{ rad}^2$) and mean action $\theta = [\theta_{\text{lift}}, \theta_{\text{elbow}}]^\top$:

$$\pi_\theta(a \mid q) = \mathcal{N}(\theta,\; 0.0016\, I_2), \qquad \nabla_\theta \log \pi_\theta(a \mid q) = \frac{a - \theta}{\sigma^2} = \frac{a - \theta}{0.0016}$$

Start at $\theta^{(0)} = [0.00,\; 0.00]^\top\text{ rad}$ with learning rate $\alpha = 0.001$, and sample $m = 2$ trajectories of length $T = 2$:

1. **Trajectory $\tau^{(1)}$** (reaches smoothly toward the target):
   - $t=0$: $a_0^{(1)} = [+0.04,\; -0.02]^\top\text{ rad}$, $t=1$: $a_1^{(1)} = [+0.03,\; -0.01]^\top\text{ rad}$, total return $R(\tau^{(1)}) = +0.80$.
   - Trajectory score:
     $$\sum_{t=0}^{1} \nabla_\theta \log \pi_{\theta^{(0)}}\big(a_t^{(1)}\big) = \frac{[0.04 + 0.03,\; -0.02 - 0.01]^\top}{0.0016} = \frac{[+0.07,\; -0.03]^\top}{0.0016} = [+43.75,\; -18.75]^\top$$
   - Return-weighted contribution: $0.80 \cdot [+43.75,\; -18.75]^\top = [+35.0,\; -15.0]^\top$.

2. **Trajectory $\tau^{(2)}$** (moves away from target, incurring negative return):
   - $t=0$: $a_0^{(2)} = [-0.04,\; +0.02]^\top\text{ rad}$, $t=1$: $a_1^{(2)} = [-0.02,\; +0.03]^\top\text{ rad}$, total return $R(\tau^{(2)}) = -0.40$.
   - Trajectory score:
     $$\sum_{t=0}^{1} \nabla_\theta \log \pi_{\theta^{(0)}}\big(a_t^{(2)}\big) = \frac{[-0.04 - 0.02,\; +0.02 + 0.03]^\top}{0.0016} = \frac{[-0.06,\; +0.05]^\top}{0.0016} = [-37.50,\; +31.25]^\top$$
   - Return-weighted contribution: $(-0.40) \cdot [-37.50,\; +31.25]^\top = [+15.0,\; -12.50]^\top$.

3. **Empirical Policy Gradient & Parameter Update:**
   $$\hat{g} = \frac{1}{2}\Big([+35.0,\; -15.0]^\top + [+15.0,\; -12.50]^\top\Big) = [+25.0,\; -13.75]^\top$$
   $$\theta^{(1)} = \theta^{(0)} + \alpha \hat{g} = [0.00,\; 0.00]^\top + 0.001\,[+25.0,\; -13.75]^\top = [+0.025,\; -0.01375]^\top\text{ rad}$$

4. **Check Log-Probability Shift:** For action $a_0^{(1)} = [+0.04, -0.02]^\top$, $\log \pi_\theta(a_0^{(1)}) = -\frac{1}{2\sigma^2}\|a_0^{(1)} - \theta\|_2^2 - \ln(2\pi\sigma^2)$ rises from **$3.975$** nats at $\theta^{(0)}$ to **$4.517$** nats at $\theta^{(1)}$ ($e^{0.542} \approx 1.72\times$ higher density), while $\log \pi_\theta(a_0^{(2)})$ drops from **$3.975$** to **$2.924$** nats!

---

### Example 3 — Runnable Python Implementation (6-DOF Likelihood Ratio Policy Gradient)

Save and run this self-contained NumPy script to train a 6-DOF linear-Gaussian policy directly on `SO101SimEnv` using the Likelihood Ratio Policy Gradient (exact joint convention from `so101-guide.md`):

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
    pan, lift, elbow, wrist_f, _, _ = q
    l1, l2, l3, z0 = (
        LINK_LENGTHS["upper_arm"], LINK_LENGTHS["forearm"],
        LINK_LENGTHS["wrist_to_tip"], LINK_LENGTHS["base_height"],
    )
    t1, t2, t3 = lift, lift + elbow, lift + elbow + wrist_f
    r = l1 * np.sin(t1) + l2 * np.sin(t2) + l3 * np.sin(t3)
    z = z0 + l1 * np.cos(t1) + l2 * np.cos(t2) + l3 * np.cos(t3)
    return np.array([r * np.cos(pan), r * np.sin(pan), z], dtype=np.float64)


class SO101SimEnv:
    def __init__(self, max_steps: int = 40, step_scale: float = 0.06, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.max_steps, self.step_scale = max_steps, step_scale
        self.q = np.zeros(6)
        self.q_dot = np.zeros(6)
        self.target = np.array([0.24, 0.08, 0.04])
        self.steps = 0

    def reset(self, target=None):
        self.q = np.array([0.0, 0.35, 0.75, 0.45, 0.0, 1.20], dtype=np.float64)
        self.q_dot = np.zeros(6)
        self.target = np.array(target if target is not None else [0.24, 0.08, 0.04], dtype=np.float64)
        self.steps = 0
        return self._obs(), {"ee_pos": so101_forward_kinematics(self.q)}

    def _obs(self):
        ee = so101_forward_kinematics(self.q)
        return np.concatenate([self.q, self.q_dot, ee, self.target - ee])

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        prev_q = self.q.copy()
        next_q = np.clip(self.q + self.step_scale * action, JOINT_LOW, JOINT_HIGH)
        ee_try = so101_forward_kinematics(next_q)
        table_collision = ee_try[2] < 0.015
        if table_collision:
            next_q[1:4] = prev_q[1:4]
        self.q_dot = (next_q - prev_q) / 0.05
        self.q = next_q
        self.steps += 1
        ee = so101_forward_kinematics(self.q)
        dist = float(np.linalg.norm(ee - self.target))
        reward = -dist - 0.02 * float(np.sum(action ** 2)) - (1.0 if table_collision else 0.0)
        reached = dist < 0.025
        if reached:
            reward += 5.0
        return self._obs(), reward, reached, self.steps >= self.max_steps, {"dist": dist}


def features(obs: np.ndarray) -> np.ndarray:
    return np.concatenate([obs[15:18] / 0.25, [1.0]])  # 4-D task error + bias


def rollout(env: SO101SimEnv, W: np.ndarray, sigma: float, rng, target, deterministic=False):
    obs, _ = env.reset(target=target)
    phis, actions, rewards = [], [], []
    done = False
    while not done:
        phi = features(obs)
        mu = W @ phi
        a = mu if deterministic else mu + sigma * rng.standard_normal(6)
        obs, r, term, trunc, info = env.step(a)
        phis.append(phi)
        actions.append(a)
        rewards.append(r)
        done = term or trunc
    return phis, actions, float(np.sum(rewards)), info["dist"]


def train_likelihood_ratio_pg():
    rng = np.random.default_rng(0)
    env = SO101SimEnv(max_steps=40, seed=0)
    W = np.zeros((6, 4), dtype=np.float64)
    sigma, lr, batch_m = 0.35, 0.002, 16
    target = np.array([0.24, 0.08, 0.04])

    for it in range(1, 151):
        grad_W = np.zeros_like(W)
        batch_returns = []
        for _ in range(batch_m):
            phis, acts, R, _ = rollout(env, W, sigma, rng, target)
            batch_returns.append(R)
            score = np.zeros_like(W)
            for phi, a in zip(phis, acts):
                score += np.outer((a - W @ phi) / (sigma ** 2), phi)
            grad_W += score * R
        W += lr * (grad_W / batch_m)

        if it in (1, 25, 50, 100, 150):
            _, _, eval_R, eval_dist = rollout(env, W, sigma, rng, target, deterministic=True)
            print(
                f"Iter {it:3d} | Mean Return: {np.mean(batch_returns):6.2f} "
                f"| Eval Return: {eval_R:6.2f} | Final Dist: {eval_dist*100:5.2f} cm"
            )

    print("Learned mean action weights for [dx, dy, dz, bias]:")
    for name, row in zip(JOINT_NAMES, W):
        print(f"  {name:14s}: {np.round(row, 3)}")


if __name__ == "__main__":
    train_likelihood_ratio_pg()
```

Observed output from running this exact loop (`150` iterations $\times 16$ episodes = `2,400` episodes total):

```text
Iter   1 | Mean Return: -11.36 | Eval Return: -11.82 | Final Dist: 32.37 cm
Iter  25 | Mean Return:  -8.70 | Eval Return:  -8.28 | Final Dist: 16.33 cm
Iter  50 | Mean Return:  -5.46 | Eval Return:  -4.96 | Final Dist:  4.33 cm
Iter 100 | Mean Return:   0.56 | Eval Return:   3.13 | Final Dist:  2.20 cm
Iter 150 | Mean Return:   0.85 | Eval Return:   3.46 | Final Dist:  2.46 cm
```

By iteration 100 (`1,600` episodes), the continuous 6-DOF Gaussian policy closes the reach error from `32.37 cm` down to `2.20 cm` and captures the `+5.0` target-reached bonus—without ever computing an $\arg\max$ over $\mathbb{R}^6$ or differentiating `so101_forward_kinematics`.

---

### Example 4 — Algorithm Comparison & LeRobot Case Study: Finite Differences vs. Likelihood Ratio PG

Suppose we train the same $n = 24$-parameter policy $W \in \mathbb{R}^{6 \times 4}$ on `SO101SimEnv` under an identical budget of **2,400 episodes**, comparing **Central Finite Differences** ($\epsilon = 0.02$, requiring $2n = 48$ episodes per gradient update $\implies 50$ updates) against **Likelihood Ratio Policy Gradient** ($m = 16$ episodes per update $\implies 150$ updates):

| Method (2,400-Episode Budget) | Rollouts / Gradient Step | Updates Completed | Eval Return (Final) | Final EE Error | Behavior on `SO101SimEnv` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Likelihood Ratio PG** ($\sigma=0.35$, $\alpha=0.002$) | $m = 16$ (independent of $n$) | **150** | **$+3.46$** | **$2.46\text{ cm}$** | Reaches `< 2.5 cm` target threshold smoothly |
| **Central Finite Diff — Deterministic** ($\epsilon=0.02$, $\alpha=0.002$) | $2n = 48$ | 50 | $-3.51$ | $6.26\text{ cm}$ | Spikes at update 25 (`-33.58`) when perturbation hits table penalty |
| **Central Finite Diff — Noisy** ($\epsilon=0.02$, $\sigma=0.35$, $\alpha=0.0005$) | $2n = 48$ | 50 | $-14.76$ | $21.67\text{ cm}$ | Return noise divided by $2\epsilon = 0.04$ swamps gradient direction |

**Bridging to LeRobot & `gym_hil`:** Even for a tiny 24-weight linear controller, Finite Differences spends $3\times$ as many episodes per gradient estimate and suffers when discontinuous contact penalties (`table_collision`) or stochastic exploration perturb $R(\theta \pm \epsilon e_k)$. In **LeRobot** (`gym_hil` / HIL-SERL / vision-based policies), neural policies mapping RGB camera frames + 6-DOF `observation.state` to continuous joint actions have $n \sim 10^5\text{–}10^7$ parameters. Finite Differences would need $2 \times 10^6$ physical SO-101 episodes for *one* gradient step—impossible on real hardware. The Likelihood Ratio / Policy Gradient Theorem scales independently of parameter count $n$, making deep continuous control feasible once paired with variance-reduction baselines and critics (Module 14).

---

### Example 5 — Numerical Central Finite-Difference Gradient & Common Random Numbers (12V STS3215 Load Trade-Off)

Consider a 2-parameter SO-101 lifting controller $\theta = [\theta_{\text{lift}}, \theta_{\text{elbow}}]^\top$ commanding `shoulder_lift` ($q_1$) and `elbow_flex` ($q_2$) over $T = 20$ steps at $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$, $1.0\text{ s}$ total) while lifting a $300\text{ g}$ block on the 12V Feetech STS3215 bus. Each episode return combines end-effector reaching progress with a 12V servo torque load penalty $-0.5 \cdot (\tau_{\text{load}} / 1000)$ (where $\tau_{\text{load}} = 800$ corresponds to $80\%$ of $30\text{ kg}\cdot\text{cm}$ stall torque).

Starting at $\theta = [+0.10,\; -0.05]^\top\text{ rad}$ with perturbation $\epsilon = 0.02\text{ rad}$ and learning rate $\alpha = 0.005$:

1. **With Common Random Numbers (CRN, identical environment seed across $\theta \pm \epsilon e_k$):**
   Suppose the underlying deterministic/CRN returns (incorporating reach reward and 12V STS3215 load cost) are:
   - `shoulder_lift` ($k=1$): $J(\theta + 0.02 e_1) = -2.42$, $J(\theta - 0.02 e_1) = -2.74$
   - `elbow_flex` ($k=2$): $J(\theta + 0.02 e_2) = -2.50$, $J(\theta - 0.02 e_2) = -2.62$

   Computing the Central Finite-Difference gradient ($2\epsilon = 0.04$):
   $$\hat{g}_{\text{CRN}, 1} = \frac{-2.42 - (-2.74)}{0.04} = \frac{+0.32}{0.04} = +8.0, \qquad \hat{g}_{\text{CRN}, 2} = \frac{-2.50 - (-2.62)}{0.04} = \frac{+0.12}{0.04} = +3.0$$
   The parameter update moves smoothly toward lower torque load and closer reach:
   $$\theta_{\text{CRN}}^{(1)} = \begin{bmatrix} +0.10 \\ -0.05 \end{bmatrix} + 0.005 \begin{bmatrix} +8.0 \\ +3.0 \end{bmatrix} = \begin{bmatrix} +0.140 \\ -0.035 \end{bmatrix}\text{ rad}$$
   Notice that the step changes $|\Delta \theta_1| = 0.040\text{ rad}$ and $|\Delta \theta_2| = 0.015\text{ rad}$ both stay safely inside the $20\text{ Hz}$ per-step hardware safety clamp ($|\Delta q_i| \le 0.05\text{ rad}$).

2. **Without CRN (Independent Stochastic Rollouts):**
   Now suppose unshared stochastic rollout noise $\eta = [+0.16,\; -0.18,\; -0.14,\; +0.18]^\top$ corrupts the four independent episodes:
   - $\tilde{J}(\theta + 0.02 e_1) = -2.42 + 0.16 = -2.26$, $\tilde{J}(\theta - 0.02 e_1) = -2.74 - 0.18 = -2.92$
   - $\tilde{J}(\theta + 0.02 e_2) = -2.50 - 0.14 = -2.64$, $\tilde{J}(\theta - 0.02 e_2) = -2.62 + 0.18 = -2.44$

   Dividing by $2\epsilon = 0.04$ amplifies the return noise by $25\times$:
   $$\hat{g}_{\text{noisy}, 1} = \frac{-2.26 - (-2.92)}{0.04} = +16.5, \qquad \hat{g}_{\text{noisy}, 2} = \frac{-2.64 - (-2.44)}{0.04} = \frac{-0.20}{0.04} = -5.0$$
   $$\theta_{\text{noisy}}^{(1)} = \begin{bmatrix} +0.10 \\ -0.05 \end{bmatrix} + 0.005 \begin{bmatrix} +16.5 \\ -5.0 \end{bmatrix} = \begin{bmatrix} +0.1825 \\ -0.0750 \end{bmatrix}\text{ rad}$$
   Even though $\eta_2$ was only $\pm 0.18$ return units, dividing by $2\epsilon = 0.04$ **flipped the sign** of the `elbow_flex` gradient from $+3.0$ to $-5.0$—driving `elbow_flex` in the wrong direction while doubling the `shoulder_lift` step!

---

### Example 6 — Numerical Anisotropic Gaussian Score (Mean + $\log\sigma$) & Importance-Sampled Policy Gradient

Consider fine-tuning the 3-DOF distal wrist and jaw joints `[wrist_flex, wrist_roll, gripper]` ($q_3, q_4, q_5$) at $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$) during a grasp-alignment step where the 12V STS3215 servos report loads $\tau_{\text{load}} = [420,\; 180,\; 310]$ (i.e., $42\%$, $18\%$, and $31\%$ of stall torque). Because `wrist_flex` carries the full gripper assembly under gravity while `gripper` needs broader jaw exploration, we use an **anisotropic** diagonal Gaussian policy $\pi_{\mu,\psi}(a \mid s) = \mathcal{N}(\mu, \operatorname{diag}(\sigma_1^2, \sigma_2^2, \sigma_3^2))$ with $\psi_j = \log \sigma_j$:

$$\mu = \begin{bmatrix} -0.020 \\ +0.010 \\ -0.010 \end{bmatrix}\text{ rad/step}, \qquad \sigma = \begin{bmatrix} 0.010 \\ 0.020 \\ 0.025 \end{bmatrix}\text{ rad}, \qquad \sigma^2 = \begin{bmatrix} 0.000100 \\ 0.000400 \\ 0.000625 \end{bmatrix}\text{ rad}^2$$

Suppose a transition $(s, a)$ was sampled from a slightly older behavior policy with $\mu_{\text{old}} = [-0.025,\; +0.010,\; -0.015]^\top\text{ rad/step}$ (and identical $\sigma$), yielding safe clamped joint increment $a = [-0.014,\; +0.010,\; -0.045]^\top\text{ rad}$ (all $|a_j| \le 0.05\text{ rad}$) and observed action-value $Q^{\pi}(s, a) = +1.60$:

1. **Importance Sampling Weight $\rho = \frac{\pi_{\mu,\psi}(a \mid s)}{\pi_{\mu_{\text{old}},\psi}(a \mid s)}$ (from Section 2.6):**
   Evaluating the 3-D Gaussian log-density $\log \pi(a \mid s) = -\frac{1}{2}\sum_{j=1}^3 \frac{(a_j - \mu_j)^2}{\sigma_j^2} - \sum_{j=1}^3 \log(\sqrt{2\pi}\,\sigma_j)$:
   - Under $\mu$: $-\frac{1}{2}\!\left(\frac{0.006^2}{0.0001} + \frac{0^2}{0.0004} + \frac{(-0.035)^2}{0.000625}\right) - \sum_j \log(\sqrt{2\pi}\sigma_j) = -1.160000 + 9.449257 = +8.289257\text{ nats}$
   - Under $\mu_{\text{old}}$: $-\frac{1}{2}\!\left(\frac{0.011^2}{0.0001} + \frac{0^2}{0.0004} + \frac{(-0.030)^2}{0.000625}\right) + 9.449257 = -1.325000 + 9.449257 = +8.124257\text{ nats}$
   $$\rho = \exp(8.289257 - 8.124257) = \exp(0.165000) \approx 1.179393$$

2. **Analytical Score Functions for Mean $\mu$ and Log-Std $\psi = \log \sigma$:**
   $$\nabla_\mu \log \pi_{\mu,\psi}(a \mid s) = \begin{bmatrix} \frac{-0.014 - (-0.020)}{0.000100} \\[4pt] \frac{0.010 - 0.010}{0.000400} \\[4pt] \frac{-0.045 - (-0.010)}{0.000625} \end{bmatrix} = \begin{bmatrix} +60.0 \\ 0.0 \\ -56.0 \end{bmatrix}, \qquad \nabla_\psi \log \pi_{\mu,\psi}(a \mid s) = \begin{bmatrix} \frac{0.006^2}{0.000100} - 1 \\[4pt] \frac{0^2}{0.000400} - 1 \\[4pt] \frac{(-0.035)^2}{0.000625} - 1 \end{bmatrix} = \begin{bmatrix} -0.64 \\ -1.00 \\ +0.96 \end{bmatrix}$$

3. **Importance-Weighted Policy Gradient Update:**
   With step sizes $\alpha_\mu = 0.0001$ and $\alpha_\psi = 0.01$, multiply by $\rho \, Q^\pi(s, a) = 1.179393 \times 1.60 \approx 1.887029$:
   $$\mu^{(1)} = \begin{bmatrix} -0.020 \\ +0.010 \\ -0.010 \end{bmatrix} + 0.0001 \times 1.887029 \begin{bmatrix} +60.0 \\ 0.0 \\ -56.0 \end{bmatrix} = \begin{bmatrix} -0.008678 \\ +0.010000 \\ -0.020567 \end{bmatrix}\text{ rad/step}$$
   $$\psi^{(1)} = \log \sigma + 0.01 \times 1.887029 \begin{bmatrix} -0.64 \\ -1.00 \\ +0.96 \end{bmatrix} \implies \sigma^{(1)} = \exp(\psi^{(1)}) = \begin{bmatrix} 0.009880 \\ 0.019626 \\ 0.025457 \end{bmatrix}\text{ rad}$$
   Notice the physical adaptation: `wrist_flex` and `wrist_roll` actions landed inside $\pm 1\sigma$ so their exploration spreads tighten (`0.0100 -> 0.00988` and `0.0200 -> 0.01963`), whereas the `gripper` jaw closed aggressively ($|-0.035| > 0.025$) and earned high $Q$, widening `gripper` $\sigma_3$ slightly (`0.0250 -> 0.02546`) while shifting $\mu_3$ toward closing!

---

### Example 7 — Runnable PyTorch Implementation: Score-Function Policy Gradient vs. Finite Differences on Continuous 6-DOF SO-101

This self-contained PyTorch script maintains strict `float32` consistency across `SO101SimEnv`, 4-D task features, the 2-layer `SO101GaussianMLP` policy ($n = 100$ parameters, including learnable per-joint `log_std` for all 6 exact SO-101 joints), and compares **Score-Function Policy Gradient** (with batch-mean centering via the Zero-Mean Score Identity) against **Central Finite Differences** on the *same* neural architecture and *same* `2,000`-episode budget:

```python
import math
import numpy as np
import torch
import torch.nn as nn

JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]
LINK_LENGTHS = {
    "base_height": 0.115, "upper_arm": 0.116,
    "forearm": 0.135, "wrist_to_tip": 0.134,
}
JOINT_LOW = np.array([-1.92, -1.75, -1.69, -1.66, -2.74, 0.00], dtype=np.float32)
JOINT_HIGH = np.array([1.92, 1.75, 1.69, 1.66, 2.74, 1.75], dtype=np.float32)


def so101_forward_kinematics(q: np.ndarray) -> np.ndarray:
    pan, lift, elbow, wrist_f, _, _ = q
    l1, l2, l3, z0 = (
        LINK_LENGTHS["upper_arm"], LINK_LENGTHS["forearm"],
        LINK_LENGTHS["wrist_to_tip"], LINK_LENGTHS["base_height"],
    )
    t1, t2, t3 = lift, lift + elbow, lift + elbow + wrist_f
    r = l1 * np.sin(t1) + l2 * np.sin(t2) + l3 * np.sin(t3)
    z = z0 + l1 * np.cos(t1) + l2 * np.cos(t2) + l3 * np.cos(t3)
    return np.array([r * np.cos(pan), r * np.sin(pan), z], dtype=np.float32)


class SO101SimEnv:
    def __init__(self, max_steps: int = 40, step_scale: float = 0.06, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.step_scale = np.float32(step_scale)
        self.q = np.zeros(6, dtype=np.float32)
        self.q_dot = np.zeros(6, dtype=np.float32)
        self.target = np.array([0.24, 0.08, 0.04], dtype=np.float32)
        self.steps = 0

    def reset(self, target=None):
        self.q = np.array([0.0, 0.35, 0.75, 0.45, 0.0, 1.20], dtype=np.float32)
        self.q_dot = np.zeros(6, dtype=np.float32)
        self.target = np.array(
            target if target is not None else [0.24, 0.08, 0.04], dtype=np.float32
        )
        self.steps = 0
        return self._obs(), {"ee_pos": so101_forward_kinematics(self.q)}

    def _obs(self) -> np.ndarray:
        ee = so101_forward_kinematics(self.q)
        return np.concatenate([self.q, self.q_dot, ee, self.target - ee]).astype(np.float32)

    def step(self, action: np.ndarray):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        prev_q = self.q.copy()
        next_q = np.clip(self.q + self.step_scale * action, JOINT_LOW, JOINT_HIGH)
        ee_try = so101_forward_kinematics(next_q)
        table_collision = bool(ee_try[2] < 0.015)
        if table_collision:
            next_q[1:4] = prev_q[1:4]
        self.q_dot = (next_q - prev_q) / np.float32(0.05)
        self.q = next_q
        self.steps += 1
        ee = so101_forward_kinematics(self.q)
        dist = float(np.linalg.norm(ee - self.target))
        reward = -dist - 0.02 * float(np.sum(action ** 2)) - (1.0 if table_collision else 0.0)
        reached = dist < 0.025
        if reached:
            reward += 5.0
        return self._obs(), float(reward), reached, self.steps >= self.max_steps, {"dist": dist}


def obs_to_features(obs: np.ndarray) -> torch.Tensor:
    feat = np.concatenate([obs[15:18] / np.float32(0.25), np.array([1.0], dtype=np.float32)])
    return torch.from_numpy(feat.astype(np.float32))


class SO101GaussianMLP(nn.Module):
    def __init__(self, feat_dim: int = 4, hidden_dim: int = 8, act_dim: int = 6, init_std: float = 0.35):
        super().__init__()
        self.fc1 = nn.Linear(feat_dim, hidden_dim, dtype=torch.float32)
        self.fc2 = nn.Linear(hidden_dim, act_dim, dtype=torch.float32)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.log_std = nn.Parameter(
            torch.full((act_dim,), math.log(init_std), dtype=torch.float32)
        )

    def forward(self, feat: torch.Tensor):
        mu = self.fc2(torch.tanh(self.fc1(feat)))
        std = torch.exp(self.log_std.clamp(-2.5, -0.3))
        return mu, std


def gaussian_log_prob(action: torch.Tensor, mu: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    var = std * std
    return (-0.5 * ((action - mu) ** 2 / var + 2.0 * torch.log(std) + math.log(2.0 * math.pi))).sum(dim=-1)


def rollout_torch(env: SO101SimEnv, policy: SO101GaussianMLP, deterministic: bool = False):
    obs, _ = env.reset()
    feats, acts, rewards = [], [], []
    done, dist = False, 0.0
    while not done:
        feat = obs_to_features(obs)
        with torch.no_grad():
            mu, std = policy(feat)
            act = mu if deterministic else mu + std * torch.randn_like(mu)
        obs, r, term, trunc, info = env.step(act.cpu().numpy())
        feats.append(feat)
        acts.append(act)
        rewards.append(r)
        dist = info["dist"]
        done = term or trunc
    return torch.stack(feats), torch.stack(acts), float(sum(rewards)), dist


def compare_pg_and_fd():
    total_episodes = 2000
    batch_m = 16

    # 1) PyTorch Score-Function Policy Gradient
    torch.manual_seed(0)
    np.random.seed(0)
    policy_pg = SO101GaussianMLP()
    n_params = sum(p.numel() for p in policy_pg.parameters())
    print(f"Policy parameter count n = {n_params}")

    env_pg = SO101SimEnv(seed=0)
    optimizer = torch.optim.Adam([
        {"params": list(policy_pg.fc1.parameters()) + list(policy_pg.fc2.parameters()), "lr": 0.015},
        {"params": [policy_pg.log_std], "lr": 0.005},
    ])

    pg_updates = total_episodes // batch_m
    print(f"PyTorch Score-Function PG ({pg_updates} updates x {batch_m} = {pg_updates * batch_m} episodes):")
    for it in range(1, pg_updates + 1):
        traj_feats, traj_acts, traj_rets = [], [], []
        for _ in range(batch_m):
            f_t, a_t, R, _ = rollout_torch(env_pg, policy_pg, deterministic=False)
            traj_feats.append(f_t)
            traj_acts.append(a_t)
            traj_rets.append(R)

        rets_t = torch.tensor(traj_rets, dtype=torch.float32)
        weights = rets_t - rets_t.mean()  # unbiased zero-mean score centering

        optimizer.zero_grad()
        loss = torch.zeros((), dtype=torch.float32)
        for f_t, a_t, w in zip(traj_feats, traj_acts, weights):
            mu_t, std_t = policy_pg(f_t)
            traj_logp = gaussian_log_prob(a_t, mu_t, std_t).sum()
            loss = loss - w * traj_logp / batch_m
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy_pg.parameters(), max_norm=5.0)
        optimizer.step()

        if it in (1, 25, 50, 75, 100, pg_updates):
            _, _, eval_R, eval_dist = rollout_torch(env_pg, policy_pg, deterministic=True)
            print(
                f"  Iter {it:3d} ({it * batch_m:4d} eps) | Mean Ret: {rets_t.mean().item():6.2f} "
                f"| Eval Ret: {eval_R:6.2f} | Final Dist: {eval_dist * 100:5.2f} cm"
            )

    learned_stds = torch.exp(policy_pg.log_std.clamp(-2.5, -0.3)).detach().tolist()
    print("Learned per-joint std:", {name: round(s, 3) for name, s in zip(JOINT_NAMES, learned_stds)})

    # 2) Central Finite Differences on identical architecture and 2000-episode budget
    torch.manual_seed(0)
    policy_fd = SO101GaussianMLP()
    env_fd = SO101SimEnv(seed=0)
    eps_fd, lr_fd = 0.02, 0.005
    fd_updates = total_episodes // (2 * n_params)
    print(f"\nCentral Finite Differences ({fd_updates} updates x {2 * n_params} = {fd_updates * 2 * n_params} episodes):")
    params_fd = list(policy_fd.parameters())
    for it in range(1, fd_updates + 1):
        grads = []
        with torch.no_grad():
            for p in params_fd:
                g_p = torch.zeros_like(p)
                p_flat, g_flat = p.view(-1), g_p.view(-1)
                for k in range(p_flat.numel()):
                    orig = float(p_flat[k].item())
                    p_flat[k] = orig + eps_fd
                    _, _, R_plus, _ = rollout_torch(env_fd, policy_fd, deterministic=True)
                    p_flat[k] = orig - eps_fd
                    _, _, R_minus, _ = rollout_torch(env_fd, policy_fd, deterministic=True)
                    p_flat[k] = orig
                    g_flat[k] = (R_plus - R_minus) / (2.0 * eps_fd)
                grads.append(g_p)
            for p, g_p in zip(params_fd, grads):
                p += lr_fd * g_p.clamp(-5.0, 5.0)
        _, _, eval_R_fd, eval_dist_fd = rollout_torch(env_fd, policy_fd, deterministic=True)
        print(
            f"  FD Iter {it:2d} ({it * 2 * n_params:4d} eps) | Eval Ret: {eval_R_fd:6.2f} "
            f"| Final Dist: {eval_dist_fd * 100:5.2f} cm"
        )


if __name__ == "__main__":
    compare_pg_and_fd()
```

Observed output from running this `float32` PyTorch comparison (`2,000`-episode budget each):

```text
Policy parameter count n = 100
PyTorch Score-Function PG (125 updates x 16 = 2000 episodes):
  Iter   1 (  16 eps) | Mean Ret: -11.12 | Eval Ret:  -8.54 | Final Dist: 16.08 cm
  Iter  25 ( 400 eps) | Mean Ret:   0.75 | Eval Ret:   3.39 | Final Dist:  1.33 cm
  Iter  50 ( 800 eps) | Mean Ret:   0.64 | Eval Ret:   3.66 | Final Dist:  2.43 cm
  Iter  75 (1200 eps) | Mean Ret:   0.67 | Eval Ret:   3.67 | Final Dist:  2.49 cm
  Iter 100 (1600 eps) | Mean Ret:   0.62 | Eval Ret:   3.65 | Final Dist:  2.37 cm
  Iter 125 (2000 eps) | Mean Ret:   3.59 | Eval Ret:   3.70 | Final Dist:  2.31 cm
Learned per-joint std: {'shoulder_pan': 0.333, 'shoulder_lift': 0.34, 'elbow_flex': 0.337, 'wrist_flex': 0.335, 'wrist_roll': 0.389, 'gripper': 0.359}

Central Finite Differences (10 updates x 200 = 2000 episodes):
  FD Iter  1 ( 200 eps) | Eval Ret:  -7.87 | Final Dist: 12.95 cm
  FD Iter  2 ( 400 eps) | Eval Ret:  -0.03 | Final Dist:  2.33 cm
  FD Iter  3 ( 600 eps) | Eval Ret:   1.65 | Final Dist:  1.91 cm
  FD Iter  4 ( 800 eps) | Eval Ret:   2.17 | Final Dist:  2.20 cm
  FD Iter  5 (1000 eps) | Eval Ret:   2.42 | Final Dist:  2.35 cm
  FD Iter  6 (1200 eps) | Eval Ret:   2.61 | Final Dist:  1.91 cm
  FD Iter  7 (1400 eps) | Eval Ret:   2.72 | Final Dist:  2.04 cm
  FD Iter  8 (1600 eps) | Eval Ret:   2.82 | Final Dist:  2.36 cm
  FD Iter  9 (1800 eps) | Eval Ret:   2.90 | Final Dist:  1.77 cm
  FD Iter 10 (2000 eps) | Eval Ret:   3.00 | Final Dist:  1.82 cm
```

Even with deterministic CRN evaluations on a tiny $n = 100$ MLP, Central Finite Differences can perform only **10 gradient updates** in `2,000` episodes—at `400` episodes, PyTorch Score-Function PG is already at **`+3.39`** (`1.33 cm`) while FD sits at **`-0.03`**, and by `2,000` episodes PG reaches **`+3.70`** (mean stochastic return **`+3.59`**) while automatically adapting per-joint exploration (`shoulder_pan`/`shoulder_lift`/`elbow_flex` tightening to $\approx 0.333\text{–}0.340$ while unconstrained `wrist_roll` stays wider at `0.389`).

---

## 4. SO-101 Hardware Safety & Practical Tips

Deploying stochastic policy search onto a physical 12V `so101_follower` introduces physical failure modes that do not appear in tabular gridworlds:

1. **Clamp Action Increments Strictly:** Even when sampling from an unbounded Gaussian $a_t \sim \mathcal{N}(\mu_\theta(s_t), \Sigma)$, always clip and scale deltas before writing to the Feetech STS3215 serial bus so $|\Delta q_i| \le 0.05\text{ rad}$ ($\approx 2.9^\circ$) at $20\text{ Hz}$.
2. **Schedule Exploration Noise $\sigma$ Safely:** Too large a $\sigma$ ($\ge 0.5$ normalized units) commands high-frequency opposing reversals across `shoulder_lift` and `elbow_flex`, causing gearbox backlash chatter and rapid STS3215 coil heating. Start with moderate $\sigma$ in `gym_hil` simulation and anneal $\sigma$ downward before physical fine-tuning.
3. **Avoid Unconstrained Finite-Difference Perturbations on Hardware:** Perturbing individual weights $\theta_k \pm \epsilon$ can unexpectedly drive `wrist_flex` or `shoulder_lift` across the $z = 0.015\text{ m}$ tabletop plane; always gate commanded targets through forward kinematics and keep a 12V E-stop switch within reach.
4. **Monitor Thermal & Load Telemetry:** Pause training automatically if any servo reports temperature $> 60^\circ\text{C}$ or sustained load $> 80\%$ of stall torque, and keep step sizes $\alpha$ conservative because large score vectors $\frac{a - \mu}{\sigma^2}$ when $\sigma$ is small can trigger sudden policy jumps.

---

## 5. Hands-On Exercises

### Exercise 1: Why $\arg\max$ Fails Under State Aliasing
Consider a simplified 1-DOF SO-101 wrist alignment task with two states that produce the exact same camera feature $\phi(s, \text{cw}) = [1, 0]^\top$ and $\phi(s, \text{ccw}) = [0, 1]^\top$ on `wrist_roll`. In State A, `cw` reaches the goal; in State B, `ccw` reaches the goal, and each wrong move gives reward $-1$. Explain why a linear action-value policy $\pi(s) = \arg\max_a w^\top \phi(s, a)$ gets stuck with infinite negative return, whereas a stochastic policy $\pi_\theta(\text{cw} \mid s) = p \in (0, 1)$ achieves finite expected return.

<details>
<summary>Solution</summary>

Because $\phi(s, a)$ ignores the state identity, $Q_w(s, \text{cw}) = w_1$ and $Q_w(s, \text{ccw}) = w_2$ are identical in both State A and State B. If $w_1 > w_2$, the deterministic $\arg\max$ always picks `cw`, succeeding in State A but oscillating forever if starting in State B (and vice versa if $w_2 > w_1$). By contrast, a stochastic parameterized policy picking `cw` with probability $p \in (0,1)$ has probability $p$ of escaping State A and $1-p$ of escaping State B on each step, yielding expected hitting time $1/p$ from A and $1/(1-p)$ from B (minimized at $p = 0.5$ if initial states are equally likely).

</details>

### Exercise 2: Score Function for an Anisotropic 6-DOF SO-101 Gaussian Policy
Suppose your SO-101 policy uses joint-specific exploration scales $\Sigma = \operatorname{diag}(\sigma_1^2, \dots, \sigma_6^2)$ because `shoulder_lift` ($\sigma_2 = 0.02\text{ rad}$) needs tighter precision under gravity than `wrist_roll` ($\sigma_5 = 0.08\text{ rad}$). Write the analytical score function $\nabla_\theta \log \pi_\theta(a \mid s)$ for $\mu_\theta(s) = W\phi(s)$, and explain what happens to the gradient magnitude if $\sigma_j \to 0$ too quickly during training.

<details>
<summary>Solution</summary>

For $\pi_\theta(a \mid s) = \mathcal{N}(W\phi(s), \Sigma)$ with diagonal $\Sigma = \operatorname{diag}(\sigma_1^2, \dots, \sigma_6^2)$, the log-density is
$$\log \pi_W(a \mid s) = -\frac{1}{2}\sum_{j=1}^6 \frac{(a_j - w_j^\top \phi(s))^2}{\sigma_j^2} - \text{const}.$$
Differentiating with respect to row $w_j$ gives:
$$\nabla_{w_j} \log \pi_W(a \mid s) = \frac{a_j - w_j^\top \phi(s)}{\sigma_j^2}\, \phi(s).$$
Because $a_j - \mu_j \sim \mathcal{N}(0, \sigma_j^2)$, the random deviation scales as $O(\sigma_j)$, so dividing by $\sigma_j^2$ makes the score function scale as $O(1/\sigma_j)$ (and its variance as $O(1/\sigma_j^2)$). If $\sigma_j \to 0$ too quickly before convergence, gradient estimates blow up and destabilize the update unless $\alpha$ is scaled down proportionally or variance reduction (Module 14) is applied.

</details>

### Exercise 3: Scaling Finite Differences vs. Likelihood Ratio PG
Your lab upgrades from the 24-parameter linear policy in Example 3 to a 2-layer MLP (`18 -> 64 -> 64 -> 6` with biases) for `SO101SimEnv`.
1. Compute the exact parameter count $n$.
2. How many episode rollouts are required for **one** central finite-difference gradient estimate? At $40$ steps/episode and $20\text{ Hz}$ ($2\text{ s}$/episode) on physical hardware, how many hours would a single update take?
3. Why does the Likelihood Ratio Policy Gradient remain $O(m)$ episodes per update regardless of $n$?

<details>
<summary>Solution</summary>

1. Layer 1: $18 \times 64 + 64 = 1{,}216$; Layer 2: $64 \times 64 + 64 = 4{,}160$; Output layer: $64 \times 6 + 6 = 390$. Total $n = 1{,}216 + 4{,}160 + 390 = 5{,}766$ parameters.
2. Central finite differences requires $2n = 11{,}532$ episodes per single gradient update. At $2\text{ s}$ per episode, $11{,}532 \times 2\text{ s} = 23{,}064\text{ s} \approx 6.41\text{ hours}$ of continuous physical robot motion for *one* gradient step!
3. The Likelihood Ratio estimator $\hat{g} = \frac{1}{m}\sum_{i=1}^m R(\tau^{(i)})\sum_t \nabla_\theta \log \pi_\theta(a_t^{(i)} \mid s_t^{(i)})$ computes all $5{,}766$ partial derivatives simultaneously in a single backpropagation pass per sampled trajectory, so the rollout cost depends only on batch size $m$ (e.g., $m = 16 \implies 32\text{ s}$), not on $n$.

</details>

### Exercise 4: Adding a Gripper-Close Bonus & Inspecting the Learned Weights
Modify Example 3 so that `SO101SimEnv` rewards closing the `gripper` (`q[5] < 0.25`) once $\|p_{\text{ee}} - p_{\text{target}}\|_2 < 0.03\text{ m}$, and include `q[5]` in `features(obs)`. Train for `150` iterations and inspect row `5` (`gripper`) of `W`. What sign should the bias weight and `q[5]` weight learn?

<details>
<summary>Solution</summary>

Once the end-effector approaches the target, trajectories that command negative `gripper` deltas ($\Delta q_5 < 0$, closing the jaw from its initial $1.20\text{ rad}$ open pose toward $< 0.25\text{ rad}$) collect higher returns $R(\tau)$. Weighting the Gaussian score $\frac{a_5 - \mu_5}{\sigma^2}\phi(s)$ by those higher returns drives the `gripper` row of $W$ toward a negative bias (or negative weight on `q[5]`), smoothly closing the jaw upon arrival without needing discrete grasp labels.

</details>

---

## 6. Key Takeaways

- **Direct policy parameterization** $\pi_\theta(a \mid s)$ eliminates expensive continuous $\arg\max$ over $\mathbb{R}^6$, represents stochastic policies needed under state aliasing, and avoids abrupt policy oscillations from small value errors.
- **Policy quality $J(\theta)$** is formalized as start-state value $V^{\pi_\theta}(s_0)$ (episodic), average value, or average reward per timestep $J_{\text{avR}}(\theta)$ (continuing); gradient ascent finds a **local maximum** unless $J(\theta)$ is concave.
- **Finite Differences** works for non-differentiable controllers but needs $n+1$ or $2n$ rollouts per gradient step and suffers high variance from $\epsilon^{-1}$ scaling.
- **Likelihood Ratio Policy Gradient** exploits $\nabla_\theta P(\tau \mid \theta) = P(\tau \mid \theta)\nabla_\theta \log P(\tau \mid \theta)$ so unknown transition dynamics $P(s' \mid s, a)$ cancel out, yielding a model-free Monte Carlo estimator using the **score function** $\nabla_\theta \log \pi_\theta(a \mid s)$ (for Softmax or Gaussian policies).
- **The Policy Gradient Theorem** generalizes this to both finite-horizon and infinite-horizon discounted settings by pairing $\nabla_\theta \log \pi_\theta(a \mid s)$ with $Q^{\pi_\theta}(s, a)$ under the state occupancy distribution $d^{\pi_\theta}(s)$—setting the stage for **REINFORCE & Actor-Critic** in Module 14.

---

[← Previous: Module 12](12-model-based-rl.md) · [Course Home](../index.md) · [Next: Module 14 →](14-reinforce-actor-critic.md)
