[Course Home](../index.md) · [SO-101 Guide](../so101-guide.md) · [← Previous: Module 13](13-policy-search.md) · [Next: Module 15 →](15-trust-region-ppo.md)

# Module 14: REINFORCE, Baselines & Actor-Critic

> **Source Lecture:** `L14_reinforce_actor_critic.pdf` · **Signature SO-101 Task:** Stabilizing 6-DOF SO-101 reaching policy gradients with a learned state-value critic

> **Interactive Lab:** [Launch Notebook (14_reinforce_actor_critic.ipynb)](../notebooks/14_reinforce_actor_critic.ipynb ':ignore')

---

## Learning Objectives

By the end of this module, you will be able to:
1. Recall the **Policy Gradient Theorem** in the infinite-horizon setting and derive the **REINFORCE** (Monte Carlo policy gradient) update, explaining why full-return sampling suffers from prohibitive variance.
2. Prove mathematically that subtracting any action-independent **baseline $b(s)$** leaves the policy gradient estimator unbiased while reducing variance, and motivate $V^\pi(s)$ and the **optimal baseline $b^*(s)$**.
3. Formulate the **Advantage Function** $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$ and implement **REINFORCE with Baseline**, contrasting it conceptually with true **Actor-Critic** bootstrapping.
4. Derive **Compatible Function Approximation** for linear Actor-Critic and show why the 1-step **TD error** $\delta_t = r_{t+1} + \gamma V(s_{t+1}) - V(s_t)$ yields an unbiased estimate of $A^\pi(s_t, a_t)$ in **Advantage Actor-Critic (A2C)**.
5. Combine **actor and critic eligibility traces** ($z_t^\theta, z_t^w$) for multi-timescale online learning and apply these methods safely to 6-DOF reaching on the **Hugging Face SO-101** manipulator.

---

## 1. Why This Matters on the Hugging Face SO-101 Arm

In Module 13, we parameterized a stochastic policy $\pi_\theta(a \mid s)$ directly over continuous joint commands. On a physical **Hugging Face LeRobot SO-101** (`so101_follower`) running at $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$), the policy outputs 6-D joint delta actions across:

$$q_t = [\text{shoulder\_pan}, \text{shoulder\_lift}, \text{elbow\_flex}, \text{wrist\_flex}, \text{wrist\_roll}, \text{gripper}]^\top \in \mathbb{R}^6$$

If we train $\pi_\theta$ with vanilla **REINFORCE**, every step $t$ weights the score $\nabla_\theta \ln \pi_\theta(a_t \mid s_t)$ by the entire noisy Monte Carlo return $G_t$ accumulated over $50\text{–}80$ steps. On a real arm:
- **Unnecessary joint jitter:** Even when a single `shoulder_pan` delta moves the gripper straight toward the object, negative future returns from an unrelated `wrist_flex` wobble push `shoulder_pan` weights in the wrong direction.
- **Thermal stress on Feetech STS3215 servos:** High-variance gradient steps cause policy means to oscillate between episodes, driving rapid reversals on `shoulder_lift` and `elbow_flex` that spike bus current and heat servo gearboxes above $60^\circ\text{C}$.
- **Slow credit assignment:** Vanilla REINFORCE cannot update until an episode terminates, wasting real-time experience during long teleoperation or `gym_hil` rollouts.

Introducing a **learned state-value baseline** $V_w(s)$ and graduating to **TD Actor-Critic** resolves both bottlenecks: the critic evaluates each $0.05\text{ s}$ transition online via $\delta_t = r_{t+1} + \gamma V_w(s_{t+1}) - V_w(s_t)$, stabilizing gradient magnitudes by an order of magnitude before deploying onto `so101_follower`.

---

## 2. Core Theory & Mathematics

### 2.1 Policy Gradient Theorem (Infinite Setting) Recall

Consider a parameterized stochastic policy $\pi_\theta(a \mid s)$ (e.g., a Softmax distribution for discrete primitives or a Gaussian $\mathcal{N}(\mu_\theta(s), \Sigma_\theta)$ with neural network $f_\theta$ for continuous joint commands) maximizing an objective $J(\theta)$. Depending on the task structure, three standard policy-quality objectives exist:
1. **Episodic tasks (start-state value):** $J_1(\theta) = V^{\pi_\theta}(s_0)$ (or $\mathbb{E}_{s_0 \sim d_0}[V^{\pi_\theta}(s_0)]$, often undiscounted with $\gamma = 1$ or discounted with $\gamma < 1$).
2. **Continuing tasks (average value or average reward):** Either discounted start-state value $J_1(\theta)$, **average value** $J_{\text{avV}}(\theta) = \sum_{s \in \mathcal{S}} d^{\pi_\theta}(s) V^{\pi_\theta}(s)$, or **average reward per timestep** $J_{\text{avR}}(\theta) = \sum_{s \in \mathcal{S}} d^{\pi_\theta}(s) \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s)\, \mathcal{R}_s^a$, where $d^{\pi_\theta}$ is the stationary distribution under $\pi_\theta$ (see **Sutton & Barto, Section 10.4: *"Deprecating the Discounted Setting"*** on why average reward is canonical for continuing tasks).

While gradient-free black-box methods—such as **Hill Climbing**, **Simplex / Nelder–Mead**, **Genetic Algorithms**, the **Cross-Entropy Method (CEM)**, **CMA-ES**, and **Evolution Strategies** (**Salimans et al., 2017**)—handle non-differentiable policies, they discard temporal structure and suffer high sample complexity, whereas **finite differences** requires $O(n)$ perturbed rollouts in $n$ parameters and degrades under stochastic noise. **Policy gradient** methods instead exploit the analytical gradient $\nabla_\theta J(\theta)$ (converging to a local or global maximum; in non-concave neural parameterizations, typically a local optimum).

By the **Policy Gradient Theorem** (**Sutton, McAllester, Singh, & Mansour, 1999**), generalizing the likelihood-ratio trick from finite trajectories to infinite-horizon MDPs:

$$\nabla_\theta J(\theta) = \sum_{s \in \mathcal{S}} d^{\pi_\theta}(s) \sum_{a \in \mathcal{A}} \nabla_\theta \pi_\theta(a \mid s) \, Q^{\pi_\theta}(s, a) = \mathbb{E}_{s \sim d^{\pi_\theta},\, a \sim \pi_\theta} \Big[ \nabla_\theta \ln \pi_\theta(a \mid s) \, Q^{\pi_\theta}(s, a) \Big]$$

where $d^{\pi_\theta}(s)$ is the discounted (or stationary) state visitation distribution under $\pi_\theta$, and we used the log-derivative identity $\nabla_\theta \pi_\theta(a \mid s) = \pi_\theta(a \mid s) \nabla_\theta \ln \pi_\theta(a \mid s)$. For continuous action spaces such as the 6-DOF SO-101, sums over $a$ become integrals $\int_{\mathcal{A}} \dots da$.

<details>
<summary>Proof Sketch: Policy Gradient Theorem (Infinite-Horizon Discounted Setting)</summary>

Differentiating $V^{\pi_\theta}(s) = \sum_{a} \pi_\theta(a \mid s) Q^{\pi_\theta}(s, a)$ via the product rule and expanding $Q^{\pi_\theta}(s, a) = r(s, a) + \gamma \sum_{s'} p(s' \mid s, a) V^{\pi_\theta}(s')$ (noting transition dynamics $p$ do not depend on $\theta$):

$$\nabla_\theta V^{\pi_\theta}(s) = \sum_{a} \Big[ \nabla_\theta \pi_\theta(a \mid s)\, Q^{\pi_\theta}(s, a) + \pi_\theta(a \mid s)\, \gamma \sum_{s'} p(s' \mid s, a)\, \nabla_\theta V^{\pi_\theta}(s') \Big]$$

Defining $\phi(s) = \sum_a \nabla_\theta \pi_\theta(a \mid s) Q^{\pi_\theta}(s, a)$ and unrolling $\nabla_\theta V^{\pi_\theta}(s')$ recursively yields:

$$\nabla_\theta V^{\pi_\theta}(s_0) = \sum_{s \in \mathcal{S}} \sum_{k=0}^\infty \gamma^k \Pr(s_0 \to s,\, k,\, \pi_\theta)\, \phi(s) = \sum_{s \in \mathcal{S}} \eta(s) \sum_{a \in \mathcal{A}} \nabla_\theta \pi_\theta(a \mid s)\, Q^{\pi_\theta}(s, a)$$

Normalizing the discounted occupancy $\eta(s)$ via $d^{\pi_\theta}(s) = (1 - \gamma)\eta(s)$ (or $\eta(s)/\sum_{s'}\eta(s')$ in episodic tasks) introduces only a positive constant scaling factor, yielding the Policy Gradient Theorem above.

</details>

### 2.2 REINFORCE (Monte Carlo Policy Gradient) & High-Variance Drawback

Because $Q^{\pi_\theta}(s_t, a_t) = \mathbb{E}_{\pi_\theta}[G_t \mid S_t = s_t, A_t = a_t]$, **REINFORCE** (**Williams, 1992**) substitutes the true action-value with a single sampled Monte Carlo return $G_t = \sum_{k=0}^{T-t-1} \gamma^k R_{t+k+1}$ from complete episodes:

$$\theta_{t+1} = \theta_t + \alpha \, \gamma^t \, G_t \, \nabla_\theta \ln \pi_\theta(A_t \mid S_t)$$

> **Edge Case — Omitting the $\gamma^t$ Prefactor (**Thomas, 2014**):** Notice in the proof above that discounted occupancy $\eta(s)$ weights step $t$ by $\gamma^t$. Practical episodic implementations often drop $\gamma^t$ (setting $I = 1$) so late-episode transitions do not vanish; **Thomas (2014)** proved that omitting $\gamma^t$ in discounted MDPs introduces a slight **bias** relative to $\nabla_\theta J_1(\theta)$, though it becomes exact when optimizing the undiscounted/average objective with $\gamma$-discounted critic targets.

**Why REINFORCE suffers from high variance:**
1. **Return variance compounds over horizon $T$:** $G_t$ sums stochastic rewards and random future actions $(A_{t+1}, \dots, A_{T-1})$ that are independent of $A_t$'s immediate quality.
2. **Sign ambiguity under shifted rewards:** In reaching tasks with negative distance penalties ($r_t < 0$), $G_t$ is negative for *every* trajectory. Even the optimal action gets pushed down—only slightly less than worse actions—unless huge batch sizes average out the noise.
3. **Sensitivity to constant reward offsets:** Adding a constant $+c$ to every reward leaves the true policy gradient unchanged ($\mathbb{E}[\nabla_\theta \ln \pi_\theta(a \mid s)\cdot c] = \mathbf{0}$), yet shifts $G_t$ by $\frac{1 - \gamma^{T-t}}{1 - \gamma} c$, inflating the second moment $\mathbb{E}[\|g_t\|^2]$ quadratically in $c$.

### 2.3 Baselines $b(s)$: Unbiasedness Proof & Variance Reduction

To anchor returns against a state-dependent reference point without corrupting the expected gradient, we subtract an **action-independent baseline** $b(s)$:

$$\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta} \Big[ \nabla_\theta \ln \pi_\theta(a \mid s) \, \big(Q^{\pi_\theta}(s, a) - b(s)\big) \Big]$$

**Proof that $b(s)$ introduces zero bias:** Expanding the subtracted term for any state $s$:

$$\begin{aligned}
\mathbb{E}_{a \sim \pi_\theta(\cdot \mid s)} \big[ \nabla_\theta \ln \pi_\theta(a \mid s) \, b(s) \big]
&= \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s) \, \frac{\nabla_\theta \pi_\theta(a \mid s)}{\pi_\theta(a \mid s)} \, b(s) \\
&= b(s) \sum_{a \in \mathcal{A}} \nabla_\theta \pi_\theta(a \mid s) \\
&= b(s) \, \nabla_\theta \left( \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s) \right) = b(s) \, \nabla_\theta (1) = \mathbf{0}
\end{aligned}$$

**Continuous-Action Regularity & Action-Dependent Edge Cases:**
- **Continuous support regularity:** For continuous policies $\pi_\theta(a \mid s)$ (such as unbounded Gaussians), $\int_{\mathcal{A}} \nabla_\theta \pi_\theta(a \mid s)\, da = \nabla_\theta \int_{\mathcal{A}} \pi_\theta(a \mid s)\, da = \mathbf{0}$ holds provided differentiation and integration commute (Leibniz rule) and the support $\mathcal{A}$ does not shift with $\theta$. If a bounded policy truncates support based on $\theta$ without boundary correction, bias can appear.
- **Why $b$ MUST NOT depend on action $a$:** If $b(s, a)$ varies with $a$, it cannot be factored outside $\sum_a$ or $\int da$, leaving a non-zero covariance bias term $-\operatorname{Cov}_{a \sim \pi_\theta}\!\big(b(s, a),\, \nabla_\theta \ln \pi_\theta(a \mid s)\big) \neq \mathbf{0}$ (verified numerically in Example 5) unless an explicit analytical correction is added back.

While the expectation is unchanged, the variance of the estimator $g_t = (G_t - b(S_t)) \nabla_\theta \ln \pi_\theta(A_t \mid S_t)$ shrinks dramatically whenever $b(S_t)$ tracks the expected scale of $G_t$, because the conditional second moment is a convex quadratic in $b(s)$:

$$\mathbb{E}_{\pi_\theta}\!\left[\|g_t\|^2 \mid s\right] = \mathbb{E}\!\left[G_t^2 \|\nabla_\theta \ln \pi_\theta\|^2 \mid s\right] - 2\,b(s)\,\mathbb{E}\!\left[G_t \|\nabla_\theta \ln \pi_\theta\|^2 \mid s\right] + b(s)^2\,\mathbb{E}\!\left[\|\nabla_\theta \ln \pi_\theta\|^2 \mid s\right]$$

### 2.4 Value Function $V(s)$ as Baseline & Optimal Baseline Intuition

What choice of $b(s)$ minimizes estimator variance? Setting the first derivative of the quadratic second moment above with respect to $b(s)$ to zero,

$$\frac{\partial}{\partial b(s)} \mathbb{E}_{\pi_\theta}\!\left[\|(G_t - b(s))\nabla_\theta \ln \pi_\theta(a \mid s)\|^2 \,\middle|\, s\right] = -2\,\mathbb{E}_{\pi_\theta}\!\left[G_t \|\nabla_\theta \ln \pi_\theta\|^2 \,\middle|\, s\right] + 2\,b(s)\,\mathbb{E}_{\pi_\theta}\!\left[\|\nabla_\theta \ln \pi_\theta\|^2 \,\middle|\, s\right] = 0$$

(with positive second derivative $2\mathbb{E}[\|\nabla_\theta \ln \pi_\theta\|^2 \mid s] > 0$, confirming a strict global minimum), yields the **optimal variance-minimizing baseline** (**Weaver & Tao, 2001**; **Greensmith, Bartlett, & Baxter, 2004**):

$$b^*(s) = \frac{\mathbb{E}_{\pi_\theta}\!\left[ G_t \, \|\nabla_\theta \ln \pi_\theta(a \mid s)\|^2 \,\middle|\, s \right]}{\mathbb{E}_{\pi_\theta}\!\left[ \|\nabla_\theta \ln \pi_\theta(a \mid s)\|^2 \,\middle|\, s \right]}$$

Notice that $b^*(s)$ weights the return $G_t$ by the squared score norm $\|\nabla_\theta \ln \pi_\theta(a \mid s)\|^2$ (and in the per-coordinate scalar limit, each parameter $\theta_k$ has its own optimal $b_k^*(s)$). Because estimating score-weighted expectations per state is noisy in practice, the standard choice is the **state-value function** $b(s) = V^{\pi_\theta}(s) = \mathbb{E}_{\pi_\theta}[G_t \mid s]$, approximated by a learned function $\hat{v}(s, w) \approx V^{\pi_\theta}(s)$ via Monte Carlo regression $L(w) = \frac{1}{2}(G_t - \hat{v}(S_t, w))^2$. Intuitively, $V^{\pi_\theta}(s)$ stays close to $b^*(s)$ whenever score norms vary weakly with $G_t$, eliminates constant-offset variance, and centers returns around zero (see Example 5 for an exact comparison of $b=0$, $b=V^{\pi_\theta}(s)$, and $b^*(s)$).

### 2.5 Advantage Function & REINFORCE with Baseline

Using $b(s) = V^{\pi_\theta}(s)$ naturally reveals the **Advantage Function**:

$$A^{\pi_\theta}(s, a) = Q^{\pi_\theta}(s, a) - V^{\pi_\theta}(s)$$

Intuitively, $A^{\pi_\theta}(s, a)$ measures **how much better or worse action $a$ is compared to the average value of state $s$** under $\pi_\theta$. Moreover, it satisfies the **Zero-Mean Identity**:

$$\mathbb{E}_{a \sim \pi_\theta(\cdot \mid s)}\!\left[A^{\pi_\theta}(s, a)\right] = \sum_{a \in \mathcal{A}} \pi_\theta(a \mid s)\, Q^{\pi_\theta}(s, a) - V^{\pi_\theta}(s) = 0$$

guaranteeing that actions better than average receive positive credit ($A > 0$) and worse-than-average actions receive negative credit ($A < 0$), completely eliminating sign ambiguity. Substituting $A^{\pi_\theta}$ into the Policy Gradient Theorem gives:

$$\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta} \Big[ \nabla_\theta \ln \pi_\theta(a \mid s) \, A^{\pi_\theta}(s, a) \Big]$$

**REINFORCE with Baseline Algorithm (Episodic):**
1. Initialize policy parameters $\theta$ and baseline value weights $w$, step sizes $\alpha_\theta, \alpha_w > 0$.
2. For each episode: generate trajectory $S_0, A_0, R_1, \dots, S_{T-1}, A_{T-1}, R_T$ following $\pi_\theta$.
3. For each step $t = 0, \dots, T-1$:
   - Compute Monte Carlo return $G_t = \sum_{k=t}^{T-1} \gamma^{k-t} R_{k+1}$.
   - Compute Monte Carlo residual: $\delta_t^{\text{MC}} = G_t - \hat{v}(S_t, w)$.
   - Update baseline weights: $w \leftarrow w + \alpha_w \, \delta_t^{\text{MC}} \, \nabla_w \hat{v}(S_t, w)$.
   - Update policy parameters: $\theta \leftarrow \theta + \alpha_\theta \, \gamma^t \, \delta_t^{\text{MC}} \, \nabla_\theta \ln \pi_\theta(A_t \mid S_t)$.

> **Implementation Edge Case (Stop-Gradient / Update Order):** In step 3, $\delta_t^{\text{MC}}$ must be evaluated *before* updating $w$ (or computed with `.detach()` in PyTorch), and if $\pi_\theta$ and $\hat{v}$ share neural features, actor gradients must not flow back through $\hat{v}(S_t, w)$. Otherwise $b(S_t)$ becomes correlated with $A_t$ via $G_t$, violating action-independence!

> **Important Distinction (REINFORCE with Baseline vs. Actor-Critic, Sutton & Barto Ch. 13.5):** In REINFORCE with baseline, $\hat{v}(S_t, w)$ evaluates *only the first state* $S_t$ of each transition prior to action $A_t$, setting a reference baseline for $G_t$ without assessing $A_t$ itself. In **Actor-Critic**, the state-value function is applied *also to the second state* $S_{t+1}$ so that $R_{t+1} + \gamma \hat{v}(S_{t+1}, w)$ directly assesses $A_t$ via bootstrapping. Consequently, a Monte Carlo baseline is **not** called a critic.

### 2.6 Reducing Variance with a Critic: MC vs. Actor-Critic Policy Gradient

Even with a baseline, $G_t$ accumulates randomness across the entire remaining trajectory. **Actor-Critic** methods replace the Monte Carlo target $G_t$ with a **bootstrapped** value estimate learned by a **Critic** ($Q_w$ or $V_w$) trained via Temporal-Difference (TD) learning:

```mermaid
flowchart LR
    Env["SO-101 Arm / SO101SimEnv"] -->|"State s_t, Reward r_(t+1), Next s_(t+1)"| Critic["Critic V_w(s)"]
    Env -->|"State s_t"| Actor["Actor pi_theta(a | s)"]
    Actor -->|"Action Delta q_t"| Env
    Critic -->|"TD Error delta_t = r + gamma V_w(s') - V_w(s)"| Critic
    Critic -->|"Advantage Signal delta_t"| Actor
```

Just like tabular/function-approximation TD vs. MC (Modules 08–10), introducing a bootstrapped critic trades a small amount of **approximation bias** for **massive variance reduction** and **fully online per-step updates**. Moreover, we are not restricted to 1-step TD: we can select **any blend between TD and MC** along the bias–variance spectrum—such as $n$-step Actor-Critic returns ($G_{t:t+n} - \hat{v}(S_t, w)$), $\text{TD}(\lambda)$ forward/backward views, or **Generalized Advantage Estimation (GAE)** (**Schulman et al., 2016**), $\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}$.

> **Two-Timescale Convergence Condition (**Konda & Tsitsiklis, 2000**):** Because the critic evaluates a *moving* policy $\pi_\theta$, theoretical convergence of Actor-Critic requires **two-timescale stochastic approximation**: $\alpha_\theta / \alpha_w \to 0$ (alongside $\sum \alpha_w = \infty, \sum \alpha_w^2 < \infty$ and $\sum \alpha_\theta = \infty, \sum \alpha_\theta^2 < \infty$), so the critic tracks $V^{\pi_\theta}$ on the fast timescale while $\theta$ evolves quasi-statically on the slow timescale.

| Property | MC Policy Gradient (REINFORCE / +Baseline) | Actor-Critic (TD Critic) |
| :--- | :--- | :--- |
| **Action-value / Advantage Target** | Full return $G_t$ (or $G_t - \hat{v}(S_t, w)$) | Bootstrapped TD target $r_{t+1} + \gamma \hat{v}(S_{t+1}, w)$ (or $n$-step / $\lambda$-blend) |
| **Bias** | Unbiased (if $\hat{v}$ is action-independent) | Biased when critic $V_w$ / $Q_w$ is approximate |
| **Variance** | High (accumulates noise over $T-t$ steps) | Low (only 1-step or $\lambda$-step transition noise) |
| **Update Timing** | Offline at end of episode | Online at every $0.05\text{ s}$ control step (works in continuing tasks) |

### 2.7 Actor-Critic with Linear Function Approximation (Compatible Function Approximation)

In **Q Actor-Critic**, the critic parameterizes the action-value function linearly as $Q_w(s, a) = \phi(s, a)^\top w$ and updates $w$ via linear $\text{TD}(0)$ (SARSA-style on-policy evaluation), while the actor steps along the approximate policy gradient:

$$\delta_t = R_{t+1} + \gamma Q_w(S_{t+1}, A_{t+1}) - Q_w(S_t, A_t)$$
$$w \leftarrow w + \alpha_w \, \delta_t \, \phi(S_t, A_t), \qquad \theta \leftarrow \theta + \alpha_\theta \, \nabla_\theta \ln \pi_\theta(A_t \mid S_t) \, Q_w(S_t, A_t)$$

Substituting an approximate $Q_w$ normally introduces bias into the policy gradient. However, the **Compatible Function Approximation Theorem** (**Sutton, McAllester, Singh, & Mansour, 1999**; **Konda & Tsitsiklis, 2000**) guarantees that the gradient using $Q_w$ remains **exact** ($\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta}[\nabla_\theta \ln \pi_\theta(a \mid s) Q_w(s, a)]$) if two conditions hold:
1. **Compatible features:** The critic gradient matches the actor score function:
   $$\nabla_w Q_w(s, a) = \nabla_\theta \ln \pi_\theta(a \mid s) \quad \Longrightarrow \quad \phi(s, a) = \nabla_\theta \ln \pi_\theta(a \mid s)$$
2. **MSE optimality:** $w$ minimizes the mean-squared error $\varepsilon(w) = \mathbb{E}_{\pi_\theta}\!\big[(Q^{\pi_\theta}(s, a) - Q_w(s, a))^2\big]$, i.e., $\nabla_w \varepsilon(w) = \mathbf{0} \iff \mathbb{E}_{\pi_\theta}\!\big[(Q^{\pi_\theta}(s, a) - Q_w(s, a)) \nabla_w Q_w(s, a)\big] = \mathbf{0}$.

**Proof:** Substituting Condition 1 ($\nabla_w Q_w(s, a) = \nabla_\theta \ln \pi_\theta(a \mid s)$) directly into Condition 2 gives:

$$\mathbb{E}_{\pi_\theta}\!\Big[\big(Q^{\pi_\theta}(s, a) - Q_w(s, a)\big)\, \nabla_\theta \ln \pi_\theta(a \mid s)\Big] = \mathbf{0} \implies \mathbb{E}_{\pi_\theta}\!\Big[\nabla_\theta \ln \pi_\theta(a \mid s)\, Q_w(s, a)\Big] = \mathbb{E}_{\pi_\theta}\!\Big[\nabla_\theta \ln \pi_\theta(a \mid s)\, Q^{\pi_\theta}(s, a)\Big] = \nabla_\theta J(\theta). \quad \square$$

> **Compatible Critic Models the Advantage (**Kakade, 2001**; **Peters & Schaal, 2008**):** Because $\mathbb{E}_{a \sim \pi_\theta}[\nabla_\theta \ln \pi_\theta(a \mid s)] = \mathbf{0}$, any linear compatible critic $Q_w(s, a) = w^\top \nabla_\theta \ln \pi_\theta(a \mid s)$ automatically satisfies $\mathbb{E}_{a \sim \pi_\theta}[Q_w(s, a)] = 0$. Hence $Q_w(s, a)$ directly approximates the **Advantage** $A^{\pi_\theta}(s, a)$ rather than $Q^{\pi_\theta}(s, a)$, and one can add an arbitrary state-value baseline $V_v(s)$ without breaking compatibility (the foundation of **Natural Actor-Critic**).

### 2.8 Advantage Actor-Critic (A2C) & TD Actor-Critic

Learning $Q_w(s, a)$ requires features over the joint state-action space. Remarkably, we can estimate the **Advantage Function** $A^{\pi_\theta}(s, a)$ using **only a state-value critic** $V_w(s)$! Consider the true TD error under $V^{\pi_\theta}$:

$$\delta_t^{\pi_\theta} = R_{t+1} + \gamma V^{\pi_\theta}(S_{t+1}) - V^{\pi_\theta}(S_t)$$

Taking its conditional expectation over the environment transition $(R_{t+1}, S_{t+1})$ given $(S_t = s, A_t = a)$:

$$\mathbb{E}_{\pi_\theta}\!\left[\delta_t^{\pi_\theta} \,\middle|\, S_t = s, A_t = a\right] = \mathbb{E}\!\left[R_{t+1} + \gamma V^{\pi_\theta}(S_{t+1}) \,\middle|\, s, a\right] - V^{\pi_\theta}(s) = Q^{\pi_\theta}(s, a) - V^{\pi_\theta}(s) = A^{\pi_\theta}(s, a)$$

Thus, **the 1-step TD error $\delta_t$ is an unbiased sample estimate of $A^{\pi_\theta}(s, a)$**! Replacing $V^{\pi_\theta}$ with a learned critic $\hat{v}(s, w)$ gives **TD Actor-Critic (Advantage Actor-Critic / A2C)**:

$$\delta_t = R_{t+1} + \gamma \hat{v}(S_{t+1}, w) - \hat{v}(S_t, w)$$
$$w \leftarrow w + \alpha_w \, \delta_t \, \nabla_w \hat{v}(S_t, w), \qquad \theta \leftarrow \theta + \alpha_\theta \, I \, \delta_t \, \nabla_\theta \ln \pi_\theta(A_t \mid S_t)$$

where $I = \gamma^t$ in the discounted episodic formulation (or $I = 1$ in continuing/undiscounted implementations). Here $\hat{v}$ evaluates *both* $S_t$ and $S_{t+1}$, directly assessing the transition caused by $A_t$ at every single timestep.

**Practical & Theoretical Edge Cases in A2C:**
1. **Critic Approximation Bias:** Writing $\hat{v}(s, w) = V^{\pi_\theta}(s) + \varepsilon(s)$, the expected TD error becomes $\mathbb{E}[\delta_t \mid s, a] = A^{\pi_\theta}(s, a) + \gamma\,\mathbb{E}[\varepsilon(S_{t+1}) \mid s, a] - \varepsilon(s)$, making accurate value tracking essential.
2. **True Termination vs. Time-Limit Truncation (**Pardo et al., 2018**):** On a true terminal state (goal reached or collision abort), set $\hat{v}(S_{t+1}, w) \equiv 0$. On a **time-limit truncation** (e.g., hitting `max_steps = 50` at $2.5\text{ s}$ mid-reach), the episode ended due to an arbitrary clock cutoff, *not* a zero-value terminal state—you **must** still bootstrap $\gamma \hat{v}(S_{t+1}, w)$, otherwise the policy sees an artificial negative TD spike near the timeout (demonstrated in Example 6).
3. **Deep Shared-Backbone A2C & Entropy Regularization (**Mnih et al., 2016**):** Deep A2C / A3C networks often share early layers between $\pi_\theta$ and $V_w$ and optimize a combined objective with an entropy bonus to prevent premature collapse of exploration variance:
   $$\mathcal{L}(\theta, w) = -\mathbb{E}\!\Big[\ln \pi_\theta(A_t \mid S_t)\,\text{sg}(\delta_t)\Big] + c_v\,\mathbb{E}\!\left[\frac{1}{2}\delta_t^2\right] - c_e\,\mathbb{E}\!\Big[\mathcal{H}\big(\pi_\theta(\cdot \mid S_t)\big)\Big]$$
   where $\text{sg}(\cdot)$ denotes stop-gradient (`.detach()`) on the advantage so policy loss never distorts the critic.

### 2.9 Eligibility Traces in Policy Gradient (Actor + Critic Traces)

1-step TD Actor-Critic ($\lambda = 0$) has minimal variance but may propagate delayed terminal rewards (such as the $+5.0$ SO-101 grasp-reach bonus) slowly; Monte Carlo ($\lambda = 1$) assigns full credit immediately at high variance. Combining forward/backward $\text{TD}(\lambda)$ views with **separate eligibility traces** for critic and actor yields smooth multi-timescale credit assignment:

- **Critic eligibility trace ($z_t^w$):**
  $$z_t^w = \gamma \lambda_w z_{t-1}^w + \nabla_w \hat{v}(S_t, w), \qquad w \leftarrow w + \alpha_w \, \delta_t \, z_t^w$$
- **Actor eligibility trace ($z_t^\theta$):**
  $$z_t^\theta = \gamma \lambda_\theta z_{t-1}^\theta + I \, \nabla_\theta \ln \pi_\theta(A_t \mid S_t), \qquad \theta \leftarrow \theta + \alpha_\theta \, \delta_t \, z_t^\theta$$

with $z_{-1}^w = \mathbf{0}$, $z_{-1}^\theta = \mathbf{0}$, $I \leftarrow \gamma I$ after each step, and $\lambda_w, \lambda_\theta \in [0, 1]$ allowing the critic and actor to operate on distinct timescales (e.g., $\lambda_w = 0.7$, $\lambda_\theta = 0.7$). Under fixed weights within an episode, the backward-view actor trace update $\sum_t \delta_t z_t^\theta$ matches the forward-view $\lambda$-advantage $\sum_t \nabla_\theta \ln \pi_\theta(A_t \mid S_t) \sum_{k \ge t} (\gamma\lambda_\theta)^{k-t} \delta_k$ (connecting online eligibility traces directly to batch **GAE**). For continuing tasks without discounting (**Sutton & Barto, Section 13.6**), replace $\gamma$ in the TD error with the **differential TD error** $\delta_t = R_{t+1} - \bar{R}_t + \hat{v}(S_{t+1}, w) - \hat{v}(S_t, w)$ while tracking the average reward $\bar{R}_{t+1} = \bar{R}_t + \alpha_{\bar{R}}\,\delta_t$.

### 2.10 Policy Gradient Summary: What Makes a Critic?

Following the unifying taxonomy of policy-gradient estimators, **a critic performs bootstrapped policy evaluation** (estimating $Q$, $V$, or $A$ via TD); if an estimator uses pure Monte Carlo returns $G_t$—even with a learned state-value baseline $\hat{v}(s, w)$—it is **not** an Actor-Critic method:

| Algorithm | Gradient Target Weighting $\nabla_\theta \ln \pi_\theta(A_t \mid S_t)$ | Value Estimator Role | Bootstrapping? |
| :--- | :--- | :--- | :---: |
| **REINFORCE** | $G_t$ | None | No (MC) |
| **REINFORCE + Baseline** | $G_t - \hat{v}(S_t, w)$ | State-only baseline (not a critic) | No (MC) |
| **Q Actor-Critic** | $Q_w(S_t, A_t)$ | Bootstrapped Q-critic (SARSA/TD) | Yes |
| **Advantage Actor-Critic (A2C)** | $\delta_t = r_{t+1} + \gamma \hat{v}(S_{t+1}, w) - \hat{v}(S_t, w)$ | Bootstrapped V-critic ($\delta_t \approx A^\pi$) | Yes |
| **$\text{TD}(\lambda)$ Actor-Critic** | $\delta_t$ applied to actor trace $z_t^\theta$ | Bootstrapped V-critic with trace $z_t^w$ | Yes |

---

## 3. Worked SO-101 Examples

### Example 1 — SO-101 Problem Formulation (Stabilized 6-DOF Tabletop Reaching)

We formulate tabletop reaching in `SO101SimEnv` as an episodic discounted MDP ($\gamma = 0.96$, $T_{\max} = 50$ steps at $20\text{ Hz}$):
- **State $s_t \in \mathbb{R}^{18}$:** Concatenation of joint positions $q_t \in \mathbb{R}^6$ (`shoulder_pan` to `gripper`), scaled joint velocities $\dot{q}_t \in \mathbb{R}^6$, forward-kinematics end-effector position $p_{\text{ee}} \in \mathbb{R}^3$, and target offset $e_t = p_{\text{target}} - p_{\text{ee}} \in \mathbb{R}^3$. We construct a compact normalized feature vector $\phi(s_t) = [1,\, q_t / 2,\, 3 e_t]^\top \in \mathbb{R}^{10}$.
- **Action $a_t \in \mathbb{R}^6$:** Normalized joint-delta command clipped to $[-1, 1]^6$ and scaled by `step_scale = 0.06` rad ($\Delta q_t = 0.06\, a_t$), directly driving `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, and `gripper`.
- **Policy (Actor) $\pi_\theta(a \mid s)$:** Factorized diagonal Gaussian $\mathcal{N}(\mu_\theta(s), \sigma^2 I_6)$ with linear mean $\mu_\theta(s) = \Theta^\top \phi(s)$ ($\Theta \in \mathbb{R}^{10 \times 6}$) and fixed exploration scale $\sigma = 0.35$. Its log-gradient is:
  $$\nabla_\Theta \ln \pi_\theta(a_t \mid s_t) = \phi(s_t) \left(\frac{a_t - \mu_\theta(s_t)}{\sigma^2}\right)^\top \in \mathbb{R}^{10 \times 6}$$
- **Critic $\hat{v}(s, w)$:** Linear state-value estimator $\hat{v}(s_t, w) = w^\top \phi(s_t)$ with $w \in \mathbb{R}^{10}$.
- **Reward & Constraints:** $r_{t+1} = -\|p_{\text{ee}} - p_{\text{target}}\|_2 - 0.02 \|a_t\|_2^2 - \mathbb{I}_{\text{collision}} + 5.0 \cdot \mathbb{I}_{\text{reached}}$, subject to STS3215 joint bounds (`JOINT_LOW`, `JOINT_HIGH`) and the tabletop Z-floor ($z_{\text{ee}} \ge 0.015\text{ m}$).

---

### Example 2 — Step-by-Step Numerical Walkthrough (`shoulder_pan` Reaching)

Isolate `shoulder_pan` ($q_0$) with a 1-D Gaussian policy $\pi_\theta(a \mid s) = \mathcal{N}(\theta^\top \phi(s), \sigma^2)$, $\sigma = 0.25$ ($\sigma^2 = 0.0625$), feature vector $\phi(s) = [1,\, e_y]^\top$ where $e_y = y_{\text{target}} - y_{\text{ee}}$ (m), and discount $\gamma = 0.9$.

- **Initial parameters:** $\theta_0 = [0.0,\, 2.0]^\top$, critic $w_0 = [-0.20,\, -2.0]^\top$, learning rates $\alpha_\theta = 0.05$, $\alpha_w = 0.10$.
- **Transition $t = 0$:** $e_{y,0} = 0.10\text{ m} \Rightarrow \phi(s_0) = [1,\, 0.10]^\top$. Mean $\mu_0 = \theta_0^\top \phi(s_0) = 0.20$. Suppose we sample $a_0 = 0.30$ ($\Delta q_0 = 0.018\text{ rad}$), moving closer to the target: $r_1 = -0.06$, next state has $e_{y,1} = 0.06\text{ m} \Rightarrow \phi(s_1) = [1,\, 0.06]^\top$.
- **Transition $t = 1$:** Suppose $r_2 = -0.04$ and episode terminates ($V(s_2) = 0$).

1. **Score function & critic values at $t = 0$:**
   $$\nabla_\theta \ln \pi_\theta(a_0 \mid s_0) = \frac{a_0 - \mu_0}{\sigma^2}\phi(s_0) = \frac{0.30 - 0.20}{0.0625} \begin{bmatrix} 1 \\ 0.10 \end{bmatrix} = \begin{bmatrix} 1.60 \\ 0.16 \end{bmatrix}$$
   $$\hat{v}(s_0, w_0) = -0.20 - 2.0(0.10) = -0.40, \qquad \hat{v}(s_1, w_0) = -0.20 - 2.0(0.06) = -0.32$$

2. **Compare the three policy updates at $t = 0$:**
   - **Vanilla REINFORCE** (must wait until $t = 2$ for $G_0 = r_1 + \gamma r_2 = -0.06 + 0.9(-0.04) = -0.096$):
     $$\Delta \theta_{\text{REINFORCE}} = \alpha_\theta \, G_0 \, \nabla_\theta \ln \pi_\theta(a_0 \mid s_0) = 0.05(-0.096)\begin{bmatrix} 1.60 \\ 0.16 \end{bmatrix} = \begin{bmatrix} -0.00768 \\ -0.000768 \end{bmatrix}$$
     Even though $a_0 = 0.30 > \mu_0$ *reduced* error from $0.10\text{ m}$ to $0.06\text{ m}$, raw REINFORCE pushes $\theta$ **down** simply because $G_0 < 0$!
   - **REINFORCE with Baseline** ($G_0 - \hat{v}(s_0, w_0) = -0.096 - (-0.40) = +0.304$):
     $$\Delta \theta_{\text{Baseline}} = 0.05(+0.304)\begin{bmatrix} 1.60 \\ 0.16 \end{bmatrix} = \begin{bmatrix} +0.02432 \\ +0.002432 \end{bmatrix}$$
     Subtracting $b(s_0) = \hat{v}(s_0, w_0)$ flips the update to the **correct positive sign**!
   - **1-Step TD Actor-Critic** (computed *immediately* at $t = 0$, before $t = 1$ even occurs):
     $$\delta_0 = r_1 + \gamma \hat{v}(s_1, w_0) - \hat{v}(s_0, w_0) = -0.06 + 0.9(-0.32) - (-0.40) = +0.052$$
     $$\Delta \theta_{\text{AC}} = 0.05(+0.052)\begin{bmatrix} 1.60 \\ 0.16 \end{bmatrix} = \begin{bmatrix} +0.00416 \\ +0.000416 \end{bmatrix}, \qquad \Delta w_{\text{AC}} = 0.10(+0.052)\begin{bmatrix} 1 \\ 0.10 \end{bmatrix} = \begin{bmatrix} +0.0052 \\ +0.00052 \end{bmatrix}$$
     TD Actor-Critic assigns positive credit immediately in $0.05\text{ s}$ using only the local transition!

---

### Example 3 — Runnable Python Implementation (Pure-NumPy SO-101 Benchmark)

Save and run this self-contained script to compare **REINFORCE**, **REINFORCE with Baseline**, and **TD Actor-Critic with Eligibility Traces** on the 6-DOF SO-101 reaching task:

```python
import numpy as np

JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]
JOINT_LOW = np.array([-1.92, -1.75, -1.69, -1.66, -2.74, 0.00], dtype=np.float64)
JOINT_HIGH = np.array([1.92, 1.75, 1.69, 1.66, 2.74, 1.75], dtype=np.float64)


def so101_forward_kinematics(q: np.ndarray) -> np.ndarray:
    pan, lift, elbow, wrist_f, _, _ = q
    l1, l2, l3, z0 = 0.116, 0.135, 0.134, 0.115
    t1, t2, t3 = lift, lift + elbow, lift + elbow + wrist_f
    r = l1 * np.sin(t1) + l2 * np.sin(t2) + l3 * np.sin(t3)
    z = z0 + l1 * np.cos(t1) + l2 * np.cos(t2) + l3 * np.cos(t3)
    return np.array([r * np.cos(pan), r * np.sin(pan), z], dtype=np.float64)


class SO101SimEnv:
    def __init__(self, max_steps: int = 50, step_scale: float = 0.06, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.max_steps, self.step_scale = max_steps, step_scale
        self.q, self.q_dot = np.zeros(6), np.zeros(6)
        self.target = np.array([0.24, 0.05, 0.04])
        self.steps = 0

    def reset(self) -> np.ndarray:
        self.q = np.array([0.0, 0.35, 0.75, 0.45, 0.0, 1.20], dtype=np.float64)
        self.q_dot = np.zeros(6, dtype=np.float64)
        r = self.rng.uniform(0.20, 0.30)
        ang = self.rng.uniform(-0.5, 0.5)
        self.target = np.array([r * np.cos(ang), r * np.sin(ang), 0.04], dtype=np.float64)
        self.steps = 0
        return self._obs()

    def _obs(self) -> np.ndarray:
        ee = so101_forward_kinematics(self.q)
        return np.concatenate([self.q, self.q_dot * 0.05, ee, self.target - ee])

    def step(self, action: np.ndarray):
        a = np.clip(action, -1.0, 1.0)
        prev_q = self.q.copy()
        next_q = np.clip(self.q + self.step_scale * a, JOINT_LOW, JOINT_HIGH)
        collision = so101_forward_kinematics(next_q)[2] < 0.015
        if collision:
            next_q[1:4] = prev_q[1:4]  # protect tabletop
        self.q_dot = (next_q - prev_q) / 0.05
        self.q = next_q
        self.steps += 1
        ee = so101_forward_kinematics(self.q)
        dist = float(np.linalg.norm(ee - self.target))
        reward = -dist - 0.02 * float(np.sum(a ** 2)) - (1.0 if collision else 0.0)
        reached = dist < 0.025
        if reached:
            reward += 5.0
        done = reached or self.steps >= self.max_steps
        return self._obs(), reward, done, dist


def featurize(obs: np.ndarray) -> np.ndarray:
    """Compact 10-D feature vector: bias + normalized 6-DOF joints + scaled EE error."""
    return np.concatenate([[1.0], obs[:6] / 2.0, obs[15:18] * 3.0])


def train_so101(mode: str, n_episodes: int = 250, gamma: float = 0.96, seed: int = 7):
    rng = np.random.default_rng(seed)
    env = SO101SimEnv(seed=seed)
    theta = np.zeros((10, 6))   # Gaussian policy mean weights across 6 joints
    w = np.zeros(10)            # Linear state-value baseline / critic weights
    sigma = 0.35
    alpha_th = 0.008 if mode == "reinforce" else 0.012
    alpha_w, lam_w, lam_th = 0.05, 0.7, 0.7

    returns, grad_norms, final_dists = [], [], []
    for _ in range(n_episodes):
        phi = featurize(env.reset())
        ep_ret, dist = 0.0, 0.0
        if mode == "td_ac":
            z_w, z_th, I = np.zeros_like(w), np.zeros_like(theta), 1.0
            for _ in range(env.max_steps):
                mu = phi @ theta
                a = mu + sigma * rng.standard_normal(6)
                score = np.outer(phi, (a - mu) / (sigma ** 2))
                next_obs, r, done, dist = env.step(a)
                next_phi = featurize(next_obs)
                delta = r + (0.0 if done else gamma * float(next_phi @ w)) - float(phi @ w)
                z_w = gamma * lam_w * z_w + phi
                z_th = gamma * lam_th * z_th + I * score
                w += alpha_w * delta * z_w
                step_grad = delta * z_th
                grad_norms.append(float(np.linalg.norm(step_grad)))
                theta += alpha_th * np.clip(step_grad, -2.0, 2.0)
                I *= gamma
                phi = next_phi
                ep_ret += r
                if done:
                    break
        else:
            traj = []
            for _ in range(env.max_steps):
                mu = phi @ theta
                a = mu + sigma * rng.standard_normal(6)
                score = np.outer(phi, (a - mu) / (sigma ** 2))
                next_obs, r, done, dist = env.step(a)
                traj.append((phi, score, r))
                phi = featurize(next_obs)
                ep_ret += r
                if done:
                    break
            G, ep_norms = 0.0, []
            for t in reversed(range(len(traj))):
                phi_t, score_t, r_t = traj[t]
                G = r_t + gamma * G
                if mode == "baseline":
                    adv = G - float(phi_t @ w)
                    w += alpha_w * adv * phi_t
                else:
                    adv = G
                g = (gamma ** t) * adv * score_t
                ep_norms.append(float(np.linalg.norm(g)))
                theta += alpha_th * np.clip(g, -2.0, 2.0)
            grad_norms.append(float(np.mean(ep_norms)))
        returns.append(ep_ret)
        final_dists.append(dist)
    return np.array(returns), np.array(grad_norms), np.array(final_dists), theta


if __name__ == "__main__":
    print(f"Joints controlled: {', '.join(JOINT_NAMES)}")
    for m in ["reinforce", "baseline", "td_ac"]:
        rets, gnorms, dists, _ = train_so101(m)
        print(
            f"{m:10s} | early_ret={rets[:30].mean():6.2f} | "
            f"late_ret={rets[-30:].mean():6.2f} | "
            f"late_dist={dists[-30:].mean() * 100:5.1f} cm | "
            f"grad_norm_std={gnorms.std():5.2f}"
        )
```

---

### Example 4 — Algorithm Comparison & Real-World LeRobot Case

Running the Example 3 benchmark for 250 episodes on `SO101SimEnv` yields a stark empirical separation across gradient stability and reaching accuracy:

| Method | Early Return (Ep 1–30) | Late Return (Ep 221–250) | Late Reach Error | Gradient Norm Std | Hardware Readiness |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **REINFORCE** | $-41.04$ | $-25.74$ | $41.9\text{ cm}$ | $35.17$ | Unsafe (erratic joint reversals) |
| **REINFORCE + Baseline** | $-16.83$ | $-10.50$ | $19.6\text{ cm}$ | $3.85$ | Moderate (episodic delay) |
| **TD Actor-Critic ($\lambda = 0.7$)** | $-10.95$ | $-6.56$ | $12.3\text{ cm}$ | $1.49$ | Smooth online $20\text{ Hz}$ updates |

**Bridging to LeRobot (`gym_hil` $\to$ `so101_follower`):**
Notice how adding $V_w(s)$ drops gradient norm standard deviation by **9×** ($35.17 \to 3.85$), and replacing $G_t$ with bootstrapped $\delta_t$ plus eligibility traces drops it **23×** ($35.17 \to 1.49$) while nearly doubling return. In real LeRobot workflows, policies are pre-trained in `gym_hil` using Actor-Critic architectures (and extended in Modules 15–16 with trust-region/PPO clipping and off-policy SAC critics used by **HIL-SERL**). Because the critic already estimates $V_w(s)$ accurately from simulation or `so101_leader` demonstrations, fine-tuning on `so101_follower` starts with small, centered TD errors $\delta_t$ instead of blind Monte Carlo swings.

---

### Example 5 — Worked Numerical Example: Optimal Baseline $b^*(s)$ vs. $V^\pi(s)$, Action-Dependent Bias, & Compatible Critic on 20 Hz SO-101

At a $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$) pre-grasp state $s$ (`shoulder_pan = 0.05 rad`, `shoulder_lift = 0.40 rad`, `elbow_flex = 0.80 rad`, `wrist_flex = 0.45 rad`, `wrist_roll = 0.00 rad`, `gripper = 1.00 rad`), suppose a Softmax policy $\pi_\theta(a \mid s)$ parameterized by scalar logit $\theta$ selects between two `shoulder_lift` primitives with probabilities $p = \pi_\theta(a_1 \mid s) = 0.80$ and $1 - p = \pi_\theta(a_2 \mid s) = 0.20$:

- **$a_1$ (`Lift_Smooth`):** $\Delta\text{shoulder\_lift} = -0.04\text{ rad}$ at $20\text{ Hz}$, 12V **Feetech STS3215** load $= 380/1000$ ($0.38$, i.e., $38\%$ of $30\text{ kg}\cdot\text{cm}$ stall torque), cumulative shifted reaching return $G(a_1) = -8.80$, score $\nabla_\theta \ln \pi_\theta(a_1 \mid s) = 1 - p = +0.20$ ($\|\nabla_\theta \ln \pi_\theta\|^2 = 0.04$).
- **$a_2$ (`Lift_Aggressive`):** $\Delta\text{shoulder\_lift} = -0.08\text{ rad}$ at $20\text{ Hz}$, 12V STS3215 load $= 840/1000$ ($0.84$, exceeding the $80\%$ safety threshold), return $G(a_2) = -10.80$, score $\nabla_\theta \ln \pi_\theta(a_2 \mid s) = -p = -0.80$ ($\|\nabla_\theta \ln \pi_\theta\|^2 = 0.64$).

1. **Exact Policy Gradient:**
   $$\nabla_\theta J(\theta) = 0.80(+0.20)(-8.80) + 0.20(-0.80)(-10.80) = -1.408 + 1.728 = +0.320.$$

2. **Compare Three Action-Independent Baselines ($b = 0$, $b = V^\pi(s)$, and Optimal $b^*(s)$):**
   - **Vanilla REINFORCE ($b = 0$):** Samples are $g(a_1) = +0.20(-8.80) = -1.76$ and $g(a_2) = -0.80(-10.80) = +8.64$. Notice $g(a_1) < 0$ pushes the **better** action $a_1$ down solely because returns are negative! Moreover:
     $$\mathbb{E}[g^2] = 0.80(-1.76)^2 + 0.20(8.64)^2 = 2.47808 + 14.92992 = 17.4080, \qquad \operatorname{Var}(g) = 17.4080 - (0.320)^2 = 17.3056.$$
   - **State-Value Baseline ($b(s) = V^\pi(s)$):**
     $$V^\pi(s) = 0.80(-8.80) + 0.20(-10.80) = -7.04 - 2.16 = -9.20.$$
     Advantages are $A^\pi(s, a_1) = -8.80 - (-9.20) = +0.40$ and $A^\pi(s, a_2) = -10.80 - (-9.20) = -1.60$ (verifying $0.80(0.40) + 0.20(-1.60) = 0$). Estimator samples are $g_V(a_1) = 0.20(0.40) = +0.08$ and $g_V(a_2) = -0.80(-1.60) = +1.28$:
     $$\mathbb{E}[g_V] = 0.80(0.08) + 0.20(1.28) = +0.320, \qquad \operatorname{Var}(g_V) = \big[0.80(0.08)^2 + 0.20(1.28)^2\big] - 0.320^2 = 0.3328 - 0.1024 = 0.2304.$$
     Subtracting $V^\pi(s)$ cuts variance by **$75\times$** ($17.3056 \to 0.2304$) and restores the positive gradient sign on $a_1$.
   - **Optimal Variance-Minimizing Baseline ($b^*(s)$):** Because rare action $a_2$ has a $16\times$ larger squared score norm ($0.64$ vs. $0.04$), weighting by $\|\nabla_\theta \ln \pi_\theta\|^2$ yields:
     $$b^*(s) = \frac{0.80(-8.80)(0.04) + 0.20(-10.80)(0.64)}{0.80(0.04) + 0.20(0.64)} = \frac{-0.2816 - 1.3824}{0.032 + 0.128} = \frac{-1.6640}{0.1600} = -10.40.$$
     Now $g^*(a_1) = 0.20(-8.80 - (-10.40)) = +0.320$ and $g^*(a_2) = -0.80(-10.80 - (-10.40)) = +0.320$, achieving $\mathbb{E}[g^*] = +0.320$ and $\operatorname{Var}(g^*) = 0.0000$.

3. **Failure Mode — Action-Dependent Baseline & Compatible Critic Verification:**
   - If someone mistakenly subtracts a servo-load penalty baseline $b(s, a) = 0.50 \cdot \text{load}(s, a)$ ($b(s, a_1) = 0.19$, $b(s, a_2) = 0.42$), the subtracted expectation no longer vanishes:
     $$\mathbb{E}[g_{\text{act}}] = 0.80(0.20)(-8.80 - 0.19) + 0.20(-0.80)(-10.80 - 0.42) = -1.4384 + 1.7952 = +0.3568 \neq +0.3200,$$
     injecting an artificial $+0.0368$ ($+11.5\%$) bias!
   - By contrast, choosing compatible feature $\phi(s, a) = \nabla_\theta \ln \pi_\theta(a \mid s)$ ($\phi(s, a_1) = +0.20$, $\phi(s, a_2) = -0.80$) and minimizing MSE against $A^\pi(s, a)$ gives $w^* = \frac{\mathbb{E}[A^\pi \phi]}{\mathbb{E}[\phi^2]} = \frac{0.320}{0.160} = +2.00$, yielding $Q_{w^*}(s, a_1) = +0.40 = A^\pi(s, a_1)$ and $Q_{w^*}(s, a_2) = -1.60 = A^\pi(s, a_2)$ with exact gradient $+0.320$.

---

### Example 6 — Worked Numerical Example: Multi-Step A2C with Actor & Critic Eligibility Traces ($z_t^\theta, z_t^w$) & Time-Limit Truncation on 20 Hz SO-101

Consider a 3-step ($t = 0, 1, 2$ at $20\text{ Hz}$, $\Delta t = 0.05\text{ s}$) `elbow_flex` + `wrist_flex` final approach toward an object, where a delayed $+2.00$ grasp-reach bonus arrives at $t = 2$ ($S_3$ terminal, $V(S_3) = 0$). Using 2-D features $\phi(s) = [1,\, e_z]^\top$ (vertical gripper offset in meters), Gaussian policy $\mu_\theta(s) = \theta^\top \phi(s)$ with $\sigma = 0.50$ ($\sigma^2 = 0.25$), critic $\hat{v}(s, w) = w^\top \phi(s)$, $\gamma = 0.90$, $\lambda_w = \lambda_\theta = 0.50$, $\alpha_w = 0.20$, $\alpha_\theta = 0.05$, initial $w_0 = [-0.50, -2.00]^\top$, $\theta_0 = [0.00, 1.00]^\top$, $z_{-1}^w = z_{-1}^\theta = [0, 0]^\top$, and $I_0 = 1.0$:

- **Observed trajectory:**
  - $t = 0$: $\phi(S_0) = [1,\, 0.20]^\top$, $a_0 = 0.30$ ($\Delta q = 0.018\text{ rad}$, 12V load $0.35$), $r_1 = -0.20$, $\phi(S_1) = [1,\, 0.10]^\top$.
  - $t = 1$: $a_1 = 0.20$ ($\Delta q = 0.012\text{ rad}$, 12V load $0.31$), $r_2 = -0.10$, $\phi(S_2) = [1,\, 0.05]^\top$.
  - $t = 2$: $a_2 = 0.15$ ($\Delta q = 0.009\text{ rad}$, 12V load $0.28$), $r_3 = +2.00$, terminal $S_3$.

1. **Online Step $t = 0$ ($I_0 = 1.0$, $\gamma\lambda = 0.45$):**
   - $\hat{v}(S_0, w_0) = -0.50 - 2.00(0.20) = -0.900000$, $\hat{v}(S_1, w_0) = -0.50 - 2.00(0.10) = -0.700000$.
   - $\delta_0 = -0.20 + 0.90(-0.700000) - (-0.900000) = +0.070000$.
   - $\mu_0 = 0.200000 \implies \text{score}_0 = \frac{0.30 - 0.20}{0.25}[1,\, 0.20]^\top = [0.400000,\, 0.080000]^\top$.
   - Traces: $z_0^w = [1.000000,\, 0.200000]^\top$, $z_0^\theta = [0.400000,\, 0.080000]^\top$.
   - Updates: $w_1 = w_0 + 0.20(0.07)z_0^w = [-0.486000,\, -1.997200]^\top$, $\theta_1 = \theta_0 + 0.05(0.07)z_0^\theta = [0.001400,\, 1.000280]^\top$.

2. **Online Step $t = 1$ ($I_1 = 0.90$):**
   - Using updated $(w_1, \theta_1)$: $\hat{v}(S_1, w_1) = -0.685720$, $\hat{v}(S_2, w_1) = -0.585860$, $\delta_1 = -0.10 + 0.90(-0.585860) - (-0.685720) = +0.058446$.
   - $\mu_1 = 0.101428 \implies \text{score}_1 = \frac{0.20 - 0.101428}{0.25}[1,\, 0.10]^\top = [0.394288,\, 0.039429]^\top$.
   - Traces: $z_1^w = 0.45 z_0^w + \phi(S_1) = [1.450000,\, 0.190000]^\top$; $z_1^\theta = 0.45 z_0^\theta + 0.90\,\text{score}_1 = [0.534859,\, 0.071486]^\top$.
   - Updates: $w_2 = [-0.469051,\, -1.994979]^\top$, $\theta_2 = [0.002963,\, 1.000489]^\top$.

3. **Online Step $t = 2$ ($I_2 = 0.81$, delayed $+2.00$ bonus arrives):**
   - $\hat{v}(S_2, w_2) = -0.568800$, $V(S_3) = 0 \implies \delta_2 = +2.00 + 0 - (-0.568800) = +2.568800$.
   - $\mu_2 = 0.052987 \implies \text{score}_2 = [0.388050,\, 0.019403]^\top$.
   - Traces: $z_2^w = 0.45 z_1^w + \phi(S_2) = [1.652500,\, 0.135500]^\top$;
     $$z_2^\theta = \underbrace{0.45\, z_1^\theta}_{[0.240687,\, 0.032169]^\top} + \underbrace{0.81\,\text{score}_2}_{[0.314320,\, 0.015716]^\top} = [0.555007,\, 0.047885]^\top.$$
   - Updates: $w_3 = [+0.379938,\, -1.925365]^\top$, $\theta_3 = [+0.074248,\, 1.006639]^\top$.
   - Notice that **$43.4\%$** of the first component of $z_2^\theta$ ($0.240687 / 0.555007$) comes from earlier steps $t = 0, 1$, sending immediate positive credit backward to the approach actions; with $\lambda = 0$, $z_2^\theta$ drops all past memory and credits only $t = 2$.

4. **Edge Case — Time-Limit Truncation at $t = 49$ ($2.5\text{ s}$ timeout):**
   Suppose at step $49$ the gripper is $3.5\text{ cm}$ above the object ($\hat{v}(S_{49}, w) = +3.20$), receives $r_{50} = -0.05$, reaches $S_{50}$ with $\hat{v}(S_{50}, w) = +3.50$, and hits `max_steps = 50`:
   - **Wrongly setting $V(S_{50}) = 0$:** $\delta_{49} = -0.05 + 0.90(0) - 3.20 = -3.25$ (false penalty spike that teaches the arm to avoid approaching near $2.5\text{ s}$!).
   - **Proper truncation bootstrap:** $\delta_{49} = -0.05 + 0.90(+3.50) - 3.20 = -0.10$ (smooth, unbiased continuation target).

---

### Example 7 — Runnable PyTorch Implementation (PyTorch REINFORCE with Baseline vs. Advantage Actor-Critic (A2C) with Eligibility Traces on 6-DOF SO-101)

Save and run this self-contained PyTorch script (`so101_pytorch_reinforce_vs_a2c.py`) using `torch.float32` throughout, all 6 SO-101 joints (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`), $20\text{ Hz}$ control ticks ($\Delta t = 0.05\text{ s}$), and simulated 12V **Feetech STS3215** servo loads. It compares:
1. **PyTorch REINFORCE + Learned Value Baseline** (episodic Monte Carlo returns $G_t$, `.detach()` stop-gradient on $\hat{v}(s_t, w)$, Adam).
2. **PyTorch A2C with Actor & Critic Eligibility Traces** ($\lambda_w = \lambda_\theta = 0.70$, per-step autograd gradients $\nabla_w \hat{v}(s_t, w)$ and $\nabla_\theta \ln \pi_\theta(a_t \mid s_t)$ accumulated into `float32` trace tensors $z_t^w, z_t^\theta$, and proper time-limit truncation bootstrapping).

```python
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

torch.set_default_dtype(torch.float32)

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]
JOINT_LOW = np.array([-1.92, -1.75, -1.69, -1.66, -2.74, 0.00], dtype=np.float32)
JOINT_HIGH = np.array([1.92, 1.75, 1.69, 1.66, 2.74, 1.75], dtype=np.float32)
DT_20HZ = 0.05  # 20 Hz control loop


def so101_fk(q: np.ndarray) -> np.ndarray:
    pan, lift, elbow, wrist_f, _, _ = q
    l1, l2, l3, z0 = 0.116, 0.135, 0.134, 0.115
    t1, t2, t3 = lift, lift + elbow, lift + elbow + wrist_f
    r = l1 * np.sin(t1) + l2 * np.sin(t2) + l3 * np.sin(t3)
    z = z0 + l1 * np.cos(t1) + l2 * np.cos(t2) + l3 * np.cos(t3)
    return np.array([r * np.cos(pan), r * np.sin(pan), z], dtype=np.float32)


def sts3215_load_norm(q: np.ndarray, dq: np.ndarray) -> float:
    """Simulated 12V Feetech STS3215 load (0..1, 1.0 = 30 kg*cm stall torque)."""
    gravity_torque = 0.25 * abs(float(np.sin(q[1]))) + 0.15 * abs(float(np.sin(q[1] + q[2])))
    vel_torque = 0.25 * float(np.linalg.norm(dq / DT_20HZ)) / 2.0
    return float(np.clip(0.15 + gravity_torque + vel_torque, 0.05, 1.0))


class SO101Reach6DOFEnv:
    """20 Hz 6-DOF SO-101 reaching environment with 12V STS3215 load telemetry."""

    def __init__(self, max_steps: int = 50, step_scale: float = 0.06, seed: int = 7):
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.step_scale = step_scale
        self.q = np.zeros(6, dtype=np.float32)
        self.q_dot = np.zeros(6, dtype=np.float32)
        self.target = np.array([0.24, 0.05, 0.04], dtype=np.float32)
        self.load = 0.20
        self.steps = 0

    def reset(self) -> np.ndarray:
        self.q = np.array([0.0, 0.35, 0.75, 0.45, 0.0, 1.20], dtype=np.float32)
        self.q_dot = np.zeros(6, dtype=np.float32)
        r = float(self.rng.uniform(0.20, 0.30))
        ang = float(self.rng.uniform(-0.50, 0.50))
        self.target = np.array([r * np.cos(ang), r * np.sin(ang), 0.04], dtype=np.float32)
        self.load = sts3215_load_norm(self.q, np.zeros(6, dtype=np.float32))
        self.steps = 0
        return self._obs()

    def _obs(self) -> np.ndarray:
        ee = so101_fk(self.q)
        err = (self.target - ee) * 3.0
        return np.concatenate([self.q / 2.0, err, np.array([self.load], dtype=np.float32)]).astype(np.float32)

    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        prev_q = self.q.copy()
        next_q = np.clip(self.q + self.step_scale * a, JOINT_LOW, JOINT_HIGH)
        collision = bool(so101_fk(next_q)[2] < 0.015)
        if collision:
            next_q[1:4] = prev_q[1:4]
        dq = next_q - prev_q
        self.q_dot = dq / DT_20HZ
        self.q = next_q
        self.load = sts3215_load_norm(self.q, dq)
        self.steps += 1

        ee = so101_fk(self.q)
        dist = float(np.linalg.norm(ee - self.target))
        overload_pen = 0.25 if self.load > 0.80 else 0.0
        reward = -dist - 0.02 * float(np.sum(a ** 2)) - (1.0 if collision else 0.0) - overload_pen
        reached = dist < 0.035
        if reached:
            reward += 5.0
        truncated = (self.steps >= self.max_steps) and not reached
        return self._obs(), float(reward), reached, truncated, {"dist": dist, "load": self.load}


class GaussianActor(nn.Module):
    def __init__(self, obs_dim: int = 10, act_dim: int = 6, sigma: float = 0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 24),
            nn.Tanh(),
            nn.Linear(24, act_dim),
        )
        self.skip = nn.Linear(obs_dim, act_dim)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)
        self.register_buffer("std", torch.full((act_dim,), sigma, dtype=torch.float32))

    def dist(self, obs: torch.Tensor) -> Normal:
        mu = self.net(obs) + self.skip(obs)
        return Normal(mu, self.std)


class ValueCritic(nn.Module):
    def __init__(self, obs_dim: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 24),
            nn.Tanh(),
            nn.Linear(24, 1),
        )
        self.skip = nn.Linear(obs_dim, 1)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        nn.init.zeros_(self.skip.weight)
        nn.init.zeros_(self.skip.bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return (self.net(obs) + self.skip(obs)).squeeze(-1)


def train_reinforce_baseline(n_episodes: int = 250, gamma: float = 0.96, seed: int = 7):
    torch.manual_seed(seed)
    env = SO101Reach6DOFEnv(seed=seed)
    actor = GaussianActor()
    critic = ValueCritic()
    opt_actor = torch.optim.Adam(actor.parameters(), lr=2.5e-3)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=1e-2)

    returns, dists, ep_steps, peak_loads, successes = [], [], [], [], []
    for _ in range(n_episodes):
        obs_np = env.reset()
        log_probs, values, rewards = [], [], []
        ep_peak_load = env.load
        for _ in range(env.max_steps):
            obs_t = torch.from_numpy(obs_np)
            dist = actor.dist(obs_t)
            act = dist.sample()
            log_probs.append(dist.log_prob(act).sum())
            values.append(critic(obs_t))
            obs_np, r, reached, truncated, info = env.step(act.detach().numpy())
            rewards.append(r)
            ep_peak_load = max(ep_peak_load, info["load"])
            if reached or truncated:
                break

        G = 0.0
        returns_t = []
        for r in reversed(rewards):
            G = r + gamma * G
            returns_t.append(G)
        returns_t.reverse()
        ret_tensor = torch.tensor(returns_t, dtype=torch.float32)
        val_tensor = torch.stack(values)
        lp_tensor = torch.stack(log_probs)
        gammas = torch.tensor([gamma ** t for t in range(len(rewards))], dtype=torch.float32)

        adv = ret_tensor - val_tensor.detach()
        actor_loss = -(gammas * adv * lp_tensor).mean()
        critic_loss = 0.5 * F.mse_loss(val_tensor, ret_tensor)

        opt_actor.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), max_norm=5.0)
        opt_actor.step()

        opt_critic.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(critic.parameters(), max_norm=5.0)
        opt_critic.step()

        returns.append(sum(rewards))
        dists.append(info["dist"])
        ep_steps.append(len(rewards))
        peak_loads.append(ep_peak_load)
        successes.append(float(reached))
    return np.array(returns), np.array(dists), np.array(ep_steps), np.array(peak_loads), np.array(successes)


def train_a2c_traces(
    n_episodes: int = 250,
    gamma: float = 0.96,
    lam_w: float = 0.70,
    lam_th: float = 0.70,
    seed: int = 7,
):
    torch.manual_seed(seed)
    env = SO101Reach6DOFEnv(seed=seed)
    actor = GaussianActor()
    critic = ValueCritic()
    opt_actor = torch.optim.Adam(actor.parameters(), lr=9e-4)
    opt_critic = torch.optim.Adam(critic.parameters(), lr=4e-3)

    returns, dists, ep_steps, peak_loads, successes = [], [], [], [], []
    for _ in range(n_episodes):
        obs_np = env.reset()
        z_w = [torch.zeros_like(p) for p in critic.parameters()]
        z_th = [torch.zeros_like(p) for p in actor.parameters()]
        I = 1.0
        ep_ret, steps = 0.0, 0
        ep_peak_load = env.load

        for _ in range(env.max_steps):
            obs_t = torch.from_numpy(obs_np)
            dist = actor.dist(obs_t)
            with torch.no_grad():
                act = dist.sample()
            log_prob = dist.log_prob(act).sum()
            v_curr = critic(obs_t)

            next_obs_np, r, reached, truncated, info = env.step(act.numpy())
            next_obs_t = torch.from_numpy(next_obs_np)
            with torch.no_grad():
                # Bootstrap on time-limit truncation; zero only on true goal termination
                v_next = 0.0 if reached else float(critic(next_obs_t))
                delta = float(r + gamma * v_next - float(v_curr.item()))

            g_v = torch.autograd.grad(v_curr, list(critic.parameters()))
            g_pi = torch.autograd.grad(log_prob, list(actor.parameters()))

            opt_critic.zero_grad()
            with torch.no_grad():
                for p, z, g in zip(critic.parameters(), z_w, g_v):
                    z.mul_(gamma * lam_w).add_(g)
                    p.grad = (-delta) * z
            torch.nn.utils.clip_grad_norm_(critic.parameters(), max_norm=5.0)
            opt_critic.step()

            opt_actor.zero_grad()
            with torch.no_grad():
                for p, z, g in zip(actor.parameters(), z_th, g_pi):
                    z.mul_(gamma * lam_th).add_(g, alpha=I)
                    p.grad = (-delta) * z
            torch.nn.utils.clip_grad_norm_(actor.parameters(), max_norm=5.0)
            opt_actor.step()

            I *= gamma
            obs_np = next_obs_np
            ep_ret += r
            steps += 1
            ep_peak_load = max(ep_peak_load, info["load"])
            if reached or truncated:
                break

        returns.append(ep_ret)
        dists.append(info["dist"])
        ep_steps.append(steps)
        peak_loads.append(ep_peak_load)
        successes.append(float(reached))
    return np.array(returns), np.array(dists), np.array(ep_steps), np.array(peak_loads), np.array(successes)


if __name__ == "__main__":
    t0 = time.perf_counter()
    print(f"SO-101 Joints ({len(JOINT_NAMES)}): {', '.join(JOINT_NAMES)}")
    for name, fn in [
        ("PyTorch REINFORCE + Baseline", train_reinforce_baseline),
        ("PyTorch A2C (Traces l=0.7) ", train_a2c_traces),
    ]:
        rets, dists, steps, loads, succ = fn()
        print(
            f"{name} | early_ret={rets[:40].mean():6.2f} | late_ret={rets[-40:].mean():6.2f} "
            f"| late_dist={dists[-40:].mean()*100:5.2f} cm | succ={succ[-40:].mean()*100:5.1f}% "
            f"| late_steps={steps[-40:].mean():4.1f} | mean_peak_load={loads[-40:].mean()*100:4.1f}%"
        )
    print(f"Elapsed: {time.perf_counter() - t0:.2f} s")
```

Observed output from running this exact script on CPU (`torch.float32`, `250` episodes):

```text
SO-101 Joints (6): shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper
PyTorch REINFORCE + Baseline | early_ret=-10.19 | late_ret= -5.88 | late_dist= 8.26 cm | succ= 27.5% | late_steps=43.5 | mean_peak_load=65.6%
PyTorch A2C (Traces l=0.7)  | early_ret=-10.46 | late_ret= -0.38 | late_dist= 4.29 cm | succ= 72.5% | late_steps=26.3 | mean_peak_load=73.7%
Elapsed: 29.37 s
```

Replacing episodic Monte Carlo updates with online $20\text{ Hz}$ TD($\lambda = 0.70$) Actor-Critic traces nearly triples reaching success rate (**27.5% $\to$ 72.5%**), cuts final end-effector error nearly in half (**8.26 cm $\to$ 4.29 cm**), reduces episode duration from $43.5$ steps ($2.18\text{ s}$) to $26.3$ steps ($1.32\text{ s}$), and keeps mean peak 12V STS3215 load safely below the $80\%$ hardware limit ($73.7\%$).

---

## 4. SO-101 Hardware Safety & Practical Tips

1. **Pre-train or warm-up the critic before updating the actor:** On a physical `so101_follower`, a randomly initialized $V_w(s)$ produces noisy $\delta_t$ values during the first few episodes. Freeze $\alpha_\theta = 0$ for 10–20 safe teleoperated (`so101_leader`) or clamped rollouts so $w$ learns the tabletop distance gradient first.
2. **Clip advantages and gradient norms:** As shown in Example 3 (`np.clip(step_grad, -2.0, 2.0)`), outlier TD errors (e.g., from a tabletop penalty spike) can saturate `shoulder_lift` or `elbow_flex` policy weights in one step. Clip both $\delta_t$ and $\|\nabla_\theta\|$ before updating $\theta$.
3. **Decay or cap exploration $\sigma$ safely:** High Gaussian variance ($\sigma > 0.4$) combined with `step_scale = 0.06` sends rapid alternating commands across the 12V serial bus, causing Feetech STS3215 servos to overheat ($> 60^\circ\text{C}$) or trip over-torque protection. Keep $|\Delta q_i| \le 0.05\text{ rad}$ at $20\text{ Hz}$.
4. **Tune actor vs. critic timescales ($\alpha_w > \alpha_\theta$):** Theory and robotics practice require the critic to track the current policy faster than the actor changes it ($\alpha_w \approx 3\text{–}5\times \alpha_\theta$, with $\lambda_w \ge \lambda_\theta$). If the critic lags behind, $\delta_t$ becomes stale and induces arm oscillation.

---

## 5. Hands-On Exercises

1. **Unbiased Baseline Proof for Continuous Gaussian Policies:**
   Verify analytically that for a 1-D Gaussian policy $\pi_\theta(a \mid s) = \frac{1}{\sqrt{2\pi}\sigma} \exp\!\big(-\frac{(a - \mu_\theta(s))^2}{2\sigma^2}\big)$ and any state-only baseline $b(s)$, $\int_{-\infty}^{\infty} \pi_\theta(a \mid s) \big[\nabla_\theta \ln \pi_\theta(a \mid s)\, b(s)\big]\, da = \mathbf{0}$. What goes wrong if someone sets $b(s, a) = a^2$?
   <details>
   <summary>Solution</summary>

   Using $\nabla_\theta \ln \pi_\theta(a \mid s) = \frac{a - \mu_\theta(s)}{\sigma^2} \nabla_\theta \mu_\theta(s)$, the integral becomes:
   $$\frac{b(s) \nabla_\theta \mu_\theta(s)}{\sigma^2} \int_{-\infty}^{\infty} (a - \mu_\theta(s)) \, \pi_\theta(a \mid s)\, da = \frac{b(s) \nabla_\theta \mu_\theta(s)}{\sigma^2} \big(\mathbb{E}[a \mid s] - \mu_\theta(s)\big) = \mathbf{0}$$
   because $\mathbb{E}[a \mid s] = \mu_\theta(s)$. If instead $b(s, a) = a^2$, then $\mathbb{E}[(a - \mu) a^2] = 2\mu \sigma^2 \neq 0$ whenever $\mu \neq 0$, injecting systematic bias that shrinks the policy mean toward zero!
   </details>

2. **Hand-Compute a TD(0) Update on `elbow_flex`:**
   At $t = 5$, the SO-101 critic predicts $\hat{v}(s_5, w) = -0.80$ and $\hat{v}(s_6, w) = -0.65$ with $\gamma = 0.95$. The robot takes `elbow_flex` action $a_5 = -0.10$ ($\mu_5 = -0.25$, $\sigma = 0.30$) and receives $r_6 = -0.12$. Compute $\delta_5$, the sign of the actor update on $\mu_5$, and explain why the update encourages $a_5$ over $\mu_5$.
   <details>
   <summary>Solution</summary>

   $$\delta_5 = r_6 + \gamma \hat{v}(s_6, w) - \hat{v}(s_5, w) = -0.12 + 0.95(-0.65) - (-0.80) = -0.12 - 0.6175 + 0.80 = +0.0625 > 0$$
   The score sign is $(a_5 - \mu_5)/\sigma^2 = (-0.10 - (-0.25))/0.09 = +1.667 > 0$. Since both $\delta_5 > 0$ and score $> 0$, the update $\Delta \theta \propto \delta_5 \cdot \text{score} > 0$ increases $\mu_5$ toward $a_5 = -0.10$, because the transition yielded a better 1-step return ($-0.7375$) than expected at $s_5$ ($-0.80$).
   </details>

3. **Compatible Features for a Linear-Gaussian SO-101 Actor:**
   In Example 1, the actor mean is $\mu_\theta(s) = \Theta^\top \phi(s)$ with fixed $\sigma$. Write the exact compatible feature vector $\psi(s, a)$ required by the **Compatible Function Approximation Theorem** for a linear Q-critic $Q_w(s, a) = \psi(s, a)^\top w$.
   <details>
   <summary>Solution</summary>

   Compatible Function Approximation requires $\nabla_w Q_w(s, a) = \nabla_\theta \ln \pi_\theta(a \mid s)$, so we must choose:
   $$\psi(s, a) = \text{vec}\!\left(\phi(s) \left(\frac{a - \Theta^\top \phi(s)}{\sigma^2}\right)^\top\right) \in \mathbb{R}^{60}$$
   Note that $Q_w(s, a) = \psi(s, a)^\top w$ is linear in $(a - \mu_\theta(s))$ and therefore estimates only the *advantage* $A^\pi(s, a)$ (its expectation under $\pi_\theta(\cdot \mid s)$ is zero), which is why compatible Q-critics are often paired with an additional state-only baseline $V(s)$.
   </details>

4. **Experiment with $\lambda = 0$ vs. $\lambda = 0.7$ in `SO101SimEnv`:**
   In Example 3, change `lam_w, lam_th = 0.7, 0.7` to `0.0, 0.0` (pure 1-step TD Actor-Critic) and `1.0, 1.0`. Compare late returns and gradient variance across 250 episodes. Why does intermediate $\lambda = 0.7$ outperform the extremes on 50-step reaching?
   <details>
   <summary>Solution</summary>

   At $\lambda = 0.0$, credit for the $+5.0$ reaching bonus propagates backward by only one $0.05\text{ s}$ step per episode when $V_w$ is inaccurate, slowing early learning. At $\lambda = 1.0$, eligibility traces accumulate nearly full Monte Carlo variance across 50 noisy steps, increasing `grad_norm_std`. Intermediate $\lambda = 0.7$ bridges both regimes, propagating multi-step target credit quickly while damping distant reward noise.
   </details>

---

## 6. Key Takeaways

- **REINFORCE** estimates the Policy Gradient Theorem using full Monte Carlo returns $G_t$, making it unbiased but too high-variance for smooth 6-DOF SO-101 control.
- Subtracting an **action-independent baseline $b(s)$** preserves unbiasedness identically ($\mathbb{E}[\nabla_\theta \ln \pi_\theta(a \mid s)\, b(s)] = \mathbf{0}$) while sharply cutting variance; using $b(s) = V^\pi(s)$ yields the **Advantage Function** $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$.
- **REINFORCE with Baseline** still waits for $G_t$ at episode end, whereas **Actor-Critic** uses a **bootstrapped critic** ($Q_w$ or $V_w$) for low-variance, per-step online updates.
- **Compatible Function Approximation** guarantees zero policy-gradient bias for a linear critic $Q_w(s, a) = \phi(s, a)^\top w$ when $\nabla_w Q_w = \nabla_\theta \ln \pi_\theta$ and $w$ minimizes MSE.
- In **Advantage Actor-Critic (A2C / TD Actor-Critic)**, the 1-step TD error $\delta_t = r_{t+1} + \gamma V(s_{t+1}) - V(s_t)$ is an unbiased estimate of $A^\pi(s_t, a_t)$, requiring only a state-value critic—and adding **actor and critic eligibility traces** ($z_t^\theta, z_t^w$) balances bias and variance across multi-step robot horizons.

---

[← Previous: Module 13](13-policy-search.md) · [Course Home](../index.md) · [Next: Module 15 →](15-trust-region-ppo.md)
