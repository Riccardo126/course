[Course Home](../index.md) · [SO-101 Guide](../so101-guide.md) · [← Previous: Module 09](09-n-step-bootstrapping.md) · [Next: Module 11 →](11-off-policy-dqn.md)

# Module 10: Linear Value Function Approximation

> **Source Lecture:** `L10_linear_vfa.pdf` · **Signature SO-101 Task:** Approximating continuous $(q, \dot{q})$ value surfaces for smooth SO-101 reaching

> **Interactive Lab:** [Launch Notebook (10_linear_vfa.ipynb)](../notebooks/10_linear_vfa.ipynb ':ignore')

---

## Learning Objectives

By the end of this module, you will be able to:
- Explain why **tabular value representations** fail on continuous robotic state spaces due to memory explosion, data inefficiency, and zero generalization.
- Construct combined state-velocity **feature vectors** $\mathbf{x}(s)$ using **Tile Coding**, **Coarse Coding**, and **Radial Basis Functions (RBFs)**, and analyze how receptive-field width affects early vs. asymptotic training.
- Derive **Stochastic Gradient Descent (SGD)** and **semi-gradient TD** updates for parameterized value functions $\hat{V}(s, \mathbf{w})$ and $\hat{Q}(s, a, \mathbf{w})$ minimizing Mean Squared Value Error $\overline{\text{VE}}(\mathbf{w})$.
- Contrast **forward-view** and **backward-view** incremental linear updates using the **eligibility trace vector** $\mathbf{z}_t$, and bridge them to **Least Squares TD (LSTD)** closed-form solutions and **SGD with Experience Replay**.
- Implement and compare linear value function approximators on **Hugging Face SO-101** reaching tasks while respecting **Feetech STS3215** servo smoothness and hardware safety limits.

---

## 1. Why This Matters on the Hugging Face SO-101 Arm

In Modules 08 and 09, TD(0), SARSA($\lambda$), and $Q(\sigma)$ relied on lookup tables indexed by discrete state-action pairs. On a real **Hugging Face LeRobot SO-101** manipulator (`so101_follower`), however, the state is fundamentally continuous. Every control tick at $10\text{–}30\text{ Hz}$ (`fps: 20`) reads six **Feetech STS3215** smart servos whose 12-bit magnetic absolute encoders report $4096$ ticks per $2\pi\text{ rad}$ across:

$$q_t = [\text{shoulder\_pan}, \text{shoulder\_lift}, \text{elbow\_flex}, \text{wrist\_flex}, \text{wrist\_roll}, \text{gripper}]^\top \in \mathbb{R}^6$$

Together with joint angular velocities $\dot{q}_t \in \mathbb{R}^6$, the full proprioceptive state $(q_t, \dot{q}_t) \in \mathbb{R}^{12}$ lives in a continuous 12-dimensional manifold. Even if we froze `wrist_flex`, `wrist_roll`, and `gripper` and discretized only $(q, \dot{q})$ for the first three joints into $20$ bins per axis, a tabular $V$-table would require $20^6 = 6.4 \times 10^7$ entries—and across all 12 dimensions, $20^{12} \approx 4.10 \times 10^{15}$ entries. Worse, a robot visiting $q_{\text{lift}} = 0.500\text{ rad}$ would learn nothing about $q_{\text{lift}} = 0.505\text{ rad}$ just $0.3^\circ$ away.

**Linear Value Function Approximation (VFA)** solves this directly: instead of storing a separate scalar per state, we encode $(q, \dot{q})$ into a smooth, compact feature vector $\mathbf{x}(s) \in \mathbb{R}^d$ and learn a weight vector $\mathbf{w} \in \mathbb{R}^d$ such that $\hat{V}(s, \mathbf{w}) = \mathbf{w}^\top \mathbf{x}(s)$. Nearby joint configurations share overlapping features, enabling immediate generalization across the workspace, crisp $20\text{ Hz}$ updates on embedded CPUs, and smooth value surfaces for safe reaching before transitioning to deep Q-networks in Module 11 and **HIL-SERL** in `gym_hil`.

---

## 2. Core Theory & Mathematics

### 2.1 Problems of Tabular Representation

Tabular representations store one independent parameter for every state $s \in \mathcal{S}$ or pair $(s, a) \in \mathcal{S} \times \mathcal{A}$. While exact for small finite MDPs, tables suffer from three fatal bottlenecks in robotics:
1. **High memory:** Storage grows exponentially with state dimensionality ($|\mathcal{S}| = B^D$ for $D$ variables quantized into $B$ bins).
2. **Excessive time and data requirements:** Every single bin must be visited repeatedly for backups to converge.
3. **Lack of generalization:** Updating $V(s)$ leaves $V(s')$ completely unchanged even when $\|s - s'\|$ is tiny.

### 2.2 Feature Representation & Combined Features

To approximate a value function, we map raw observations into a **feature vector** $\mathbf{x}(s) = [x_1(s), x_2(s), \dots, x_d(s)]^\top \in \mathbb{R}^d$ (or state-action features $\mathbf{x}(s, a) \in \mathbb{R}^d$). Crucially, **features must be inspected in combination**, not treated independently.

Consider the classic pendulum task from `L10_linear_vfa.pdf` with angle $\theta$ and angular velocity $\omega$—or equivalently an SO-101 joint pair `(shoulder_lift, shoulder_lift_dot)`:
- Knowing `shoulder_lift = 0.8 rad` alone cannot tell whether the end-effector is **lifting upward** ($\dot{q}_{\text{lift}} < 0$) or **diving toward the tabletop** ($\dot{q}_{\text{lift}} > 0$).
- **Why additive (un-crossed) features fail:** Any linear model that concatenates separate position and velocity features $\mathbf{x}(s) = [\mathbf{x}_q(q)^\top, \mathbf{x}_{\dot{q}}(\dot{q})^\top]^\top$ computes $\hat{V}(q, \dot{q}, \mathbf{w}) = \mathbf{w}_q^\top \mathbf{x}_q(q) + \mathbf{w}_{\dot{q}}^\top \mathbf{x}_{\dot{q}}(\dot{q})$. Because the mixed second difference vanishes identically,
  $$\hat{V}(q_A, \dot{q}_1) - \hat{V}(q_A, \dot{q}_2) \equiv \hat{V}(q_B, \dot{q}_1) - \hat{V}(q_B, \dot{q}_2),$$
  an additive model cannot encode **state-velocity interactions**—such as rewarding high downward speed high above the table ($q_{\text{lift}}$ small) while sharply penalizing the exact same downward speed near the tabletop ($q_{\text{lift}}$ large, requiring braking so $\dot{q}_{\text{lift}} \approx 0$).

Therefore, basis functions must tile or cover the **joint product space** (e.g., 2D/3D regions over $(q, \dot{q})$).

**Constructing State-Action Features $\mathbf{x}(s, a)$:** When approximating $\hat{Q}(s, a, \mathbf{w}) = \mathbf{w}^\top \mathbf{x}(s, a)$ (as in `L10_linear_vfa.pdf`, `[p38-39]`), there are two standard parameterizations:
1. **Block-sparse action stacking** (finite discrete actions $\mathcal{A} = \{a_1, \dots, a_K\}$): Given state features $\boldsymbol{\phi}(s) \in \mathbb{R}^d$, place $\boldsymbol{\phi}(s)$ in block $k$ when $a = a_k$:
   $$\mathbf{x}(s, a_k) = \big[\underbrace{\mathbf{0}^\top, \dots, \mathbf{0}^\top}_{k-1},\; \boldsymbol{\phi}(s)^\top,\; \underbrace{\mathbf{0}^\top, \dots, \mathbf{0}^\top}_{K-k}\big]^\top \in \mathbb{R}^{K d},$$
   which is equivalent to storing a weight matrix $\mathbf{W} \in \mathbb{R}^{K \times d}$ with $\hat{Q}(s, a_k, \mathbf{W}) = \mathbf{W}_{k,:} \boldsymbol{\phi}(s)$.
2. **Joint state-action features** $\mathbf{x}(s, a) \in \mathbb{R}^d$: Combine $(s, a)$ jointly (e.g., RBFs or polynomials over $(q, \dot{q}, \Delta q)$) when actions are continuous or large in number so similar actions generalize across one another.

### 2.3 Tile Coding, Coarse Coding, and Radial Basis Functions (RBFs)

Three classical basis families construct conjunctive features over continuous spaces:

1. **Tile Coding:** Partitions the continuous state space using $m$ **overlapping, offset grids (tilings)**. Within each tiling $k \in \{1, \dots, m\}$, exactly one tile contains $s$, producing a binary indicator vector (e.g., `n_tiles = 4`, position in tile 3 $\rightarrow [0, 0, 1, 0]$). Stacking $m$ offset tilings of cell width $w_{\text{tile}}$ creates fine effective spatial resolution $w_{\text{tile}} / m$ while keeping computation $O(m)$ since only $m$ out of $d$ binary features are active ($1$) at any state.
   - **Step-size scaling rule (Sutton & Barto, Ch. 9.5.4):** Because $\|\mathbf{x}(s)\|_2^2 = m$ active tiles shift simultaneously on every update, the actual post-update value shift at $s_t$ is $m\alpha \delta_t$. To prevent overshoot and oscillation, always scale the per-weight learning rate inversely by the number of tilings: $\alpha = \alpha_0 / m$ (typically $\alpha_0 \in [0.1, 0.5]$).
   - **Asymmetric offsets & hashing:** Shifting tilings with asymmetric integer displacements $(1, 3, 5, \dots)$ rather than uniform diagonal shifts avoids directional alignment artifacts in 2D/3D spaces; for $D \ge 4$ dimensions, coordinate tuples are hashed into a fixed memory array of size $d$ to cap RAM without losing $O(m)$ lookup speed.
2. **Coarse Coding:** Generalizes tile coding from axis-aligned grids to overlapping **binary receptive fields** (such as circles or ellipses in $(\theta, \omega)$ or $(q, \dot{q})$ space). A feature $x_i(s) = 1$ if $s$ lies inside receptive field $i$, and $0$ otherwise.
   - **Width effect (early vs. asymptotic training):** Receptive-field size has a **big effect on early training**—wide fields propagate each TD update across large regions, accelerating initial learning—but **little effect on the final result**, provided enough features exist to span the target surface (feature *density* governs final resolution, while feature *width* governs early generalization speed). Elongated elliptical fields further let designers share more credit along one coordinate (e.g., position) than another (e.g., velocity).
3. **Radial Basis Functions (RBFs):** Generalize coarse coding from discontinuous binary $\{0, 1\}$ indicators to **smooth, multi-resolution continuous features** in $(0, 1]$. For centers $\mathbf{c}_i$ and widths (variances) $\sigma_i^2$:
   $$\phi_i(s) = \exp\!\left(-\frac{\|s - \mathbf{c}_i\|^2}{2\sigma_i^2}\right)$$
   - **Normalized vs. unnormalized RBFs:** Dividing by the activation sum yields a **partition-of-unity** feature vector $\tilde{\phi}_i(s) = \phi_i(s) / \big(\sum_j \phi_j(s) + \varepsilon\big)$, which keeps $\|\tilde{\boldsymbol{\phi}}(s)\|_2 \le 1$ across regions of uneven center density and stabilizes SGD step sizes. Combining coarse ($\sigma_{\text{coarse}}$) and fine ($\sigma_{\text{fine}}$) RBFs yields a **$C^\infty$-differentiable, chatter-free value surface** across continuous $(q, \dot{q})$.

| Basis Type | Activation Range | Continuity | Resolution Control | SO-101 Reaching Trade-off |
| :--- | :---: | :---: | :--- | :--- |
| **Tabular** | Discrete cell | Discontinuous | Grid spacing | Intractable above $\sim 4\text{–}5$ dims |
| **Tile Coding** | $\{0, 1\}$ sparse | Piecewise constant | Offset $m$ tilings ($\alpha = \alpha_0 / m$) | Fast $O(m)$ lookup; step-edge chatter |
| **Coarse Coding** | $\{0, 1\}$ overlapping | Piecewise constant | Receptive-field radius & shape | Fast early generalization; discrete jumps |
| **Multi-Res RBFs** | $(0, 1]$ smooth | $C^\infty$ differentiable | Multiple $(\mathbf{c}_i, \sigma_i^2)$ | Smooth torque/delta surfaces; denser dot product |

```mermaid
flowchart LR
    S["Continuous State (q, q_dot)"] --> F["Feature Encoder x(s) in R^d"]
    F -->|"Tile / Coarse / RBF"| V["Linear Approximator V(s, w) = w^T x(s)"]
    V -->|"Online Trajectory"| TD["Backward-View Semi-Gradient TD(lambda) / SARSA(lambda)"]
    F -->|"Batch Transitions D"| LS["Closed-Form LSTD: w* = A^-1 b"]
    F -->|"Mini-Batch D"| ER["SGD with Experience Replay"]
    TD -->|"Weights w"| V
    LS -->|"Weights w*"| V
    ER -->|"Weights w"| V
```

### 2.4 Parameterized Value Approximators, Projection Bounds, & SGD Optimization

Instead of a table, we parameterize the value function with weights $\mathbf{w} \in \mathbb{R}^d$:

$$\hat{V}(s, \mathbf{w}) \approx V^\pi(s) \qquad \text{or} \qquad \hat{Q}(s, a, \mathbf{w}) \approx Q^\pi(s, a)$$

As noted in `L10_linear_vfa.pdf` (`[p31]`), $\hat{V}$ may be a **parametric** model with fixed parameter dimension $\mathbf{w} \in \mathbb{R}^d$ (**linear combinations of features** or **neural networks**, Module 11) or a **non-parametric** model whose capacity grows with stored data (**decision trees** or **$K$-nearest neighbors**).

To fit parametric weights $\mathbf{w}$ when states cannot all be updated equally, we weight prediction errors by a state distribution $d : \mathcal{S} \to [0, 1]$ with $\sum_{s \in \mathcal{S}} d(s) = 1$ (typically the on-policy stationary visitation distribution $d^\pi$) and minimize the **Mean Squared Value Error**:

$$\overline{\text{VE}}(\mathbf{w}) = \sum_{s \in \mathcal{S}} d(s)\,\big[V^\pi(s) - \hat{V}(s, \mathbf{w})\big]^2 = \|V^\pi - \hat{V}(\cdot, \mathbf{w})\|_d^2, \qquad \text{RMSE}(\mathbf{w}) = \sqrt{\overline{\text{VE}}(\mathbf{w})}$$

We seek $\mathbf{w}^*$ satisfying $\text{RMSE}(\mathbf{w}^*) \le \text{RMSE}(\mathbf{w})$ for all $\mathbf{w}$. Using **Stochastic Gradient Descent (SGD)** on the mean-squared error $J(\mathbf{w}) = \mathbb{E}_d\big[(y - \hat{Q}(s, a, \mathbf{w}))^2\big]$ toward target $y_t \approx Q^\pi(s_t, a_t)$ (mind the sign from $\nabla_{\mathbf{w}} \frac{1}{2}(y_t - \hat{Q})^2 = -(y_t - \hat{Q})\nabla_{\mathbf{w}}\hat{Q}$):

$$\mathbf{w}_{t+1} = \mathbf{w}_t - \frac{1}{2}\alpha \nabla_{\mathbf{w}} J_t(\mathbf{w}_t) = \mathbf{w}_t + \alpha\,\big[y_t - \hat{Q}(s_t, a_t, \mathbf{w}_t)\big]\,\nabla_{\mathbf{w}}\hat{Q}(s_t, a_t, \mathbf{w}_t)$$

**Semi-Gradient TD:** When $y_t$ is an unbiased Monte Carlo return $G_t$, SGD is a true gradient method that converges to the global $\overline{\text{VE}}$ optimum $\mathbf{w}_{\text{MC}}^*$ in linear VFA. When $y_t$ is a bootstrapped TD target such as $r_{t+1} + \gamma \hat{V}(s_{t+1}, \mathbf{w}_t)$, $y_t$ itself depends on $\mathbf{w}_t$; ignoring $\nabla_{\mathbf{w}} y_t$ makes the update a **semi-gradient** method—which is fast, online, and converges reliably for **on-policy** linear prediction, though to a different fixed point than $\mathbf{w}_{\text{MC}}^*$.

**Projection Operator & Tsitsiklis–Van Roy (1997) Convergence Bound:** Because the linear subspace $\{\mathbf{X}\mathbf{w} : \mathbf{w} \in \mathbb{R}^d\}$ rarely contains the exact value vector $V^\pi$, define the $d$-weighted orthogonal projection $\Pi_d V = \mathbf{X}(\mathbf{X}^\top \mathbf{D} \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{D} V$ (with $\mathbf{D} = \text{diag}(d^\pi)$). On-policy linear $\text{TD}(0)$ converges almost surely under diminishing Robbins–Monro step sizes ($\sum_t \alpha_t = \infty$, $\sum_t \alpha_t^2 < \infty$) to the **projected Bellman fixed point** $\mathbf{w}_{\text{TD}}$ satisfying $\mathbf{X}\mathbf{w}_{\text{TD}} = \Pi_d \mathcal{T}^\pi (\mathbf{X}\mathbf{w}_{\text{TD}})$—which minimizes the **Mean Squared Projected Bellman Error** $\text{MSPBE}(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \Pi_d \mathcal{T}^\pi(\mathbf{X}\mathbf{w})\|_d^2$.

> **Theorem (Tsitsiklis & Van Roy, 1997 — Linear $\text{TD}(\lambda)$ Error Bound):** Let $\mathbf{X}$ have full column rank and $d = d^\pi$ be the stationary on-policy distribution. Then the unique fixed point $\mathbf{w}_{\text{TD}(\lambda)}$ satisfies:
> $$\overline{\text{VE}}(\mathbf{w}_{\text{TD}(\lambda)}) \le \frac{1}{1 - \kappa_\lambda^2} \min_{\mathbf{w}} \overline{\text{VE}}(\mathbf{w}), \qquad \kappa_\lambda = \frac{\gamma(1 - \lambda)}{1 - \gamma\lambda} \le \gamma$$
> *Proof sketch ($\lambda = 0$):* Since $\Pi_d V^\pi - \mathbf{X}\mathbf{w}_{\text{TD}} \in \text{span}(\mathbf{X})$ and $V^\pi - \Pi_d V^\pi \perp_d \text{span}(\mathbf{X})$, the Pythagorean theorem in $\|\cdot\|_d$ gives $\|V^\pi - \mathbf{X}\mathbf{w}_{\text{TD}}\|_d^2 = \|V^\pi - \Pi_d V^\pi\|_d^2 + \|\Pi_d V^\pi - \mathbf{X}\mathbf{w}_{\text{TD}}\|_d^2$. Because $\Pi_d$ is non-expansive in $\|\cdot\|_d$ and $\mathcal{T}^\pi$ is a $\gamma$-contraction in $\|\cdot\|_d$ under $d^\pi$, $\|\Pi_d V^\pi - \mathbf{X}\mathbf{w}_{\text{TD}}\|_d = \|\Pi_d \mathcal{T}^\pi V^\pi - \Pi_d \mathcal{T}^\pi(\mathbf{X}\mathbf{w}_{\text{TD}})\|_d \le \gamma \|V^\pi - \mathbf{X}\mathbf{w}_{\text{TD}}\|_d$. Substituting and rearranging yields $(1 - \gamma^2)\|V^\pi - \mathbf{X}\mathbf{w}_{\text{TD}}\|_d^2 \le \|V^\pi - \Pi_d V^\pi\|_d^2$. As $\lambda \to 1$, $\kappa_\lambda \to 0$ and $\mathbf{w}_{\text{TD}(\lambda)}$ approaches the exact $\overline{\text{VE}}$ optimum $\mathbf{w}_{\text{MC}}^*$.

**Edge Case — Off-Policy Divergence & The Deadly Triad (Baird, 1995):** If transitions are sampled from an **off-policy** distribution $\mu \ne d^\pi$ (e.g., heavily weighting early trajectory states in a replay buffer while rarely visiting terminal states), the expected semi-gradient matrix $\mathbf{A}_\mu = \mathbf{X}^\top \mathbf{D}_\mu (\mathbf{I} - \gamma \mathbf{P}^\pi)\mathbf{X}$ need not remain positive definite. Whenever $\mathbf{w}^\top \mathbf{A}_\mu \mathbf{w} < 0$ (as in Baird's Star Counterexample), linear semi-gradient TD can **diverge exponentially** even with tiny step sizes $\alpha$. Combining **(1) function approximation + (2) bootstrapping + (3) off-policy training** forms the **Deadly Triad** (Sutton & Barto, Ch. 11.3)—motivating Gradient-TD methods (**GTD2/TDC**, Sutton et al., 2009), **Emphatic TD** (Sutton et al., 2016), and target networks in Module 11.

### 2.5 Linear VFA: Forward-View vs. Backward-View Incremental Updates

For **linear value function approximation**, $\hat{V}(s, \mathbf{w}) = \mathbf{w}^\top \mathbf{x}(s)$ and $\hat{Q}(s, a, \mathbf{w}) = \mathbf{w}^\top \mathbf{x}(s, a)$, whose gradient is simply the feature vector itself:

$$\nabla_{\mathbf{w}} \hat{V}(s, \mathbf{w}) = \mathbf{x}(s), \qquad \nabla_{\mathbf{w}} \hat{Q}(s, a, \mathbf{w}) = \mathbf{x}(s, a)$$

**Forward-View Linear Updates** replace the target $y_t$ in $\mathbf{w}_{t+1} = \mathbf{w}_t + \alpha \big[y_t - \mathbf{w}_t^\top \mathbf{x}(s_t, a_t)\big]\mathbf{x}(s_t, a_t)$ with:
- **Monte Carlo:** $y_t = G_t$ (requires episode termination).
- **TD(0) / SARSA(0):** $y_t = r_{t+1} + \gamma \mathbf{w}_t^\top \mathbf{x}(s_{t+1}, a_{t+1})$.
- **Forward-view TD($\lambda$):** For an infinite horizon, $y_t = G_t^\lambda = (1 - \lambda)\sum_{n=1}^{\infty} \lambda^{n-1} G_{t:t+n}$; for a finite episode terminating at step $T$, truncating at $T$ assigns the remaining weight $\lambda^{T-t-1}$ to the full Monte Carlo return $G_t$ so weights still sum to $1$:
  $$G_t^\lambda = (1 - \lambda)\sum_{n=1}^{T-t-1} \lambda^{n-1} G_{t:t+n} + \lambda^{T-t-1} G_t$$
  (which still must wait until episode termination $T$).

**Backward-View Linear Updates** restore strictly online, per-step updates by maintaining a $d$-dimensional **eligibility trace vector** $\mathbf{z}_t \in \mathbb{R}^d$ alongside $\mathbf{w}_t$:

$$\mathbf{z}_{-1} = \mathbf{0}, \qquad \mathbf{z}_t = \gamma \lambda \mathbf{z}_{t-1} + \mathbf{x}(s_t, a_t)$$

$$\delta_t = r_{t+1} + \gamma \mathbf{w}_t^\top \mathbf{x}(s_{t+1}, a_{t+1}) - \mathbf{w}_t^\top \mathbf{x}(s_t, a_t), \qquad \mathbf{w}_{t+1} = \mathbf{w}_t + \alpha\,\delta_t\,\mathbf{z}_t$$

For state-value $\text{TD}(\lambda)$, simply substitute $\mathbf{x}(s_t)$ and $\mathbf{x}(s_{t+1})$. Each component $z_{t,j}$ records how recently and strongly feature $j$ contributed to the trajectory, assigning temporal credit across all $d$ weights in $O(d)$ time per step.

> **Theorem (Forward–Backward Equivalence; Sutton, 1988; `L10_linear_vfa.pdf`, `[p8]`):** Under **offline** updating (accumulating all step increments over an episode $t = 0, \dots, T-1$ with fixed $\mathbf{w}$ and applying the sum at termination), the forward-view $\text{TD}(\lambda)$ and backward-view $\text{TD}(\lambda)$ weight updates are **algebraically identical**:
> $$\sum_{t=0}^{T-1} \alpha \big[G_t^\lambda - \mathbf{w}^\top \mathbf{x}_t\big]\mathbf{x}_t = \sum_{t=0}^{T-1} \alpha\,\delta_t\,\mathbf{z}_t$$
> *Proof idea:* Expanding $G_t^\lambda - \mathbf{w}^\top \mathbf{x}_t = \sum_{k=t}^{T-1} (\gamma\lambda)^{k-t} \delta_k$ as a telescoping sum of TD errors $\delta_k$ and swapping the double summation $\sum_{t=0}^{T-1}\sum_{k=t}^{T-1} (\gamma\lambda)^{k-t}\delta_k \mathbf{x}_t = \sum_{k=0}^{T-1} \delta_k \sum_{t=0}^{k} (\gamma\lambda)^{k-t}\mathbf{x}_t$ yields $\sum_{k=0}^{T-1} \delta_k \mathbf{z}_k$ identically.

In **online** updates ($\mathbf{w}_t$ changes at every step $t$), forward and backward views differ by $O(\alpha^2)$ step-size terms—which **True Online TD($\lambda$)** (van Seijen & Sutton, 2014) eliminates using Dutch eligibility traces. For binary tile/coarse coding features $x_j(s_t) \in \{0, 1\}$, **replacing traces** ($z_{t,j} = 1$ whenever $x_j(s_t) = 1$, else $\gamma\lambda z_{t-1,j}$) often outperform accumulating traces by preventing repeated revisits to the same tile from inflating $z_{t,j}$ above $1$.

### 2.6 Batch Methods: Least Squares, LSTD, & SGD with Experience Replay

Incremental SGD discards each transition $(s_t, a_t, r_{t+1}, s_{t+1})$ immediately after one step, making it **sample inefficient**. **Batch methods** reuse a stored dataset $\mathcal{D} = \{(s_1, a_1, y_1), \dots, (s_N, a_N, y_N)\}$ to find the best-fitting parameters over all $N$ samples at once:

$$\mathbf{w}^* = \arg\min_{\mathbf{w}} \sum_{i=1}^N \big(y_i - \mathbf{w}^\top \mathbf{x}(s_i, a_i)\big)^2$$

1. **Least Squares Closed-Form Solution (LSMC / Supervised Fit):** Stacking feature rows into $\mathbf{X} \in \mathbb{R}^{N \times d}$ and fixed targets into $\mathbf{y} \in \mathbb{R}^N$, the linear optimum uses the Moore–Penrose pseudoinverse $(\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top$ (with Ridge regularization $\lambda_{\text{reg}}\mathbf{I}$ when features are collinear or $N < d$):
   $$\mathbf{w}^* = (\mathbf{X}^\top \mathbf{X} + \lambda_{\text{reg}}\mathbf{I})^{-1}\mathbf{X}^\top \mathbf{y}$$
   Note that $\mathbf{X}^\top \mathbf{X} + \lambda_{\text{reg}}\mathbf{I}$ is symmetric positive definite and directly minimizes empirical $\overline{\text{VE}}$ against fixed targets $y_i$ (e.g., Monte Carlo returns $G_i$).
2. **Least Squares TD (LSTD($\lambda$); Bradtke & Barto, 1996; Boyan, 2002):** Rather than requiring precomputed Monte Carlo targets $y_i$, LSTD solves directly for the linear TD fixed point where the total semi-gradient TD($\lambda$) update over $\mathcal{D}$ vanishes ($\sum_{i=1}^N \mathbf{z}_i \delta_i = \mathbf{0}$):
   $$\mathbf{A} = \sum_{i=1}^N \mathbf{z}_i (\mathbf{x}_i - \gamma \mathbf{x}_i')^\top + \lambda_{\text{reg}}\mathbf{I}, \qquad \mathbf{b} = \sum_{i=1}^N \mathbf{z}_i r_i, \qquad \mathbf{w}_{\text{LSTD}} = \mathbf{A}^{-1}\mathbf{b}$$
   (with $\mathbf{z}_i = \mathbf{x}_i$ for $\lambda = 0$). Unlike $\mathbf{X}^\top\mathbf{X}$, the matrix $\mathbf{A}$ is **non-symmetric**, so we solve $\mathbf{A}\mathbf{w} = \mathbf{b}$ via general LU (`np.linalg.solve` / `torch.linalg.solve`). LSTD achieves maximum statistical efficiency at $O(d^3)$ direct solve cost, or **$O(d^2)$ incremental cost** via the **Sherman–Morrison matrix inversion lemma** (Bradtke & Barto, 1996):
   $$\mathbf{A}_t^{-1} = \mathbf{A}_{t-1}^{-1} - \frac{\mathbf{A}_{t-1}^{-1}\mathbf{z}_t (\mathbf{x}_t - \gamma \mathbf{x}_{t}')^\top \mathbf{A}_{t-1}^{-1}}{1 + (\mathbf{x}_t - \gamma \mathbf{x}_{t}')^\top \mathbf{A}_{t-1}^{-1}\mathbf{z}_t}$$
   Extending LSTD to action-values $\mathbf{x}(s_i, a_i)$ inside approximate policy iteration yields **LSPI / LSTDQ** (Lagoudakis & Parr, 2003).
3. **SGD with Experience Replay (Lin, 1992):** To retain batch sample reuse *without* $O(d^3)$ inversions or $O(d^2)$ covariance matrices—and to prepare for non-linear neural networks—we store transitions in a replay buffer $\mathcal{D}$, repeatedly sample mini-batches $(s_i, a_i, y_i) \sim \mathcal{D}$, and apply SGD steps. Under on-policy data, Experience Replay converges to the exact same fixed point $\mathbf{w}_{\text{LSTD}}$ while scaling linearly $O(d)$ per mini-batch, decorrelating sequential robot frames and bridging directly to Deep Q-Networks in Module 11.

---

## 3. Worked SO-101 Examples

### Example 1 — SO-101 Problem Formulation: Continuous $(q, \dot{q})$ Value Surface

Consider training a linear VFA controller on [`SO101SimEnv`](../so101-guide.md#L137-L194) to reach a fixed tabletop target $p_{\text{target}} = (0.24, 0.06, 0.05)\text{ m}$ smoothly from arbitrary initial poses:
- **Continuous State $\mathcal{S} \subset \mathbb{R}^{18}$:** Using the exact joint order $q = [\text{shoulder\_pan}, \text{shoulder\_lift}, \text{elbow\_flex}, \text{wrist\_flex}, \text{wrist\_roll}, \text{gripper}]^\top \in \mathbb{R}^6$, velocities $\dot{q} \in \mathbb{R}^6$, end-effector position $p_{\text{ee}} \in \mathbb{R}^3$, and target offset $p_{\text{target}} - p_{\text{ee}}$. For the 3 primary reaching joints (`shoulder_pan`, `shoulder_lift`, `elbow_flex`), the encoder $\boldsymbol{\phi}(q_{0:3}, \dot{q}_{0:3}) \in \mathbb{R}^d$ combines 3D position RBFs with 2D joint-velocity RBFs $(q_i, \dot{q}_i)$.
- **Actions $\mathcal{A}$:** $7$ safe joint-delta primitives ($\pm 0.05\text{ rad}$ on each of `shoulder_pan`, `shoulder_lift`, `elbow_flex`, plus hold $\mathbf{0}$) executed at $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$).
- **Reward $R(s, a, s')$:**
  $$r_t = -\|p_{\text{ee}} - p_{\text{target}}\|_2 - 0.01\|\Delta q_t\|_2^2 - 1.0 \cdot \mathbb{I}[z_{\text{ee}} < 0.015\text{ m}] + 5.0 \cdot \mathbb{I}[\|p_{\text{ee}} - p_{\text{target}}\|_2 < 0.025\text{ m}]$$
- **Constraints:** Joint limits $[-1.92, 1.92]$, $[-1.75, 1.75]$, $[-1.69, 1.69]\text{ rad}$, tabletop Z-floor $z_{\text{ee}} \ge 0.015\text{ m}$, and discount $\gamma = 0.95$.

---

### Example 2 — Step-by-Step Numerical Walkthrough (Backward-View TD($\lambda$) & LSTD)

Suppose we evaluate a reaching policy using 3 RBF centers over $s = (q_{\text{lift}}, \dot{q}_{\text{lift}})$ for `shoulder_lift`:
$\mathbf{c}_1 = (0.40, 0.00)$, $\mathbf{c}_2 = (0.80, -0.30)$, $\mathbf{c}_3 = (1.10, 0.00)$ with axis widths $\boldsymbol{\sigma} = (0.35, 0.40)$:

$$\phi_i(s) = \exp\!\left(-\frac{1}{2}\left[\left(\frac{q_{\text{lift}} - c_{i,1}}{0.35}\right)^2 + \left(\frac{\dot{q}_{\text{lift}} - c_{i,2}}{0.40}\right)^2\right]\right)$$

Observe a 3-state trajectory with $\gamma = 0.9$, $\lambda = 0.5$, $\alpha = 0.2$, initial weights $\mathbf{w}_0 = [-2.0, -1.0, 1.5]^\top$, and $\mathbf{z}_{-1} = [0, 0, 0]^\top$:
- $s_0 = (0.50, -0.20) \implies \mathbf{x}_0 = [0.8472, 0.6713, 0.2030]^\top$
- $s_1 = (0.75, -0.25) \implies \mathbf{x}_1 = [0.4989, 0.9821, 0.4989]^\top$
- $s_2 = (1.00, -0.05) \implies \mathbf{x}_2 = [0.2283, 0.6987, 0.9525]^\top$

**Step $t = 0$ ($s_0 \to s_1$, $r_1 = -0.35$):**
1. Current estimates: $\hat{V}(s_0, \mathbf{w}_0) = \mathbf{w}_0^\top \mathbf{x}_0 = -2.0(0.8472) - 1.0(0.6713) + 1.5(0.2030) = -2.0611$, and $\hat{V}(s_1, \mathbf{w}_0) = -1.2316$.
2. TD error: $\delta_0 = -0.35 + 0.9(-1.2316) - (-2.0611) = +0.6027$.
3. Trace & weight update: $\mathbf{z}_0 = 0.9(0.5)\mathbf{0} + \mathbf{x}_0 = [0.8472, 0.6713, 0.2030]^\top$:
   $$\mathbf{w}_1 = \mathbf{w}_0 + 0.2(0.6027)\mathbf{z}_0 = [-1.8979, -0.9191, 1.5245]^\top$$

**Step $t = 1$ ($s_1 \to s_2$, $r_2 = -0.15$):**
1. Re-evaluate with $\mathbf{w}_1$: $\hat{V}(s_1, \mathbf{w}_1) = -1.0890$, $\hat{V}(s_2, \mathbf{w}_1) = +0.3767$.
2. TD error: $\delta_1 = -0.15 + 0.9(0.3767) - (-1.0890) = +1.2780$.
3. Accumulate trace & update: $\mathbf{z}_1 = 0.45\,\mathbf{z}_0 + \mathbf{x}_1 = [0.8802, 1.2842, 0.5903]^\top$:
   $$\mathbf{w}_2 = \mathbf{w}_1 + 0.2(1.2780)\mathbf{z}_1 = [-1.6729, -0.5908, 1.6754]^\top$$

Notice how $z_{1,1} = 0.8802$ keeps assigning positive credit back to the earlier $\mathbf{c}_1$ basis function! If we also observe $s_2 \to \text{terminal}$ with $r_3 = +2.00$ and solve the 3-transition batch **LSTD** system $\mathbf{A} = \mathbf{X}^\top(\mathbf{X} - \gamma \mathbf{X}') + 10^{-4}\mathbf{I}$, $\mathbf{b} = \mathbf{X}^\top \mathbf{r}$, we obtain the closed-form fixed point $\mathbf{w}_{\text{LSTD}} = [0.4149, 0.7223, 1.4702]^\top$ in a single solve, yielding $\hat{V}_{\text{LSTD}}(s_0, s_1, s_2) = [1.1349, 1.6499, 1.9998]^\top$.

---

### Example 3 — Runnable Python Implementation: Linear SARSA($\lambda$) & LSTD on SO-101

The self-contained NumPy script below trains a **Linear SARSA($\lambda$)** reaching controller using **Multi-Resolution RBFs** over $(q, \dot{q})$ on `shoulder_pan`, `shoulder_lift`, and `elbow_flex`, then fits a batch **LSTD** value surface and compares it against **SGD with Experience Replay** on the collected replay transitions.

```python
import numpy as np

# Exact LeRobot SO-101 joint order and physical limits (rad)
JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]
JOINT_LOW = np.array([-1.92, -1.75, -1.69, -1.66, -2.74, 0.00], dtype=np.float64)
JOINT_HIGH = np.array([1.92, 1.75, 1.69, 1.66, 2.74, 1.75], dtype=np.float64)


def so101_fk(q: np.ndarray) -> np.ndarray:
    pan, lift, elbow, wrist_f, _, _ = q
    l1, l2, l3, z0 = 0.116, 0.135, 0.134, 0.115
    t1, t2, t3 = lift, lift + elbow, lift + elbow + wrist_f
    r = l1 * np.sin(t1) + l2 * np.sin(t2) + l3 * np.sin(t3)
    z = z0 + l1 * np.cos(t1) + l2 * np.cos(t2) + l3 * np.cos(t3)
    return np.array([r * np.cos(pan), r * np.sin(pan), z], dtype=np.float64)


class MultiResRBFEncoder:
    """Multi-resolution RBFs over (q, q_dot) for shoulder_pan, shoulder_lift, elbow_flex."""

    def __init__(self):
        self.c_coarse = np.array(np.meshgrid(
            np.linspace(-0.5, 0.8, 3), np.linspace(0.1, 1.3, 3),
            np.linspace(0.2, 1.4, 3), indexing="ij",
        )).reshape(3, -1).T
        self.c_fine = np.array(np.meshgrid(
            np.linspace(-0.3, 0.7, 5), np.linspace(0.2, 1.2, 5),
            np.linspace(0.3, 1.3, 5), indexing="ij",
        )).reshape(3, -1).T
        self.c_vel = [
            np.array(np.meshgrid(np.linspace(lo, hi, 3), np.linspace(-1.0, 1.0, 3),
                                 indexing="ij")).reshape(2, -1).T
            for lo, hi in [(-0.4, 0.8), (0.1, 1.3), (0.2, 1.4)]
        ]
        self.dim = 1 + len(self.c_coarse) + len(self.c_fine) + 3 * 9

    def __call__(self, q3: np.ndarray, qd3: np.ndarray) -> np.ndarray:
        fc = np.exp(-0.5 * np.sum(((q3 - self.c_coarse) / np.array([0.55, 0.50, 0.50])) ** 2, axis=1))
        ff = np.exp(-0.5 * np.sum(((q3 - self.c_fine) / np.array([0.16, 0.16, 0.16])) ** 2, axis=1))
        fc /= fc.sum() + 1e-8
        ff /= ff.sum() + 1e-8
        fv = []
        for i in range(3):
            v = np.exp(-0.5 * np.sum(
                ((np.array([q3[i], qd3[i]]) - self.c_vel[i]) / np.array([0.45, 0.75])) ** 2, axis=1
            ))
            fv.append(v / (v.sum() + 1e-8))
        return np.concatenate([[0.2], fc, ff, *fv])


# 7 safe joint-delta primitives (rad) on [shoulder_pan, shoulder_lift, elbow_flex]
ACTIONS = np.array([
    [ 0.05,  0.00,  0.00], [-0.05,  0.00,  0.00],
    [ 0.00,  0.05,  0.00], [ 0.00, -0.05,  0.00],
    [ 0.00,  0.00,  0.05], [ 0.00,  0.00, -0.05],
    [ 0.00,  0.00,  0.00],
], dtype=np.float64)
TARGET = np.array([0.24, 0.06, 0.05], dtype=np.float64)


def run_so101_linear_sarsa(episodes: int = 300, seed: int = 42):
    rng = np.random.default_rng(seed)
    enc = MultiResRBFEncoder()
    W = np.zeros((len(ACTIONS), enc.dim), dtype=np.float64)
    gamma, lam, alpha = 0.95, 0.70, 0.35
    replay = []

    def eps_greedy(phi: np.ndarray, eps: float) -> int:
        if rng.random() < eps:
            return int(rng.integers(len(ACTIONS)))
        return int(np.argmax(W @ phi))

    ep_returns = []
    for ep in range(episodes):
        eps = max(0.03, 0.40 * (0.982 ** ep))
        q = np.array([rng.uniform(-0.2, 0.45), rng.uniform(0.25, 0.65),
                      rng.uniform(0.55, 0.95), 0.45, 0.0, 1.20], dtype=np.float64)
        qd = np.zeros(6, dtype=np.float64)
        z = np.zeros_like(W)
        phi = enc(q[:3], qd[:3])
        a = eps_greedy(phi, eps)
        ret = 0.0

        for _ in range(70):
            prev_q = q.copy()
            dq = np.zeros(6, dtype=np.float64)
            dq[:3] = ACTIONS[a]
            next_q = np.clip(q + dq, JOINT_LOW, JOINT_HIGH)
            coll = so101_fk(next_q)[2] < 0.015
            if coll:
                next_q[1:4] = prev_q[1:4]
            next_qd = (next_q - prev_q) / 0.05

            dist = float(np.linalg.norm(so101_fk(next_q) - TARGET))
            r = -dist - 0.01 * float(np.sum(ACTIONS[a] ** 2)) - (1.0 if coll else 0.0)
            reached = dist < 0.025
            if reached:
                r += 5.0
            ret += r

            next_phi = enc(next_q[:3], next_qd[:3])
            if ep >= episodes - 60:
                replay.append((phi, r, next_phi, reached))

            z *= gamma * lam
            z[a] += phi
            if reached:
                delta = r - float(W[a] @ phi)
                W += alpha * delta * z
                break
            next_a = eps_greedy(next_phi, eps)
            delta = r + gamma * float(W[next_a] @ next_phi) - float(W[a] @ phi)
            W += alpha * delta * z
            q, qd, phi, a = next_q, next_qd, next_phi, next_a
        ep_returns.append(ret)

    # Greedy evaluation across 30 randomized initial poses
    eval_dists = []
    for _ in range(30):
        q = np.array([rng.uniform(-0.2, 0.45), rng.uniform(0.25, 0.65),
                      rng.uniform(0.55, 0.95), 0.45, 0.0, 1.20], dtype=np.float64)
        qd = np.zeros(6, dtype=np.float64)
        for _ in range(70):
            a = int(np.argmax(W @ enc(q[:3], qd[:3])))
            prev_q = q.copy()
            dq = np.zeros(6, dtype=np.float64)
            dq[:3] = ACTIONS[a]
            next_q = np.clip(q + dq, JOINT_LOW, JOINT_HIGH)
            if so101_fk(next_q)[2] < 0.015:
                next_q[1:4] = prev_q[1:4]
            qd = (next_q - prev_q) / 0.05
            q = next_q
            if np.linalg.norm(so101_fk(q) - TARGET) < 0.025:
                break
        eval_dists.append(float(np.linalg.norm(so101_fk(q) - TARGET)))

    # Batch LSTD closed-form state-value fit vs. Experience Replay SGD
    X = np.array([t[0] for t in replay])
    r_vec = np.array([t[1] for t in replay])
    Xp = np.array([np.zeros(enc.dim) if t[3] else t[2] for t in replay])
    A = X.T @ (X - gamma * Xp) + 1e-3 * np.eye(enc.dim)
    w_lstd = np.linalg.solve(A, X.T @ r_vec)

    w_er = np.zeros(enc.dim, dtype=np.float64)
    for _ in range(1500):
        idx = rng.integers(len(replay), size=32)
        xb, rb, xpb = X[idx], r_vec[idx], Xp[idx]
        targets = rb + gamma * (xpb @ w_er)
        w_er += 0.30 * (xb.T @ (targets - xb @ w_er)) / len(idx)

    rmse_gap = float(np.sqrt(np.mean((X @ w_lstd - X @ w_er) ** 2)))
    print(f"Early 20-ep return: {np.mean(ep_returns[:20]):.2f} | Final 20-ep return: {np.mean(ep_returns[-20:]):.2f}")
    print(f"Greedy eval (30 eps): mean dist = {np.mean(eval_dists):.4f} m | success (<2.5 cm) = {np.mean(np.array(eval_dists) < 0.025) * 100:.1f}%")
    print(f"Batch LSTD vs Experience-Replay SGD V(s) RMSE gap on {len(replay)} transitions: {rmse_gap:.4f}")


if __name__ == "__main__":
    run_so101_linear_sarsa()
```

Observed output from running the script:
```text
Early 20-ep return: -13.80 | Final 20-ep return: 2.48
Greedy eval (30 eps): mean dist = 0.0219 m | success (<2.5 cm) = 100.0%
Batch LSTD vs Experience-Replay SGD V(s) RMSE gap on 1327 transitions: 0.3100
```

---

### Example 4 — Algorithm Comparison & Real-World LeRobot Case

When bridging from `SO101SimEnv` to `gym_hil` and physical **LeRobot** workflows (`so101_leader` Parquet demonstrations $\rightarrow$ `so101_follower` policy evaluation), we must choose both the **feature basis** and the **optimizer**:

1. **Tile Coding vs. Multi-Resolution RBFs (Basis Choice):**
   - Running a 4-tiling $5\times5\times5$ Tile Coder on the same 3-joint reaching setup yields crisp cell boundaries and reaches $97\%$ greedy success ($0.0201\text{ m}$ mean distance in 250 episodes), because local tiles decouple the target sphere from surrounding states.
   - However, tile coding's piecewise-constant surface jumps abruptly whenever `shoulder_lift` or `elbow_flex` crosses a tile edge, causing action switching/chattering. **Multi-Resolution RBFs** smooth those transitions continuously across $(q, \dot{q})$ and converge to $100\%$ success ($0.0219\text{ m}$ mean distance) with $180$ total features.
2. **Online TD($\lambda$) vs. Batch LSTD vs. Experience-Replay SGD (LeRobot Replay Bridge):**
   - Suppose you collect $N = 2{,}000$ transitions via `lerobot-record` from `so101_leader` teleoperation into a Parquet replay dataset.
   - **Online Semi-Gradient TD($\lambda$)** ($O(d)$ per step) adapts live at $20\text{ Hz}$ during `so101_follower` rollouts, but wastes logged offline demos unless re-streamed.
   - **Batch LSTD** solves $\mathbf{w}_{\text{LSTD}} = \mathbf{A}^{-1}\mathbf{b}$ in one $O(d^3)$ linear solve—instantaneous for $d = 180$—giving an immediate, zero-step-size-tuning critic warm-start from `so101_leader` logs.
   - **SGD with Experience Replay** scales linearly in $d$ while reusing the exact same LeRobot replay buffer, letting you swap linear $\mathbf{w}^\top \mathbf{x}(s, a)$ directly for deep neural critics in `gym_hil` / HIL-SERL (Modules 11 and 15).

---

### Example 5 — Hand Calculation: Tile Coding Step-Size Scaling, 2D $(q, \dot{q})$ Offsets, & 12V STS3215 Load

Consider encoding `(shoulder_lift, shoulder_lift_dot)` at $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$) over $q_{\text{lift}} \in [0.0, 1.2]\text{ rad}$ and $\dot{q}_{\text{lift}} \in [-1.0, 1.0]\text{ rad/s}$ using **$m = 4$ offset tilings**, each a $4 \times 4$ grid ($d = 4 \times 16 = 64$ binary features) with tile cell width $(\Delta q_{\text{tile}}, \Delta \dot{q}_{\text{tile}}) = (0.40\text{ rad}, 0.80\text{ rad/s})$ and tiling origins:

$$(o_q^{(k)}, o_{\dot{q}}^{(k)}) = (-0.10\,k,\; -1.60 + 0.20\,k), \qquad k \in \{0, 1, 2, 3\}$$

For any state $(q_{\text{lift}}, \dot{q}_{\text{lift}})$, the active index in tiling $k$ is $\text{idx}_k = 16k + 4 i_q^{(k)} + i_{\dot{q}}^{(k)}$ where $i_q^{(k)} = \lfloor (q_{\text{lift}} - o_q^{(k)}) / 0.40 \rfloor$ and $i_{\dot{q}}^{(k)} = \lfloor (\dot{q}_{\text{lift}} - o_{\dot{q}}^{(k)}) / 0.80 \rfloor$.

1. **Active tiles & exact overlap across two $20\text{ Hz}$ states:**
   - **State $s_0 = (0.45\text{ rad}, -0.30\text{ rad/s})$** (safe hover, 12V STS3215 load $\tau_{\text{load}} = 380/1000$):
     - $k = 0$: $(\lfloor 0.45/0.40 \rfloor, \lfloor 1.30/0.80 \rfloor) = (1, 1) \implies \text{idx}_0 = 5$.
     - $k = 1$: $(\lfloor 0.55/0.40 \rfloor, \lfloor 1.10/0.80 \rfloor) = (1, 1) \implies \text{idx}_1 = 21$.
     - $k = 2$: $(\lfloor 0.65/0.40 \rfloor, \lfloor 0.90/0.80 \rfloor) = (1, 1) \implies \text{idx}_2 = 37$.
     - $k = 3$: $(\lfloor 0.75/0.40 \rfloor, \lfloor 0.70/0.80 \rfloor) = (1, 0) \implies \text{idx}_3 = 52$.
     So $\mathbf{x}(s_0)$ has exactly $4$ ones at $\{5, 21, 37, 52\}$ and $\|\mathbf{x}(s_0)\|_2^2 = 4$.
   - **State $s_2 = (0.45\text{ rad}, +0.10\text{ rad/s})$** (slow descent one tick later, 12V STS3215 load $\tau_{\text{load}} = 510/1000$):
     - Evaluating $(i_q^{(k)}, i_{\dot{q}}^{(k)})$ gives $(1,2), (1,1), (1,1), (1,1) \implies$ active indices $\{6, 21, 37, 53\}$.
     - Notice $\mathbf{x}(s_0)^\top \mathbf{x}(s_2) = 2$: exactly **$2/4 = 50\%$** of tiles (`21` and `37`) are shared!
2. **Why $\alpha = \alpha_0 / m$ is mandatory:** Starting from $\mathbf{w}_0 = \mathbf{0}$, suppose $s_0$ observes TD error $\delta_0 = -1.20$ with desired fractional step $\alpha_0 = 0.40$:
   - **Unscaled ($\alpha = 0.40$):** $\mathbf{w}_1 = 0.40(-1.20)\mathbf{x}(s_0) = -0.48\,\mathbf{x}(s_0)$, yielding $\hat{V}(s_0, \mathbf{w}_1) = 4(-0.48) = -1.92$—overshooting the target $-1.20$ by **$60\%$** and inducing oscillatory servo chatter at $20\text{ Hz}$!
   - **Scaled ($\alpha = \alpha_0 / m = 0.40 / 4 = 0.10$):** $\mathbf{w}_1 = 0.10(-1.20)\mathbf{x}(s_0) = -0.12\,\mathbf{x}(s_0)$, yielding $\hat{V}(s_0, \mathbf{w}_1) = 4(-0.12) = -0.48$ (exact $40\%$ move toward $-1.20$ without overshoot), while $s_2$ immediately generalizes to $\hat{V}(s_2, \mathbf{w}_1) = 2(-0.12) = -0.24$.
3. **Why conjunctive 2D tiles outperform additive features:** At $(q_{\text{lift}}, \dot{q}_{\text{lift}}) = (0.45\text{ rad}, +0.50\text{ rad/s})$, downward speed is safe high above the table (load $410/1000$, high value $+1.5$), whereas at $(1.15\text{ rad}, +0.50\text{ rad/s})$ the exact same $+0.50\text{ rad/s}$ velocity risks slamming the tabletop (load $830/1000$, value $-4.0$). Because an additive model $w_q(q) + w_{\dot{q}}(\dot{q})$ forces identical velocity offsets at $q = 0.45$ and $q = 1.15$, only **conjunctive 2D tiles** over $(q_{\text{lift}}, \dot{q}_{\text{lift}})$ can represent the braking penalty specifically near $q_{\text{lift}} = 1.15\text{ rad}$.

---

### Example 6 — Hand Calculation: Projection Bound (Tsitsiklis–Van Roy) & Off-Policy Divergence

Model a 2-state SO-101 reaching Markov Reward Process at $20\text{ Hz}$ ($\gamma = 0.90$) with 1D linear feature $\mathbf{X} = [x(s_1), x(s_2)]^\top = [1, 2]^\top$:
- **State $s_1$:** Safe hover ($q_{\text{lift}} = 0.45\text{ rad}$, 12V STS3215 load $350/1000$), reward $r_1 = -0.20$.
- **State $s_2$:** Low extended reach ($q_{\text{lift}} = 1.15\text{ rad}$, 12V STS3215 load $780/1000$), reward $r_2 = -1.40$.

**Part A — On-Policy Projection vs. $\text{TD}(0)$ Fixed Point:** Let $\mathbf{P} = \begin{bmatrix} 0.7 & 0.3 \\ 0.3 & 0.7 \end{bmatrix}$ so the stationary on-policy distribution is $d^\pi = [0.5, 0.5]^\top$ ($\mathbf{D} = \text{diag}(0.5, 0.5)$).
1. **Exact $V^\pi$:** Solving $(\mathbf{I} - 0.90\mathbf{P}) V^\pi = \mathbf{r}$ gives:
   $$(\mathbf{I} - 0.90\mathbf{P}) = \begin{bmatrix} 0.37 & -0.27 \\ -0.27 & 0.37 \end{bmatrix} \implies V^\pi = \begin{bmatrix} -7.0625 \\ -8.9375 \end{bmatrix}$$
2. **Best $\overline{\text{VE}}$ projection ($\mathbf{w}_{\text{MC}}$):**
   $$w_{\text{MC}} = \frac{\mathbf{X}^\top \mathbf{D} V^\pi}{\mathbf{X}^\top \mathbf{D} \mathbf{X}} = \frac{0.5(1)(-7.0625) + 0.5(2)(-8.9375)}{0.5(1^2 + 2^2)} = \frac{-12.46875}{2.5} = -4.9875$$
   yielding $\hat{V}_{\text{MC}} = [-4.9875, -9.9750]^\top$ and $\text{RMSE}(\mathbf{w}_{\text{MC}}) = \sqrt{0.5(2.075^2 + 1.0375^2)} = 1.6404$.
3. **On-Policy $\text{TD}(0)$ Fixed Point ($\mathbf{w}_{\text{TD}}$):**
   $$A_{\text{TD}} = \mathbf{X}^\top \mathbf{D} (\mathbf{I} - 0.90\mathbf{P})\mathbf{X} = 0.5\begin{bmatrix} 1 & 2 \end{bmatrix}\begin{bmatrix} 0.37 & -0.27 \\ -0.27 & 0.37 \end{bmatrix}\begin{bmatrix} 1 \\ 2 \end{bmatrix} = 0.5\big(1(-0.17) + 2(0.47)\big) = 0.3850$$
   $$b_{\text{TD}} = \mathbf{X}^\top \mathbf{D} \mathbf{r} = 0.5\big(1(-0.20) + 2(-1.40)\big) = -1.5000 \implies w_{\text{TD}} = \frac{-1.5000}{0.3850} = -\frac{300}{77} \approx -3.8961$$
   This gives $\hat{V}_{\text{TD}} \approx [-3.8961, -7.7922]^\top$ and $\text{RMSE}(\mathbf{w}_{\text{TD}}) = 2.3809 > 1.6404$, yet well within the **Tsitsiklis–Van Roy (1997) bound**:
   $$\frac{1}{\sqrt{1 - \gamma^2}} \text{RMSE}(\mathbf{w}_{\text{MC}}) = \frac{1}{\sqrt{1 - 0.90^2}}(1.6404) = 3.7634 \ge 2.3809$$

**Part B — Off-Policy Deadly Triad Divergence:** Now suppose transitions come from deterministic downward trajectories $\mathbf{P}_{\text{off}} = \begin{bmatrix} 0 & 1 \\ 0 & 1 \end{bmatrix}$ ($s_1 \to s_2 \to s_2$), replayed with skewed `so101_leader` buffer weights $\mu = [0.85, 0.15]^\top$ (mostly hover states, few low-reach samples). Since $(\mathbf{I} - 0.90\mathbf{P}_{\text{off}})\mathbf{X} = [1 - 1.8, 2 - 1.8]^\top = [-0.80, +0.20]^\top$:
$$A_{\text{off}} = \mathbf{X}^\top \mathbf{D}_\mu (\mathbf{I} - 0.90\mathbf{P}_{\text{off}})\mathbf{X} = 0.85(1)(-0.80) + 0.15(2)(0.20) = -0.68 + 0.06 = -0.6200 < 0$$
Because $A_{\text{off}} < 0$, expected semi-gradient $\text{TD}(0)$ updates at $\alpha = 0.10$ multiply weight error by $1 - \alpha A_{\text{off}} = 1.0620$ every step—amplifying errors by $1.062^{20} \approx 3.33\times$ per second at $20\text{ Hz}$!

---

### Example 7 — Runnable PyTorch Implementation: Tile-Coded & Multi-Res RBF Linear VFA + LSTD on SO-101

The self-contained PyTorch script below implements both `SO101TileCoderTorch` ($m = 4$ offset $5\times5\times5$ grids, $d = 500$, scaled $\alpha = \alpha_0 / m$) and `SO101MultiResRBFTorch` ($d = 180$ coarse + fine + $(q_i, \dot{q}_i)$ velocity RBFs) as `nn.Module` encoders over exact SO-101 joints (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`), trains `nn.Linear` Q-networks with **Backward-View SARSA($\lambda$)** while penalizing excessive **12V STS3215 load**, and compares **Batch LSTD (`torch.linalg.solve`)** against **PyTorch SGD with Experience Replay**.

```python
import torch
import torch.nn as nn

# Exact LeRobot SO-101 joint order and physical limits (rad)
JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]
JOINT_LOW = torch.tensor([-1.92, -1.75, -1.69, -1.66, -2.74, 0.00], dtype=torch.float64)
JOINT_HIGH = torch.tensor([1.92, 1.75, 1.69, 1.66, 2.74, 1.75], dtype=torch.float64)
TARGET = torch.tensor([0.24, 0.06, 0.05], dtype=torch.float64)
DT = 0.05  # 20 Hz control loop

# 7 safe joint-delta primitives (rad) on [shoulder_pan, shoulder_lift, elbow_flex]
ACTIONS = torch.tensor([
    [ 0.05,  0.00,  0.00], [-0.05,  0.00,  0.00],
    [ 0.00,  0.05,  0.00], [ 0.00, -0.05,  0.00],
    [ 0.00,  0.00,  0.05], [ 0.00,  0.00, -0.05],
    [ 0.00,  0.00,  0.00],
], dtype=torch.float64)


def so101_fk_torch(q: torch.Tensor) -> torch.Tensor:
    """Compute 3D SO-101 end-effector coordinates (x, y, z) in meters."""
    pan, lift, elbow, wrist_f = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    l1, l2, l3, z0 = 0.116, 0.135, 0.134, 0.115
    t1, t2, t3 = lift, lift + elbow, lift + elbow + wrist_f
    r = l1 * torch.sin(t1) + l2 * torch.sin(t2) + l3 * torch.sin(t3)
    z = z0 + l1 * torch.cos(t1) + l2 * torch.cos(t2) + l3 * torch.cos(t3)
    return torch.stack([r * torch.cos(pan), r * torch.sin(pan), z], dim=-1)


def sts3215_load_norm(q: torch.Tensor, qd: torch.Tensor) -> float:
    """Normalized 12V Feetech STS3215 shoulder_lift load in [0, 1000]."""
    grav = 380.0 * abs(float(torch.sin(q[1]))) + 160.0 * abs(float(torch.sin(q[1] + q[2])))
    dyn = 120.0 * float(torch.linalg.norm(qd[:3]))
    return min(1000.0, grav + dyn)


class SO101TileCoderTorch(nn.Module):
    """m=4 offset tilings over (shoulder_pan, shoulder_lift, elbow_flex) -> 4x5x5x5 grids (dim=500)."""

    def __init__(self, n_tilings: int = 4, bins: int = 5):
        super().__init__()
        self.n_tilings = n_tilings
        self.bins = bins
        self.dim = n_tilings * (bins ** 3)
        low = torch.tensor([-0.6, 0.0, 0.1], dtype=torch.float64)
        high = torch.tensor([0.9, 1.5, 1.5], dtype=torch.float64)
        width = (high - low) / (bins - 1)
        offsets = torch.arange(n_tilings, dtype=torch.float64).unsqueeze(1) * (width / n_tilings)
        self.register_buffer("origins", low.unsqueeze(0) - offsets)
        self.register_buffer("width", width)
        self.register_buffer("strides", torch.tensor([bins * bins, bins, 1], dtype=torch.long))
        self.register_buffer("tiling_offsets", torch.arange(n_tilings, dtype=torch.long) * (bins ** 3))

    def forward(self, q3: torch.Tensor, qd3: torch.Tensor) -> torch.Tensor:
        idx3 = torch.floor((q3.unsqueeze(0) - self.origins) / self.width).long().clamp(0, self.bins - 1)
        local_idx = (idx3 * self.strides).sum(dim=-1)
        feat = torch.zeros(self.dim, dtype=torch.float64)
        feat[self.tiling_offsets + local_idx] = 1.0
        return feat


class SO101MultiResRBFTorch(nn.Module):
    """Multi-resolution normalized RBFs over (q, q_dot) for SO-101 reaching joints (dim=180)."""

    def __init__(self):
        super().__init__()
        c_coarse = torch.stack(torch.meshgrid(
            torch.linspace(-0.5, 0.8, 3, dtype=torch.float64),
            torch.linspace(0.1, 1.3, 3, dtype=torch.float64),
            torch.linspace(0.2, 1.4, 3, dtype=torch.float64), indexing="ij",
        )).reshape(3, -1).T
        c_fine = torch.stack(torch.meshgrid(
            torch.linspace(-0.3, 0.7, 5, dtype=torch.float64),
            torch.linspace(0.2, 1.2, 5, dtype=torch.float64),
            torch.linspace(0.3, 1.3, 5, dtype=torch.float64), indexing="ij",
        )).reshape(3, -1).T
        c_vel = torch.stack([
            torch.stack(torch.meshgrid(
                torch.linspace(lo, hi, 3, dtype=torch.float64),
                torch.linspace(-1.0, 1.0, 3, dtype=torch.float64), indexing="ij",
            )).reshape(2, -1).T
            for lo, hi in [(-0.4, 0.8), (0.1, 1.3), (0.2, 1.4)]
        ])
        self.register_buffer("c_coarse", c_coarse)
        self.register_buffer("c_fine", c_fine)
        self.register_buffer("c_vel", c_vel)
        self.register_buffer("sig_c", torch.tensor([0.55, 0.50, 0.50], dtype=torch.float64))
        self.register_buffer("sig_f", torch.tensor([0.16, 0.16, 0.16], dtype=torch.float64))
        self.register_buffer("sig_v", torch.tensor([0.45, 0.75], dtype=torch.float64))
        self.dim = 1 + len(c_coarse) + len(c_fine) + 3 * 9

    def forward(self, q3: torch.Tensor, qd3: torch.Tensor) -> torch.Tensor:
        fc = torch.exp(-0.5 * torch.sum(((q3 - self.c_coarse) / self.sig_c) ** 2, dim=1))
        ff = torch.exp(-0.5 * torch.sum(((q3 - self.c_fine) / self.sig_f) ** 2, dim=1))
        fc = fc / (fc.sum() + 1e-8)
        ff = ff / (ff.sum() + 1e-8)
        fvs = []
        for i in range(3):
            pair = torch.stack([q3[i], qd3[i]])
            fv = torch.exp(-0.5 * torch.sum(((pair - self.c_vel[i]) / self.sig_v) ** 2, dim=1))
            fvs.append(fv / (fv.sum() + 1e-8))
        return torch.cat([torch.tensor([0.2], dtype=torch.float64), fc, ff, *fvs])


def train_sarsa_torch(encoder: nn.Module, alpha: float, episodes: int = 300, seed: int = 42):
    gen = torch.Generator().manual_seed(seed)
    q_net = nn.Linear(encoder.dim, len(ACTIONS), bias=False, dtype=torch.float64)
    nn.init.zeros_(q_net.weight)
    gamma, lam = 0.95, 0.70
    replay, returns = [], []

    def sample_init():
        u = torch.rand(3, generator=gen, dtype=torch.float64)
        return torch.tensor(
            [-0.2 + 0.65 * u[0], 0.25 + 0.40 * u[1], 0.55 + 0.40 * u[2], 0.45, 0.0, 1.20],
            dtype=torch.float64,
        )

    for ep in range(episodes):
        eps = max(0.03, 0.40 * (0.982 ** ep))
        q = sample_init()
        qd = torch.zeros(6, dtype=torch.float64)
        z = torch.zeros_like(q_net.weight)
        with torch.no_grad():
            phi = encoder(q[:3], qd[:3])
            a = int(torch.randint(len(ACTIONS), (1,), generator=gen)) if float(torch.rand(1, generator=gen)) < eps else int(torch.argmax(q_net(phi)))
        ep_ret = 0.0

        for _ in range(70):
            prev_q = q.clone()
            dq = torch.zeros(6, dtype=torch.float64)
            dq[:3] = ACTIONS[a]
            next_q = torch.clamp(q + dq, JOINT_LOW, JOINT_HIGH)
            coll = bool(so101_fk_torch(next_q)[2] < 0.015)
            if coll:
                next_q[1:4] = prev_q[1:4]
            next_qd = (next_q - prev_q) / DT
            dist = float(torch.linalg.norm(so101_fk_torch(next_q) - TARGET))
            load_pen = 0.02 * max(0.0, (sts3215_load_norm(next_q, next_qd) - 700.0) / 300.0)
            reached = dist < 0.025
            r = -dist - 0.01 * float(torch.sum(ACTIONS[a] ** 2)) - (1.0 if coll else 0.0) - load_pen + (5.0 if reached else 0.0)
            ep_ret += r

            with torch.no_grad():
                next_phi = encoder(next_q[:3], next_qd[:3])
                if ep >= episodes - 60:
                    replay.append((phi.clone(), r, next_phi.clone(), reached))

                z.mul_(gamma * lam)
                z[a].add_(phi)
                q_curr = float(q_net(phi)[a])
                if reached:
                    q_net.weight.add_(alpha * (r - q_curr) * z)
                    break
                next_a = int(torch.randint(len(ACTIONS), (1,), generator=gen)) if float(torch.rand(1, generator=gen)) < eps else int(torch.argmax(q_net(next_phi)))
                q_next = float(q_net(next_phi)[next_a])
                delta = r + gamma * q_next - q_curr
                q_net.weight.add_(alpha * delta * z)
            q, qd, phi, a = next_q, next_qd, next_phi, next_a
        returns.append(ep_ret)

    # Greedy evaluation across 30 randomized initial poses
    eval_gen = torch.Generator().manual_seed(999)
    dists, steps_list, peak_loads = [], [], []
    for _ in range(30):
        u = torch.rand(3, generator=eval_gen, dtype=torch.float64)
        q = torch.tensor(
            [-0.2 + 0.65 * u[0], 0.25 + 0.40 * u[1], 0.55 + 0.40 * u[2], 0.45, 0.0, 1.20],
            dtype=torch.float64,
        )
        qd = torch.zeros(6, dtype=torch.float64)
        max_load = 0.0
        for step in range(1, 71):
            with torch.no_grad():
                a = int(torch.argmax(q_net(encoder(q[:3], qd[:3]))))
            prev_q = q.clone()
            dq = torch.zeros(6, dtype=torch.float64)
            dq[:3] = ACTIONS[a]
            next_q = torch.clamp(q + dq, JOINT_LOW, JOINT_HIGH)
            if so101_fk_torch(next_q)[2] < 0.015:
                next_q[1:4] = prev_q[1:4]
            qd = (next_q - prev_q) / DT
            q = next_q
            max_load = max(max_load, sts3215_load_norm(q, qd))
            if float(torch.linalg.norm(so101_fk_torch(q) - TARGET)) < 0.025:
                break
        dists.append(float(torch.linalg.norm(so101_fk_torch(q) - TARGET)))
        steps_list.append(step)
        peak_loads.append(max_load)

    return q_net, replay, returns, dists, steps_list, peak_loads


if __name__ == "__main__":
    torch.manual_seed(42)
    tile_enc = SO101TileCoderTorch(n_tilings=4, bins=5)
    rbf_enc = SO101MultiResRBFTorch()

    _, _, ret_tile, dist_tile, st_tile, ld_tile = train_sarsa_torch(tile_enc, alpha=0.35 / 4.0, episodes=300, seed=42)
    _, replay_rbf, ret_rbf, dist_rbf, st_rbf, ld_rbf = train_sarsa_torch(rbf_enc, alpha=0.20, episodes=300, seed=42)

    # Batch LSTD closed-form vs PyTorch SGD with Experience Replay on RBF replay buffer
    X = torch.stack([t[0] for t in replay_rbf])
    r_vec = torch.tensor([t[1] for t in replay_rbf], dtype=torch.float64)
    Xp = torch.stack([torch.zeros_like(t[0]) if t[3] else t[2] for t in replay_rbf])
    gamma = 0.95
    A = X.T @ (X - gamma * Xp) + 1e-3 * torch.eye(rbf_enc.dim, dtype=torch.float64)
    b = X.T @ r_vec
    w_lstd = torch.linalg.solve(A, b)

    v_er = nn.Linear(rbf_enc.dim, 1, bias=False, dtype=torch.float64)
    nn.init.zeros_(v_er.weight)
    opt = torch.optim.SGD(v_er.parameters(), lr=0.30)
    er_gen = torch.Generator().manual_seed(42)
    for _ in range(1500):
        idx = torch.randint(len(replay_rbf), (32,), generator=er_gen)
        with torch.no_grad():
            target = r_vec[idx] + gamma * v_er(Xp[idx]).squeeze(-1)
        pred = v_er(X[idx]).squeeze(-1)
        loss = 0.5 * torch.mean((target - pred) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        rmse_gap = float(torch.sqrt(torch.mean((X @ w_lstd - v_er(X).squeeze(-1)) ** 2)))

    print(f"Tile Coder (dim={tile_enc.dim}): final 20-ep return={sum(ret_tile[-20:])/20:.2f} | mean dist={sum(dist_tile)/len(dist_tile):.4f} m | success={sum(d<0.025 for d in dist_tile)/len(dist_tile)*100:.1f}% | mean steps={sum(st_tile)/len(st_tile):.1f} | max STS3215 load={max(ld_tile):.0f}/1000")
    print(f"Multi-Res RBF (dim={rbf_enc.dim}): final 20-ep return={sum(ret_rbf[-20:])/20:.2f} | mean dist={sum(dist_rbf)/len(dist_rbf):.4f} m | success={sum(d<0.025 for d in dist_rbf)/len(dist_rbf)*100:.1f}% | mean steps={sum(st_rbf)/len(st_rbf):.1f} | max STS3215 load={max(ld_rbf):.0f}/1000")
    print(f"PyTorch LSTD vs ER-SGD RMSE gap ({len(replay_rbf)} transitions): {rmse_gap:.4f}")
```

Observed output from running the PyTorch script:
```text
Tile Coder (dim=500): final 20-ep return=2.44 | mean dist=0.0191 m | success=100.0% | mean steps=21.3 | max STS3215 load=505/1000
Multi-Res RBF (dim=180): final 20-ep return=2.75 | mean dist=0.0202 m | success=100.0% | mean steps=19.9 | max STS3215 load=505/1000
PyTorch LSTD vs ER-SGD RMSE gap (1201 transitions): 0.3436
```

---

## 4. SO-101 Hardware Safety & Practical Tips

Deploying linear VFA on physical **Feetech STS3215** servos introduces four hardware-specific pitfalls:

1. **Avoid Tile-Boundary Servo Chatter:** Discontinuous step changes in $\hat{Q}(q, \dot{q}, a, \mathbf{w})$ at tile edges can make greedy policies toggle rapidly between $+\Delta q$ and $-\Delta q$ on `shoulder_lift` and `elbow_flex`, driving peak current and heating STS3215 motors past $60^\circ\text{C}$. Prefer smooth **RBFs** (or add a small action-hold bonus / deadband) on hardware.
2. **Guard Against Over-Wide Coarse Generalization:** Very wide coarse receptive fields accelerate early learning but can extrapolate overly optimistic values toward joint boundaries (`shoulder_lift` $\pm 1.75\text{ rad}$) or below the tabletop ($z < 0.015\text{ m}$). Always enforce the hard action clamp $|\Delta q_i| \le 0.05\text{ rad}$ at $20\text{ Hz}$ and FK table-floor check in firmware/middleware.
3. **Normalize $(q, \dot{q})$ Scales:** `shoulder_pan` spans $[-1.92, 1.92]\text{ rad}$ while velocities $\dot{q}$ span roughly $[-1.5, 1.5]\text{ rad/s}$ (or much higher during transient stalls). Always scale RBF denominators $\sigma_i$ independently per coordinate so one unit does not dominate the Euclidean distance.
4. **Always Regularize LSTD ($\lambda_{\text{reg}}\mathbf{I}$):** Human `so101_leader` demonstrations often cluster tightly along a narrow corridor in joint space, leaving unused RBF centers nearly collinear and $\mathbf{X}^\top(\mathbf{X} - \gamma \mathbf{X}')$ ill-conditioned. Adding $\lambda_{\text{reg}} \in [10^{-4}, 10^{-2}]$ prevents wild weight explosions when transferring to `so101_follower`.

---

## 5. Hands-On Exercises

### Exercise 1 — Tabular Explosion vs. Tile Coding Sparsity
Suppose you track all 6 SO-101 joints (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`) and their 6 velocities $(q, \dot{q}) \in \mathbb{R}^{12}$, discretizing each axis into $20$ uniform bins.
1. How many entries would a tabular state-value table require for $q \in \mathbb{R}^6$ alone, and for full $(q, \dot{q}) \in \mathbb{R}^{12}$?
2. Now replace the table on `(shoulder_lift, elbow_flex)` with $m = 8$ offset tilings, each partitioned into a $6 \times 6$ grid. What is the feature dimension $d$, and how many features are non-zero for any pose $(q_1, q_2)$?

<details>
<summary>Solution</summary>

1. For $q \in \mathbb{R}^6$: $20^6 = 64{,}000{,}000$ entries. For $(q, \dot{q}) \in \mathbb{R}^{12}$: $20^{12} = 4.096 \times 10^{15}$ entries—completely infeasible in RAM or sample complexity.
2. Total feature dimension: $d = 8 \times (6 \times 6) = 288$. At any joint pair $(q_1, q_2)$, exactly one tile is active per tiling, so only $m = 8$ features equal $1$ and the remaining $280$ equal $0$.

</details>

---

### Exercise 2 — Backward-View Linear TD($\lambda$) Hand Calculation
Let $\mathbf{x}(s_0) = [0.8, 0.2]^\top$, $\mathbf{x}(s_1) = [0.3, 0.7]^\top$, initial weights $\mathbf{w}_0 = [1.0, -0.5]^\top$, and $\mathbf{z}_{-1} = [0, 0]^\top$. With $\gamma = 0.9$, $\lambda = 0.6$, and $\alpha = 0.25$:
1. Compute $\delta_0$, $\mathbf{z}_0$, and $\mathbf{w}_1$ after observing $s_0 \to s_1$ with reward $r_1 = -0.2$.
2. Compute $\delta_1$, $\mathbf{z}_1$, and $\mathbf{w}_2$ after observing $s_1 \to \text{terminal}$ with reward $r_2 = +2.0$.

<details>
<summary>Solution</summary>

1. At $t = 0$:
   - $\hat{V}(s_0, \mathbf{w}_0) = 1.0(0.8) - 0.5(0.2) = 0.7000$, and $\hat{V}(s_1, \mathbf{w}_0) = 1.0(0.3) - 0.5(0.7) = -0.0500$.
   - $\delta_0 = -0.2 + 0.9(-0.0500) - 0.7000 = -0.9450$.
   - $\mathbf{z}_0 = \mathbf{x}(s_0) = [0.8, 0.2]^\top$.
   - $\mathbf{w}_1 = [1.0, -0.5]^\top + 0.25(-0.9450)[0.8, 0.2]^\top = [0.8110, -0.5473]^\top$ (exact second entry: $-0.54725$).
2. At $t = 1$ (terminal transition, so next state value is $0$):
   - $\hat{V}(s_1, \mathbf{w}_1) = 0.8110(0.3) - 0.54725(0.7) = -0.1398$ (exact: $-0.139775$).
   - $\delta_1 = 2.0 + 0 - (-0.139775) = +2.1398$.
   - $\mathbf{z}_1 = 0.9(0.6)\mathbf{z}_0 + \mathbf{x}(s_1) = 0.54[0.8, 0.2]^\top + [0.3, 0.7]^\top = [0.7320, 0.8080]^\top$.
   - $\mathbf{w}_2 = \mathbf{w}_1 + 0.25(2.139775)[0.7320, 0.8080]^\top \approx [1.2026, -0.1150]^\top$.

</details>

---

### Exercise 3 — Closed-Form Least Squares vs. LSTD
1. Given 3 Monte Carlo samples $\mathbf{X} = \begin{bmatrix} 1.0 & 0.0 \\ 0.5 & 0.5 \\ 0.0 & 1.0 \end{bmatrix}$ and targets $\mathbf{y} = \begin{bmatrix} -1.0 \\ 0.0 \\ 1.0 \end{bmatrix}$, compute the closed-form solution $\mathbf{w}^* = (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{y}$.
2. Given 2 TD transitions with $\gamma = 0.9$ ($\mathbf{x}_0 = [1.0, 0.0]^\top \to \mathbf{x}_1 = [0.4, 0.8]^\top, r_1 = -0.4$; and $\mathbf{x}_1 \to \mathbf{0}, r_2 = 1.0$), compute $\mathbf{A} = \mathbf{X}^\top(\mathbf{X} - \gamma \mathbf{X}')$, $\mathbf{b} = \mathbf{X}^\top \mathbf{r}$, and $\mathbf{w}_{\text{LSTD}} = \mathbf{A}^{-1}\mathbf{b}$.

<details>
<summary>Solution</summary>

1. $\mathbf{X}^\top \mathbf{X} = \begin{bmatrix} 1.25 & 0.25 \\ 0.25 & 1.25 \end{bmatrix}$, whose inverse is $\frac{1}{1.5}\begin{bmatrix} 1.25 & -0.25 \\ -0.25 & 1.25 \end{bmatrix} = \begin{bmatrix} 5/6 & -1/6 \\ -1/6 & 5/6 \end{bmatrix}$. Since $\mathbf{X}^\top \mathbf{y} = [-1, 1]^\top$, we get $\mathbf{w}^* = [-1.0, 1.0]^\top$.
2. Here $\mathbf{X} = \begin{bmatrix} 1.0 & 0.0 \\ 0.4 & 0.8 \end{bmatrix}$ and $\mathbf{X}' = \begin{bmatrix} 0.4 & 0.8 \\ 0.0 & 0.0 \end{bmatrix}$, so $\mathbf{X} - 0.9\mathbf{X}' = \begin{bmatrix} 0.64 & -0.72 \\ 0.40 & 0.80 \end{bmatrix}$. Thus:
   $$\mathbf{A} = \mathbf{X}^\top(\mathbf{X} - 0.9\mathbf{X}') = \begin{bmatrix} 0.80 & -0.40 \\ 0.32 & 0.64 \end{bmatrix}, \qquad \mathbf{b} = \mathbf{X}^\top \begin{bmatrix} -0.4 \\ 1.0 \end{bmatrix} = \begin{bmatrix} 0.0 \\ 0.8 \end{bmatrix}$$
   Solving $0.80 w_0 - 0.40 w_1 = 0 \implies w_1 = 2w_0$, and $0.32 w_0 + 0.64(2w_0) = 1.60 w_0 = 0.8 \implies \mathbf{w}_{\text{LSTD}} = [0.5, 1.0]^\top$.

</details>

---

### Exercise 4 — Diagnosing Feature Failure on the Physical SO-101 Arm
An engineer trains a linear TD controller on `so101_follower` using additive features $\mathbf{x}(s) = [\mathbf{x}_{\text{pos}}(q_{\text{lift}}), \mathbf{x}_{\text{vel}}(\dot{q}_{\text{lift}})]^\top$ (separating angle and velocity) and wide coarse tiles of width $0.8\text{ rad}$. After $30$ episodes, the arm approaches the tabletop too fast and slams the $z = 0.015\text{ m}$ stop. Identify **two distinct root causes** from this module and how to fix each.

<details>
<summary>Solution</summary>

1. **Separated angle and velocity features:** Because $\mathbf{x}_{\text{pos}}(q_{\text{lift}})$ and $\mathbf{x}_{\text{vel}}(\dot{q}_{\text{lift}})$ are never crossed, the linear model cannot distinguish "high above the table and moving downward fast" from "near the table and stationary," failing to penalize high downward $\dot{q}_{\text{lift}}$ specifically near the tabletop. **Fix:** Use 2D conjunctive features (2D RBFs or 2D tiles) over $(q_{\text{lift}}, \dot{q}_{\text{lift}})$.
2. **Overly wide coarse receptive fields ($0.8\text{ rad}$):** Wide tiles generalize high target-reaching rewards from safe hover poses directly into nearby low-elevation poses during early training, plus piecewise-constant tile steps encourage oscillatory switching. **Fix:** Use multi-resolution RBFs with fine local centers ($\sigma \approx 0.15\text{–}0.20\text{ rad}$) near the target and tabletop, combined with $|\Delta q| \le 0.05\text{ rad}$ action clamping.

</details>

---

## 6. Key Takeaways

- **Tabular RL breaks on continuous robots:** Discretizing SO-101 joint angles and velocities $(q, \dot{q}) \in \mathbb{R}^{12}$ causes exponential memory blowup and zero local generalization.
- **Conjunctive features matter:** State variables like joint angle and angular velocity $(q_i, \dot{q}_i)$ must be encoded *in combination* via **Tile Coding**, **Coarse Coding**, or **Multi-Resolution RBFs**.
- **Coarse width trades speed for smoothness:** Wide receptive fields strongly accelerate **early training** with minimal impact on final asymptotic error, while **RBFs** eliminate discontinuous tile edges for smoother STS3215 servo motion.
- **Linear semi-gradient TD($\lambda$) is $O(d)$ online:** Eligibility traces $\mathbf{z}_t = \gamma \lambda \mathbf{z}_{t-1} + \mathbf{x}_t$ bridge forward-view $\lambda$-returns to per-step incremental weight updates.
- **Batch LSTD & Experience Replay maximize sample reuse:** LSTD solves the linear TD fixed point directly via $\mathbf{A}^{-1}\mathbf{b}$, while **SGD with Experience Replay** scales data reuse to non-linear neural Q-functions in Module 11.

[← Previous: Module 09](09-n-step-bootstrapping.md) · [Course Home](../index.md) · [Next: Module 11 →](11-off-policy-dqn.md)
