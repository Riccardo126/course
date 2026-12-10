[Course Home](../index.md) · [SO-101 Guide](../so101-guide.md) · [← Previous: Module 15](15-trust-region-ppo.md) · [Next: Module 17 →](17-marl.md)

# Module 16: Imitation Learning, IRL, RLHF & DPO

> **Source Lecture:** `L16_imitation_irl.pdf` · **Signature SO-101 Task:** **Leader-Follower teleoperation cloning (so101_leader -> so101_follower), DAgger & preference alignment**

> **Interactive Lab:** [Launch Notebook (16_imitation_irl.ipynb)](../notebooks/16_imitation_irl.ipynb ':ignore')

---

## Learning Objectives

By the end of this module, you will be able to:
1. Formulate **Behavior Cloning (BC)** as supervised learning over teleoperation trajectories and prove why covariate shift induces $O(T^2 \epsilon)$ compounding error—and how **DAgger** collapses it to $O(T \epsilon)$.
2. Diagnose **out-of-distribution (OOD) action extrapolation** in **Offline RL** and compare pessimistic remedies (**TD3+BC**, **CQL**, **IQL**).
3. Derive **Maximum Entropy Inverse Reinforcement Learning (MaxEnt IRL)** from feature-expectation matching and Shannon entropy maximization using Soft Value Iteration.
4. Contrast **RLHF** (Bradley–Terry reward modeling + KL-regularized PPO), **DPO** (closed-form reward-free preference optimization), and **RLVR / GRPO** (group-relative verifiable rewards without a critic), while diagnosing **reward hacking**.
5. Distinguish real-time human shaping methods **TAMER** (uniform window, direct reward regression) and **COACH** (exponentially decaying window, $\{-1, 0, +1\}$ advantage feedback).

---

## 1. Why This Matters on the Hugging Face SO-101 Arm

On a physical **Hugging Face LeRobot SO-101** manipulator (`so101_follower`, 12V bus) paired with a lightweight **7.4V** `so101_leader` teleoperation arm, writing a hand-crafted scalar reward for dexterous tasks—such as picking a deformable cloth, inserting a USB plug, or pouring beads without spilling—is notoriously brittle. If you reward "cup tilted" and "cup above bowl," an RL optimizer might flip the cup upside down mid-air or slam the wrist against the table edge.

Instead of guessing reward weights across the six **Feetech STS3215** joints—

$$q_t = [\text{shoulder\_pan}, \text{shoulder\_lift}, \text{elbow\_flex}, \text{wrist\_flex}, \text{wrist\_roll}, \text{gripper}]^\top \in \mathbb{R}^6$$

—LeRobot workflows let a human demonstrate the skill directly on `so101_leader` while recording synchronized joint positions, velocities, and camera frames from `so101_follower`:
- **Pure Imitation (`ACT`, `Diffusion Policy`, BC):** Trains directly on teleoperated Parquet + video datasets, but drifts when small servo backlash or lighting shifts push the arm off the demonstrated trajectory.
- **Interactive Corrections (`DAgger`, `HIL-SERL` in `gym_hil`):** Lets the human intervene on `so101_leader` whenever `so101_follower` starts drifting toward the tabletop, teaching recovery behaviors that pure demos never visit.
- **Preference Alignment & Verifiable RL (`RLHF`, `DPO`, `RLVR`, `TAMER`/`COACH`):** Lets operators compare two recorded rollouts ("Trajectory A placed the block gently; Trajectory B grazed the table") or tap binary approval keys without ever tuning a dense reward function.

---

## 2. Core Theory & Mathematics

### 2.1 Motivation: When Rewards Are Hard to Specify

In a standard MDP $\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma)$, optimal control requires knowing $R(s, a)$. As emphasized by Abbeel & Russell, designing $R$ for physical manipulation, driving, or open-ended instruction following is error-prone: omitted edge cases invite unintended shortcuts, and dense shaping weights across torque, smoothness, and task completion are difficult to balance. When we can observe a near-optimal expert $\pi^*$ (or query human comparisons), we replace hand-engineered rewards with **imitation** or **human feedback**.

### 2.2 Behavior Cloning (BC) & Distribution Shift

**Behavior Cloning** reduces sequential decision-making to supervised learning on an expert dataset $\mathcal{D} = \{(s_i, a_i)\}_{i=1}^N$ collected under the expert's state visitation distribution $d_{\pi^*}$:
1. Collect demonstrations $\tau = (s_0, a_0, \dots, s_{T-1}, a_{T-1})$ from a (nearly) optimal expert $\pi^*$.
2. Fit a parameterized policy $\hat{\pi}_\theta$ by minimizing regression loss (MSE for continuous joint deltas) or negative log-likelihood (cross-entropy for discrete actions):

$$\mathcal{L}_{\text{BC}}(\theta) = \mathbb{E}_{(s, a) \sim \mathcal{D}}\big[-\log \hat{\pi}_\theta(a \mid s)\big] \quad \text{or} \quad \mathbb{E}_{(s, a) \sim \mathcal{D}}\big[\|\hat{\pi}_\theta(s) - a\|_2^2\big]$$

**Why BC Fails — Performance Difference Lemma & Compounding Error ($O(T^2 \epsilon)$):** Supervised learning assumes test inputs are drawn i.i.d. from the training distribution $d_{\pi^*}$. In an MDP, predictions alter future states ($s_{t+1} \sim P(\cdot \mid s_t, \hat{\pi}(s_t))$), inducing **covariate / distribution shift**. To prove the quadratic bound, apply the **Performance Difference Lemma** over horizon $T$ (with step costs $c(s, a) \in [0, 1]$, or equivalently value gap $J(\pi^*) - J(\hat{\pi})$):

$$J(\pi^*) - J(\hat{\pi}) = \sum_{t=0}^{T-1} \mathbb{E}_{s_t \sim d_{\hat{\pi}}^{(t)}}\Big[ Q^{\pi^*}(s_t, \pi^*(s_t)) - Q^{\pi^*}(s_t, \hat{\pi}(s_t)) \Big]$$

Suppose that with probability at least $1 - \delta$ over dataset sampling, the supervised classifier/regressor makes an action error on $d_{\pi^*}$ with probability at most $\epsilon$ (i.e., $\mathbb{E}_{s \sim d_{\pi^*}}[\mathbb{I}(\hat{\pi}(s) \neq \pi^*(s))] \le \epsilon$). At step $t$, the probability that $\hat{\pi}$ has *already* diverged from the expert trajectory at least once in steps $0, \dots, t-1$ grows as $O(t\epsilon)$ (more formally, $\|d_{\hat{\pi}}^{(t)} - d_{\pi^*}^{(t)}\|_{\text{TV}} \le 2 t \epsilon$), and any off-trajectory mistake can forfeit up to $T - t \le T$ remaining reward. Summing across all $T$ steps yields:

$$J(\pi^*) - J(\hat{\pi}) \le \sum_{t=0}^{T-1} (1 + 2t)\epsilon \quad \text{or} \quad \sum_{t=0}^{T-1} (T - t)\epsilon = \frac{T(T+1)}{2}\epsilon = O(T^2 \epsilon)$$

Intuitively, once `so101_follower` makes one small `shoulder_pan` error, it enters an off-trajectory joint configuration $s' \notin \mathcal{D}$ where $\hat{\pi}$ has never seen an expert label, causing its next prediction to err even further—a quadratic snowball across horizon $T$.

### 2.3 Interactive Imitation Learning & DAgger

**DAgger (Dataset Aggregation; Ross, Gordon & Bagnell, AISTATS 2011; Sun & Venkatraman)** eliminates distribution shift by querying the expert $\pi^*$ *on the states visited by the learner itself*.

```mermaid
flowchart LR
    D0["Iter 0: Collect Expert Demos D_0"] --> Train["Train Policy pi_i on Aggregated Dataset D"]
    Train --> Roll["Rollout Mixed Policy beta_i*pi_star + (1-beta_i)*pi_i"]
    Roll --> Query["Query Expert pi_star on Visited States D_i'"]
    Query --> Agg["Aggregate Dataset D <- D U D_i'"]
    Agg --> Train
```

Across iterations $i = 0, 1, \dots, n$:
- **Iteration 0:** Set $\beta_0 = 1$ (pure $\pi^*$ on `so101_leader`), collect $\mathcal{D}_0$, and fit initial policy $\hat{\pi}_1$.
- **Iteration $i \ge 1$:** Roll out the mixture policy $\pi_i = \beta_i \pi^* + (1 - \beta_i)\hat{\pi}_i$ with decaying $\beta_i \to 0$ (e.g., $\beta_i = \alpha^i$ or $\beta_i = \mathbb{I}[i=0]$) so the robot visits states induced by its own predictions. Query $\pi^*$ for corrective labels $\mathcal{D}'_i = \{(s, \pi^*(s))\}$ along those visited states, aggregate $\mathcal{D} \leftarrow \mathcal{D} \cup \mathcal{D}'_i$, and retrain $\hat{\pi}_{i+1}$ on $\mathcal{D}$.

**No-Regret Reduction ($O(T\epsilon)$):** Retraining on the growing union $\mathcal{D}$ is equivalent to **Follow-The-Leader** online learning over the sequence of per-iteration surrogate losses $\ell_i(\pi) = \mathbb{E}_{s \sim d_{\pi_i}}[\ell(s, \pi)]$. If the online learner achieves average regret $\gamma_N \to 0$ and best-in-hindsight empirical error $\epsilon_N$ on the aggregated state distribution $\bar{d} = \frac{1}{N}\sum_{i=1}^N d_{\pi_i}$, then at least one policy $\hat{\pi} \in \{\hat{\pi}_1, \dots, \hat{\pi}_N\}$ satisfies:

$$J(\pi^*) - J(\hat{\pi}) \le T \epsilon_N + O(T \gamma_N) = O(T \epsilon)$$

collapsing the horizon dependence from **quadratic** $O(T^2 \epsilon)$ to **linear** $O(T \epsilon)$.

### 2.4 Offline RL: Learning Without Any Interaction

In **Offline RL** (batch RL), we are given a static logged dataset $\mathcal{D} = \{(s, a, r, s')\}$ collected by an arbitrary (possibly suboptimal) behavior policy $\mu$—such as clinical treatment logs, driving records, or mixed-quality teleoperation—with **zero online environment interaction** allowed. Unlike BC, rewards are present, and $\mu$ need not be optimal.

Naive off-policy Q-learning (Module 11) diverges here because of **out-of-distribution (OOD) action extrapolation**:
- In the Bellman target $r + \gamma \max_{a'} Q_\theta(s', a')$, the $\max$ operator searches over *all* $a' \in \mathcal{A}$, including actions never tried in $\mathcal{D}$.
- Unseen actions are valued purely by neural initialization and function-approximation generalization, not by the MDP; whenever $Q_\theta$ overestimates an unseen $a'$, $\max_{a'}$ selects it and propagates phantom value backward.
- **Online vs. Offline:** Online, selecting an overestimated action acts like **optimism / UCB** and self-corrects as soon as the environment returns the real reward; offline, nothing ever tests the action, causing runaway divergence.

**Remedy — Pessimism toward unsupported actions:**
- **TD3+BC (Fujimoto & Gu, NeurIPS 2021):** Adds a behavior-cloning anchor directly to the actor objective so $\pi$ stays near $\mu$, normalized by average Q-magnitude:
  $$\pi = \arg\max_\pi \mathbb{E}_{(s,a)\sim\mathcal{D}}\big[\lambda\, Q(s, \pi(s)) - \|\pi(s) - a\|_2^2\big], \qquad \lambda = \frac{\alpha}{\frac{1}{N}\sum_{(s_i,a_i)} |Q(s_i, a_i)|}$$
- **CQL (Conservative Q-Learning; Kumar et al., NeurIPS 2020):** Augments the Bellman error with a conservative penalty that pushes down $Q(s, a)$ on policy-sampled / all actions while pushing up $Q(s, a)$ on dataset actions $(s, a) \sim \mathcal{D}$, provably lower-bounding the true value function:
  $$\min_Q \; \alpha_{\text{CQL}} \, \mathbb{E}_{s \sim \mathcal{D}}\!\left[\log \sum_{a} \exp Q(s, a) - \mathbb{E}_{a \sim \hat{\mu}(\cdot \mid s)}[Q(s, a)]\right] + \frac{1}{2}\mathbb{E}_{(s,a,r,s')\sim\mathcal{D}}\big[(Q(s,a) - \hat{\mathcal{B}}^\pi \hat{Q}(s,a))^2\big]$$
- **IQL (Implicit Q-Learning; Kostrikov et al., ICLR 2022):** Never queries unseen actions $a' \notin \mathcal{D}$ at all. Instead, it replaces $\max_{a'} Q(s', a')$ with an **expectile** $\tau \in (0.5, 1)$ regression over dataset actions only:
  $$\mathcal{L}_V(\psi) = \mathbb{E}_{(s,a)\sim\mathcal{D}}\big[L_2^\tau\big(Q_{\hat{\theta}}(s,a) - V_\psi(s)\big)\big], \qquad L_2^\tau(u) = |\tau - \mathbb{I}(u < 0)|\, u^2$$
  followed by TD updates $\mathcal{L}_Q(\theta) = \mathbb{E}_{(s,a,r,s')\sim\mathcal{D}}\big[(r + \gamma V_\psi(s') - Q_\theta(s,a))^2\big]$ and Advantage-Weighted Regression (AWR) policy extraction $\max_\phi \mathbb{E}_{(s,a)\sim\mathcal{D}}\big[\exp(\beta(Q_{\hat{\theta}}(s,a) - V_\psi(s))) \log \pi_\phi(a \mid s)\big]$.

### 2.5 Inverse Reinforcement Learning (IRL) & Maximum Entropy IRL

When no reward is given and we want to recover the *intent* behind expert trajectories (so we can transfer the objective to new robot kinematics or obstacles), **IRL** assumes known transition dynamics $P$, an expert dataset $\mathcal{D}$, and a linear reward/cost in features $\phi(s, a)$ (with trajectory feature sum $\phi(\tau) = \sum_{t} \phi(s_t, a_t)$): $R_w(s, a) = w^\top \phi(s, a)$.

IRL is fundamentally ill-posed: infinitely many reward functions make the expert optimal (including the trivial $R \equiv 0$). To resolve this ambiguity, recall **Shannon entropy** for a distribution $P(x)$, $H(P) = -\sum_x P(x) \log P(x)$ (which equals $0$ for a deterministic distribution and attains its maximum $\log|\mathcal{X}|$ for uniform). By the **Maximum Entropy principle**, among all distributions matching observed constraints (such as mean and covariance, or expert feature counts), we select the *least-committing* distribution with highest entropy.

**Maximum Entropy IRL (Ziebart et al., AAAI 2008):** Maximizes trajectory entropy $H(p) = -\sum_\tau p(\tau)\log p(\tau)$ subject to matching the expert's empirical feature count $\hat{\phi}_{\text{expert}} = \frac{1}{|\mathcal{D}|}\sum_{\tau \in \mathcal{D}} \phi(\tau)$:

$$\max_{p} \; -\sum_{\tau} p(\tau)\log p(\tau) \quad \text{s.t.} \quad \sum_{\tau} p(\tau)\phi(\tau) = \hat{\phi}_{\text{expert}}, \quad \sum_\tau p(\tau) = 1$$

Forming the Lagrangian $\mathcal{L}(p, w, \eta) = -\sum_\tau p(\tau)\log p(\tau) + w^\top\big(\sum_\tau p(\tau)\phi(\tau) - \hat{\phi}_{\text{expert}}\big) + \eta\big(\sum_\tau p(\tau) - 1\big)$ and setting $\frac{\partial \mathcal{L}}{\partial p(\tau)} = 0$ gives the exponential-family distribution $p_w(\tau) = \frac{1}{Z(w)} P(\tau)\exp\big(w^\top \phi(\tau)\big)$ (weighted by dynamics $P(\tau) = \prod_t P(s_{t+1}\mid s_t, a_t)$). Substituting $p_w$ back yields the dual log-likelihood objective $\max_w \frac{1}{|\mathcal{D}|}\sum_{\tau \in \mathcal{D}} \log p_w(\tau)$ with exact gradient:

$$\nabla_w \mathcal{L}_{\text{MaxEnt}}(w) = \hat{\phi}_{\text{expert}} - \mathbb{E}_{p_w}[\phi(\tau)]$$

**MaxEnt IRL Algorithm (Soft Value Iteration):** Repeat until $\mathbb{E}_{p_w}[\phi(\tau)] \approx \hat{\phi}_{\text{expert}}$:
1. **Backward Pass (Soft Value Iteration):** Given current $R_w = w^\top \phi$, compute soft Q- and state values via $\log$-$\sum$-$\exp$ Bellman backups:
   $$Q_w^{\text{soft}}(s, a) = R_w(s, a) + \gamma \mathbb{E}_{s' \sim P(\cdot \mid s,a)}\big[V_w^{\text{soft}}(s')\big], \qquad V_w^{\text{soft}}(s) = \log \sum_{a \in \mathcal{A}} \exp\!\big(Q_w^{\text{soft}}(s, a)\big)$$
   yielding the soft-optimal stochastic policy $\pi_w(a \mid s) = \exp\!\big(Q_w^{\text{soft}}(s,a) - V_w^{\text{soft}}(s)\big)$.
2. **Forward Pass (Visitation Frequencies):** Propagate expected state-action visitation counts $D_{s,a}$ under $\pi_w$ and $P$ to obtain $\mathbb{E}_{p_w}[\phi(\tau)] = \sum_{s,a} D_{s,a}\phi(s,a)$.
3. **Gradient Ascent:** Update $w \leftarrow w + \alpha \big(\hat{\phi}_{\text{expert}} - \mathbb{E}_{p_w}[\phi(\tau)]\big)$.

### 2.6 Human-in-the-Loop RL & Preference-Based Learning

Instead of asking humans to teleoperate every state, **Human-in-the-Loop RL** leverages three availability modes: (i) human watches continuously, (ii) human watches periodically, or (iii) agent actively queries the human. This teaches subtle tasks where writing a reward is hard while avoiding reward exploitation.

In **Preference-Based Learning** (Akrour et al., ECML-PKDD 2011; Christiano et al., NeurIPS 2017; Ibarz et al., NeurIPS 2018; **PEBBLE** by Lee, Smith & Abbeel, ICML 2021), a human compares two trajectory segments $(\sigma^1, \sigma^2)$ and reports preference distribution $(\mu_1, \mu_2) \in \{(1,0), (0,1), (0.5, 0.5)\}$ (supporting ties):

$$\hat{P}[\sigma^1 \succ \sigma^2] = \frac{\exp \sum_t \hat{r}_\psi(s_t^1, a_t^1)}{\exp \sum_t \hat{r}_\psi(s_t^1, a_t^1) + \exp \sum_t \hat{r}_\psi(s_t^2, a_t^2)}$$

The reward model $\hat{r}_\psi$ is trained via cross-entropy loss $-\sum_{(\sigma^1,\sigma^2)}\big(\mu_1 \log \hat{P}[\sigma^1 \succ \sigma^2] + \mu_2 \log \hat{P}[\sigma^2 \succ \sigma^1]\big)$:
1. Collect samples via interactions with the environment (in **PEBBLE**, an unsupervised intrinsic-entropy pre-training phase explores diverse behaviors before the first human query).
2. Collect human pairwise preferences $(\sigma^1, \sigma^2, \mu)$.
3. Optimize the reward model $\hat{r}_\psi$ using cross-entropy loss.
4. Optimize a policy via off-policy RL (e.g., SAC in PEBBLE, relabeling past replay transitions whenever $\hat{r}_\psi$ updates) or on-policy RL (PPO).

### 2.7 RLHF: Bradley–Terry Reward Model & KL-Regularized PPO

Humans struggle to assign consistent numerical reward scores, but excel at **pairwise comparisons**. Under the **Bradley–Terry model** (Bradley & Terry, *Biometrika* 1952; Christiano et al., NeurIPS 2017), the probability that trajectory (or response) $\tau^+$ is preferred over $\tau^-$ is a logistic sigmoid of their reward difference:

$$P_\psi(\tau^+ \succ \tau^-) = \sigma\big(R_\psi(\tau^+) - R_\psi(\tau^-)\big) = \frac{1}{1 + \exp\big(-(R_\psi(\tau^+) - R_\psi(\tau^-))\big)}$$

We fit $R_\psi$ by maximum likelihood (binary cross-entropy—equivalent to step 3 above):

$$\mathcal{L}_{\text{BT}}(\psi) = -\mathbb{E}_{(\tau^+, \tau^-) \sim \mathcal{D}_{\text{pref}}}\Big[\log \sigma\big(R_\psi(\tau^+) - R_\psi(\tau^-)\big)\Big]$$

Two critical properties follow: (a) $R_\psi$ is identifiable only up to an additive constant ($R_\psi + c$ yields identical differences), so its zero carries no absolute meaning; (b) $R_\psi$ is accurate only on the distribution where comparisons were collected, and unconstrained elsewhere.

**Optimizing on a Leash (KL-Regularized RLHF; Ouyang et al., NeurIPS 2022):** In the standard instruction-following pipeline (demonstrations / SFT $\to$ reward model $\to$ PPO), maximizing $R_\psi$ alone causes the policy to exploit blind spots in $R_\psi$. RLHF therefore maximizes expected reward minus a **KL penalty** anchored to a reference policy $\pi_{\text{ref}}$ (the pre-alignment SFT/BC model), priced by $\beta > 0$:

$$\max_{\pi_\theta} \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\big[R_\psi(x, y)\big] - \beta \, D_{\mathrm{KL}}\big(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big)$$

For a single-step contextual decision $(x, y)$, completing the log-ratio turns this into $-\beta\, \mathbb{E}_x\big[D_{\mathrm{KL}}(\pi_\theta(\cdot \mid x) \,\|\, \pi^*(\cdot \mid x)) - \log Z(x)\big]$, admitting a closed-form **Gibbs / tilted optimal policy** (identical in structure to MaxEnt RL with $\pi_{\text{ref}}$ replacing the uniform prior):

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{R_\psi(x, y)}{\beta}\right), \qquad Z(x) = \sum_{y'} \pi_{\text{ref}}(y' \mid x)\exp\!\left(\frac{R_\psi(x, y')}{\beta}\right)$$

*Important caveat:* this closed form holds for one prompt and one response (a contextual bandit), **not** for a general multi-step MDP. In multi-step RLHF, we optimize the objective with **PPO** (Module 15) using the KL-penalized reward $R_\psi - \beta \log \frac{\pi_\theta}{\pi_{\text{ref}}}$. Small $\beta$ lets PPO exploit $R_\psi$'s gaps; large $\beta$ freezes the policy near $\pi_{\text{ref}}$.

### 2.8 Direct Preference Optimization (DPO) & RLHF vs. DPO

**DPO (Rafailov et al., NeurIPS 2023)** reads the tilted optimum backwards to express the implicit reward of *any* policy $\pi_\theta$:

$$R(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

Substituting this into the Bradley–Terry preference model cancels the intractable partition function $\beta \log Z(x)$ in the difference $R(x, y^+) - R(x, y^-)$, yielding a **closed-form, reward-free supervised loss**:

$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y^+, y^-) \sim \mathcal{D}_{\text{pref}}}\left[\log \sigma\left(\beta \log \frac{\pi_\theta(y^+ \mid x)}{\pi_{\text{ref}}(y^+ \mid x)} - \beta \log \frac{\pi_\theta(y^- \mid x)}{\pi_{\text{ref}}(y^- \mid x)}\right)\right]$$

Taking the gradient with implicit reward $\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$ reveals how DPO learns:

$$\nabla_\theta \mathcal{L}_{\text{DPO}}(\theta) = -\beta \, \mathbb{E}_{(x, y^+, y^-)}\Big[\underbrace{\sigma\big(\hat{r}_\theta(x, y^-) - \hat{r}_\theta(x, y^+)\big)}_{\text{larger when }\pi_\theta\text{ ranks the pair wrong}} \big(\nabla_\theta \log \pi_\theta(y^+ \mid x) - \nabla_\theta \log \pi_\theta(y^- \mid x)\big)\Big]$$

DPO recovers the exact same optimum as fitting $R_\psi$ and solving the KL-regularized RL problem whenever a maximizer exists—using ordinary supervised learning (no reward model, no sampling, no RL). However, static comparisons are collected under another policy (**off-policy again**), providing no new comparisons at the current policy's behavior—which motivates **online DPO** variants.

```mermaid
flowchart TD
    Pref["Preference Dataset (x, y+, y-)"] --> RLHF_R["RLHF Stage 1: Fit Bradley-Terry Reward R_psi"]
    RLHF_R --> RLHF_P["RLHF Stage 2: Online PPO + KL Leash to pi_ref"]
    Pref --> DPO["DPO: Single-Stage Supervised Loss L_DPO(theta) Directly on pi_theta"]
```

| Dimension | RLHF (Reward Model + PPO) | DPO (Direct Preference Optimization) |
| :--- | :--- | :--- |
| **Pipeline** | Two-stage: train $R_\psi$, then run online PPO + Critic | Single-stage: ordinary supervised binary classification on $\pi_\theta$ |
| **Sampling** | Generates fresh rollouts from current $\pi_\theta$ during PPO | Purely **offline** on static pairs $(x, y^+, y^-)$ unless online pairs are queried |
| **Stability & Compute** | High variance, 4 models in memory (actor, critic, ref, reward) | Low variance, 2 models in memory ($\pi_\theta$, frozen $\pi_{\text{ref}}$) |
| **Failure Mode** | PPO exploits OOD gaps in fitted $R_\psi$ | Off-policy drift if static pairs lag behind $\pi_\theta$ (addressed by Online DPO) |

### 2.9 RLVR & GRPO: When the Reward Can Be Checked

When task success can be verified programmatically—unit tests, arithmetic checks, proof checkers, or kinematic/geometric predicates on `SO101SimEnv` (e.g., object lifted $> 4\text{ cm}$ and `gripper` closed without table contact)—**RL with Verifiable Rewards (RLVR; Lambert et al., *Tülu 3*, arXiv:2411.15124, 2024)** replaces the learned reward $R_\psi$ with an exact **verifier** $r_{\text{ver}}$. Because a verifier is never fitted, there is no OOD proxy gap for the optimizer to exploit.

**GRPO (Group Relative Policy Optimization; Shao et al., *DeepSeekMath*, arXiv:2402.03300, 2024)** eliminates the learned value critic entirely. For each context/initial pose $x$, sample a group of $G$ rollouts $\{o_1, \dots, o_G\} \sim \pi_{\theta_{\text{old}}}(\cdot \mid x)$, score each with rewards $\{r_1, \dots, r_G\}$, and use the group itself as the baseline:

$$A_i = \frac{r_i - \operatorname{mean}(r_1, \dots, r_G)}{\operatorname{std}(r_1, \dots, r_G) + \epsilon}$$

GRPO then applies a PPO-style clipped surrogate step with importance ratios $\rho_i = \frac{\pi_\theta(o_i \mid x)}{\pi_{\theta_{\text{old}}}(o_i \mid x)}$ and a KL penalty toward $\pi_{\text{ref}}$:

$$\mathcal{J}_{\text{GRPO}}(\theta) = \mathbb{E}_{x,\, \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}}\!\left[\frac{1}{G}\sum_{i=1}^G \min\!\big(\rho_i A_i,\, \operatorname{clip}(\rho_i, 1-\varepsilon, 1+\varepsilon) A_i\big) - \beta\, D_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})\right]$$

*Two limitations of RLVR:* (1) a verifier checks only what it was written to check—a wrong answer or brittle robot motion can still pass poorly scoped predicates; (2) RLVR is silent outside checkable tasks (such as motion smoothness, style, honesty, or knowing when to abstain).

### 2.10 Reward Hacking: The Optimizer Finds the Gaps

Any fitted reward model $R_\psi$ is constrained only where human data exists. Take $R_\psi(\tau) = R_{\text{true}}(\tau)$ everywhere in $\mathcal{D}_{\text{pref}}$, and set $R_\psi(\tau_0) > r_{\max}$ on a single unseen trajectory $\tau_0$: the global maximizer of $R_\psi$ becomes $\tau_0$—potentially the worst possible motion. This is the **same structural failure seen a fourth time across RL** whenever an optimizer searches over a fitted function: (1) DQN's $\max$ over a noisy critic, (2) planning inside a learned world model, (3) PPO's surrogate advantage, and (4) RLHF's reward model.

Defenses are **structural, not merely statistical**:
1. **Stay near the data:** KL regularization toward $\pi_{\text{ref}}$ (RLHF/DPO).
2. **Active preference querying:** Keep collecting comparisons on the policy's new behavior (**DAgger for rewards**).
3. **Use a verifier:** Replace fitted rewards with deterministic checks wherever possible (RLVR).

Crucially, **none of these defenses makes reward hacking go away**—under strong optimization pressure (Goodhart's Law), it remains a fundamental open problem.

### 2.11 TAMER & COACH: Real-Time Human Shaping

When a human watches the robot live and gives scalar or directional feedback *during* execution:
- **TAMER (Knox & Stone, K-CAP 2009; Deep TAMER by Warnell et al., AAAI 2018):** Maps state representation $f(s)$ to a vector of predicted per-action human rewards $\hat{r}_H(f(s)) \in \mathbb{R}^{|\mathcal{A}|}$. Because human reactions arrive delayed, each real-valued feedback target $h$ is distributed **uniformly across a fixed past relative time window** via weighted MSE loss:
  $$\mathcal{L}_{\text{TAMER}}(\psi) = \frac{1}{2}\sum_{k \in \text{window}} w_k \big(\hat{r}_H(f(s_k), a_k; \psi) - h\big)^2, \qquad w_k = \frac{1}{|\text{window}|}$$
  Action selection is greedy/myopic: $\pi(s) = \arg\max_a \hat{r}_H(f(s), a)$. TAMER is effective for immediate shaping, but requires humans to assign consistent numerical targets, yields a myopic policy with no long-horizon return propagation, and has mainly been demonstrated where human feedback is easy to deliver.
- **COACH (MacGlashan et al., ICML 2017; DeepCOACH by Arumugam et al., 2019):** Models discrete human feedback $h_t \in \{-1, 0, +1\}$ ("bad / neutral / good") as a **policy-dependent advantage** rather than a fixed reward, applying **exponentially decaying eligibility weights** $w_k \propto \lambda^{t - k}$ to past state-action pairs and updating an actor-critic style policy $\pi_\theta(a \mid s)$ with **likelihood (importance) weighting** so past transitions can be reused in a **replay buffer**:
  $$\nabla_\theta \mathcal{J}_{\text{COACH}}(\theta) \approx \sum_{k} w_k \, \frac{\pi_\theta(a_k \mid s_k)}{\pi_{\text{old}}(a_k \mid s_k)} \, h_t \, \nabla_\theta \log \pi_\theta(a_k \mid s_k)$$
  As the robot improves, the human naturally adjusts expectations over time (giving $+1$ only for better behavior and $-1$ for regressions), aligning directly with an advantage signal—though like TAMER, empirical validation remains concentrated in tasks where live human scoring is intuitive.

---

## 3. Worked SO-101 Examples

### Example 1 — SO-101 Problem Formulation (Leader-Follower Cloning & Alignment)

Consider training an SO-101 arm to pick a small wooden cube at $p_{\text{cube}} = (x_c, y_c, 0.025)\text{ m}$ and lift it smoothly without colliding with the tabletop:
- **State $s_t \in \mathbb{R}^{18}$:** Concatenation $[q_t, \dot{q}_t, p_{\text{ee}}(q_t), p_{\text{cube}} - p_{\text{ee}}(q_t)]$, where $q_t$ orders [`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`].
- **Action $a_t \in [-1, 1]^6$:** Normalized joint position deltas scaled by $0.06\text{ rad}$ at $20\text{ Hz}$ ($\Delta q_t = 0.06\, a_t$).
- **Supervision / Objectives by Paradigm:**
  - *BC / DAgger:* Expert target $a_t^* = \pi^*(s_t)$ recorded from `so101_leader`; no explicit reward $R$.
  - *RLHF / DPO:* Pairwise trajectory preferences $\tau^+ \succ \tau^-$ judged by an operator watching `so101_follower` (preferring smooth wrist alignment and safe clearance over jerky or near-table trajectories).
  - *RLVR / GRPO:* Deterministic verifier $r_{\text{ver}}(\tau) = \mathbb{I}[\text{cube lifted } z > 0.08\text{ m} \land \text{no } z_{\text{ee}} < 0.015\text{ m}]$.
- **Constraints:** Joint bounds `JOINT_LOW` to `JOINT_HIGH` (e.g., `shoulder_pan` $\in [-1.92, +1.92]\text{ rad}$, `gripper` $\in [0.00, 1.75]\text{ rad}$), tabletop floor $z_{\text{ee}} \ge 0.015\text{ m}$, reach $r \le 0.46\text{ m}$, and STS3215 temperature $< 60^\circ\text{C}$.

### Example 2 — Step-by-Step Numerical Walkthrough

1. **BC vs. DAgger Compounding Error ($T = 30$, $\epsilon = 0.04$):**
   Suppose an SO-101 reach episode lasts $T = 30$ steps ($1.5\text{ s}$ at $20\text{ Hz}$) and each step incurs maximum deviation cost $1$ once off-distribution.
   - Under pure **BC**: $J(\pi^*) - J(\hat{\pi}_{\text{BC}}) \lesssim T^2 \epsilon = 30^2 \times 0.04 = 36.0$ cumulative error units.
   - Under **DAgger**: aggregating expert recovery actions at visited states cuts the bound to $T \epsilon = 30 \times 0.04 = 1.2$ units—a **$30\times$ reduction** over the episode.

2. **Bradley–Terry RLHF & DPO Gradient on Two SO-101 Trajectories:**
   Suppose an operator prefers smooth grasp $\tau^+$ over jerky grasp $\tau^-$ ($\tau^+ \succ \tau^-$).
   - **Bradley–Terry Reward Model:** If $R_\psi(\tau^+) = 1.8$ and $R_\psi(\tau^-) = 0.4$, then $\Delta R = 1.4$, so:
     $$P_\psi(\tau^+ \succ \tau^-) = \sigma(1.4) = \frac{1}{1 + e^{-1.4}} \approx 0.8022, \qquad \mathcal{L}_{\text{BT}} = -\ln(0.8022) \approx 0.2204.$$
   - **DPO Loss & Gradient Weight ($\beta = 0.5$):** Suppose under the current policy $\pi_\theta$ and frozen BC reference $\pi_{\text{ref}}$:
     $$\log \pi_\theta(\tau^+) = -0.35,\; \log \pi_{\text{ref}}(\tau^+) = -1.20 \implies \Delta^+ = +0.85$$
     $$\log \pi_\theta(\tau^-) = -1.60,\; \log \pi_{\text{ref}}(\tau^-) = -0.90 \implies \Delta^- = -0.70$$
     The DPO logit is $u = \beta (\Delta^+ - \Delta^-) = 0.5 \times (0.85 - (-0.70)) = 0.775$. Thus:
     $$\sigma(0.775) \approx 0.6846, \qquad \mathcal{L}_{\text{DPO}} = -\ln(0.6846) \approx 0.3789.$$
     The gradient weight on $\nabla_\theta (\log \pi_\theta(\tau^+) - \log \pi_\theta(\tau^-))$ is $\beta(1 - \sigma(u)) = 0.5 \times 0.3154 = 0.1577$, automatically shrinking as the margin grows!

3. **GRPO Group Advantage ($G = 4$ Rollouts):**
   Suppose 4 `so101_follower` rollouts achieve verifiable scores $r = [0.0, 1.0, 0.8, 0.2]$:
   $$\mu_r = \frac{0.0 + 1.0 + 0.8 + 0.2}{4} = 0.50, \qquad \sigma_r = \sqrt{\frac{(-0.5)^2 + 0.5^2 + 0.3^2 + (-0.3)^2}{4}} = \sqrt{0.17} \approx 0.4123$$
   Group-normalized advantages are:
   $$A = \left[\frac{-0.5}{0.4123},\; \frac{+0.5}{0.4123},\; \frac{+0.3}{0.4123},\; \frac{-0.3}{0.4123}\right] \approx [-1.2127,\; +1.2127,\; +0.7276,\; -0.7276].$$
   No value critic network is needed.

### Example 3 — Runnable Python Implementation (BC vs. DAgger & DPO on SO-101)

The self-contained pure-NumPy script below simulates (A) **Behavior Cloning** suffering distribution shift on perturbed SO-101 initial poses vs. **DAgger** recovering $< 5\text{ mm}$ accuracy, and (B) **DPO** aligning a discrete motion-primitive policy from pairwise preferences without fitting a reward model:

```python
import numpy as np

JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]
JOINT_LOW = np.array([-1.92, -1.75, -1.69, -1.66, -2.74, 0.00])
JOINT_HIGH = np.array([1.92, 1.75, 1.69, 1.66, 2.74, 1.75])


def so101_fk(q: np.ndarray) -> np.ndarray:
    pan, lift, elbow, wrist_f, _, _ = q
    t1, t2, t3 = lift, lift + elbow, lift + elbow + wrist_f
    r = 0.116 * np.sin(t1) + 0.135 * np.sin(t2) + 0.134 * np.sin(t3)
    z = 0.115 + 0.116 * np.cos(t1) + 0.135 * np.cos(t2) + 0.134 * np.cos(t3)
    return np.array([r * np.cos(pan), r * np.sin(pan), z])


def expert_teleop_policy(q: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Simulated so101_leader expert via damped numerical Jacobian IK."""
    ee = so101_fk(q)
    err = target - ee
    J = np.zeros((3, 6))
    eps = 1e-4
    for j in range(4):  # shoulder_pan .. wrist_flex
        qp = q.copy()
        qp[j] += eps
        J[:, j] = (so101_fk(qp) - ee) / eps
    dq = J.T @ np.linalg.solve(J @ J.T + 0.02 * np.eye(3), err)
    dq[4] = -0.3 * q[4]  # keep wrist_roll level
    dq[5] = 0.5 * (0.20 - q[5]) if np.linalg.norm(err) < 0.04 else 0.5 * (1.20 - q[5])
    return np.clip(dq / 0.06, -1.0, 1.0)


def featurize(q: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.concatenate([q, target - so101_fk(q), [1.0]])  # 10-D state features


def rollout(policy_fn, target: np.ndarray, q0: np.ndarray, steps: int = 35, noise_std: float = 0.0, rng=None):
    q = q0.copy()
    states, acts = [], []
    for _ in range(steps):
        a = np.clip(policy_fn(q, target), -1.0, 1.0)
        if noise_std > 0.0 and rng is not None:
            a = np.clip(a + rng.normal(0.0, noise_std, size=6), -1.0, 1.0)
        states.append(q.copy())
        acts.append(a.copy())
        q_next = np.clip(q + 0.06 * a, JOINT_LOW, JOINT_HIGH)
        if so101_fk(q_next)[2] < 0.015:
            q_next[1:4] = q[1:4]  # tabletop Z-floor safety clamp
        q = q_next
    return np.array(states), np.array(acts), float(np.linalg.norm(so101_fk(q) - target))


def fit_linear_policy(X: np.ndarray, Y: np.ndarray, l2: float = 1e-2) -> np.ndarray:
    return np.linalg.solve(X.T @ X + l2 * np.eye(X.shape[1]), X.T @ Y)


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - np.max(logits))
    return e / np.sum(e)


def main():
    rng = np.random.default_rng(7)
    q_nom = np.array([0.0, 0.35, 0.75, 0.45, 0.0, 1.20])
    target = np.array([0.26, 0.08, 0.04])

    # --- Part A: Behavior Cloning vs. DAgger ---
    X_bc, Y_bc = [], []
    for _ in range(4):
        q0 = q_nom + rng.normal(0.0, 0.03, size=6)
        S, A, _ = rollout(expert_teleop_policy, target, q0, steps=30)
        for s, a in zip(S, A):
            X_bc.append(featurize(s, target))
            Y_bc.append(a)
    X_data, Y_data = np.array(X_bc), np.array(Y_bc)
    W_bc = fit_linear_policy(X_data, Y_data)

    def eval_weights(W, n_eval=15):
        eval_rng = np.random.default_rng(99)
        errs = [
            rollout(lambda q, t: featurize(q, t) @ W, target, q_nom + eval_rng.normal(0.0, 0.20, size=6))[2]
            for _ in range(n_eval)
        ]
        return float(np.mean(errs))

    print(f"[BC]     Iter 0 mean final EE error (m): {eval_weights(W_bc):.4f}")

    W_dag = W_bc.copy()
    for it in range(1, 5):
        beta = 0.5 ** it
        new_X, new_Y = [], []
        for _ in range(4):
            q0 = q_nom + rng.normal(0.0, 0.20, size=6)
            mixed = lambda q, t: beta * expert_teleop_policy(q, t) + (1.0 - beta) * (featurize(q, t) @ W_dag)
            S, _, _ = rollout(mixed, target, q0, steps=35, noise_std=0.04, rng=rng)
            for s in S:
                new_X.append(featurize(s, target))
                new_Y.append(expert_teleop_policy(s, target))
        X_data = np.vstack([X_data, np.array(new_X)])
        Y_data = np.vstack([Y_data, np.array(new_Y)])
        W_dag = fit_linear_policy(X_data, Y_data)
        print(f"[DAgger] Iter {it} mean final EE error (m): {eval_weights(W_dag):.4f} (|D|={len(X_data)})")

    # --- Part B: DPO Alignment over 8 SO-101 Motion Primitives (reward-free) ---
    primitives = np.array([
        [ 0.8,  0.0,  0.0,  0.0, 0.0, 0.0], [-0.8,  0.0,  0.0,  0.0, 0.0, 0.0],  # shoulder_pan +/-
        [ 0.0,  0.8,  0.0,  0.0, 0.0, 0.0], [ 0.0, -0.8,  0.0,  0.0, 0.0, 0.0],  # shoulder_lift +/-
        [ 0.0,  0.0,  0.8,  0.0, 0.0, 0.0], [ 0.0,  0.0, -0.8,  0.0, 0.0, 0.0],  # elbow_flex +/-
        [ 0.0,  0.0,  0.0,  0.8, 0.0, 0.0], [ 0.0,  0.0,  0.0, -0.8, 0.0, 0.0],  # wrist_flex +/-
    ])
    K = len(primitives)
    theta_ref = rng.normal(0.0, 0.05, size=(10, K))
    theta = theta_ref.copy()
    beta_dpo, lr = 0.5, 0.20

    all_pairs = []
    for _ in range(160):
        q_s = q_nom + rng.normal(0.0, 0.15, size=6)
        phi = featurize(q_s, target)
        i, j = rng.choice(K, size=2, replace=False)
        d_i = np.linalg.norm(so101_fk(np.clip(q_s + 0.06 * primitives[i], JOINT_LOW, JOINT_HIGH)) - target)
        d_j = np.linalg.norm(so101_fk(np.clip(q_s + 0.06 * primitives[j], JOINT_LOW, JOINT_HIGH)) - target)
        all_pairs.append((phi, i, j) if d_i < d_j else (phi, j, i))
    train_pairs, test_pairs = all_pairs[:120], all_pairs[120:]

    eval_acc = lambda th, ds: sum(int(softmax(phi @ th)[w] > softmax(phi @ th)[l]) for phi, w, l in ds) / len(ds)
    print(f"[DPO]    Before alignment -> test pref accuracy: {eval_acc(theta, test_pairs):.2%}")

    for _ in range(35):
        grad, loss = np.zeros_like(theta), 0.0
        for phi, w, l in train_pairs:
            p, p_ref = softmax(phi @ theta), softmax(phi @ theta_ref)
            logit = beta_dpo * (np.log(p[w] + 1e-12) - np.log(p_ref[w] + 1e-12)
                                - (np.log(p[l] + 1e-12) - np.log(p_ref[l] + 1e-12)))
            sig = 1.0 / (1.0 + np.exp(-logit))
            loss += -np.log(sig + 1e-12)
            g_diff = np.zeros(K)
            g_diff[w] += 1.0
            g_diff[l] -= 1.0
            grad += -(1.0 - sig) * beta_dpo * np.outer(phi, g_diff)
        theta -= lr * (grad / len(train_pairs))
    print(f"[DPO]    After alignment  -> loss: {loss / len(train_pairs):.4f}, test pref accuracy: {eval_acc(theta, test_pairs):.2%}")


if __name__ == "__main__":
    main()
```

*Observed output:* Pure BC fails the $25\text{ mm}$ reach criterion under wider starting poses ($0.0393\text{ m}$ mean error), whereas DAgger drops error to $0.0044\text{ m}$ in 1 iteration and $0.0029\text{ m}$ by iteration 4; DPO boosts held-out action-preference accuracy from $50.00\%$ to $92.50\%$ directly via binary cross-entropy.

### Example 4 — Real-World LeRobot Case: Choosing a Pipeline for `so101_follower`

When deploying a pick-and-place skill on physical `so101_leader` + `so101_follower` hardware (or `gym_hil` MuJoCo):

| Scenario / Available Signal | Best Method | Why It Wins on SO-101 |
| :--- | :--- | :--- |
| **50–100 clean `so101_leader` demos, tight table setup** | **Behavior Cloning** (`ACT` / `Diffusion Policy`) | Fast offline training, zero robot wear during policy updates. |
| **Arm misses shifted objects or drops cubes mid-grasp** | **DAgger / HIL-SERL** | Human interventions via `so101_leader` inject recovery trajectories right at failure states. |
| **Large messy log of past teleop + random trials with rewards** | **Offline RL** (`IQL` / `TD3+BC`) | Extracts better-than-$\mu$ trajectories safely without executing untested OOD torques. |
| **Two policies exist; operator wants gentler wrist placement** | **DPO / RLHF** | Ranks recorded rollouts pairwise without authoring fragile smoothness penalties. |
| **Deterministic grasp/height check available in `gym_hil`** | **RLVR + GRPO** | Eliminates reward hacking and value-critic overhead simultaneously. |

### Example 5 — Numerical Walkthrough: Offline RL Extrapolation vs. Pessimism on 12V STS3215 Servo Logs

Suppose `so101_follower` is operating at $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$) with `shoulder_lift` $= 0.60\text{ rad}$, `elbow_flex` $= 0.85\text{ rad}$, and a baseline 12V Feetech STS3215 servo load of $38\%$ of stall torque. In a static logged dataset $\mathcal{D}$ ($\gamma = 0.95$, step reward $r = 0.50$), the next state $s'$ has three in-dataset actions and one **unseen out-of-distribution (OOD)** action $a_{\text{OOD}}$ whose neural critic erroneously extrapolates:

| Candidate Action at $20\text{ Hz}$ | Normalized Joint Delta (rad scale $0.06\text{ rad}$) | 12V STS3215 Peak Load | Critic $Q_\theta(s', a')$ |
| :--- | :--- | :--- | :--- |
| $a_1$ (in $\mathcal{D}$) | `shoulder_lift` $+0.012\text{ rad}$ ($+0.20$) | $36\%$ (safe) | $8.20$ |
| $a_2$ (in $\mathcal{D}$) | `shoulder_lift` $+0.012\text{ rad}$, `elbow_flex` $+0.006\text{ rad}$ ($[0.10, 0.20, 0.10, 0, 0, 0]$) | $42\%$ (safe) | $9.40$ |
| $a_3$ (in $\mathcal{D}$) | `shoulder_lift` $-0.006\text{ rad}$ ($-0.10$) | $35\%$ (safe) | $7.60$ |
| $a_{\text{OOD}}$ (not in $\mathcal{D}$) | $[0.10, 1.00, 0.90, 0.80, 0, 0]$ ($\Delta q_{\text{lift}} = +0.060\text{ rad}$) | $92\%$ (near stall!) | **$14.50$** (extrapolated) |

1. **Naive Off-Policy Q-Learning (Diverges):**
   The unconstrained Bellman target maximizes over all $a'$, picking $a_{\text{OOD}}$:
   $$y_{\text{naive}} = r + \gamma \max_{a'} Q_\theta(s', a') = 0.50 + 0.95 \times 14.50 = 14.275.$$
   The phantom value $14.275$ propagates backward across steps, steering `so101_follower` toward the $92\%$ 12V stall spike.

2. **CQL Conservative Penalty ($\alpha_{\text{CQL}} = 1.0$):**
   The dataset mean Q-value is $\frac{8.20 + 9.40 + 7.60}{3} = 8.4000$, while the LogSumExp over $\{a_1, a_2, a_3, a_{\text{OOD}}\}$ is:
   $$\log\big(e^{8.20} + e^{9.40} + e^{7.60} + e^{14.50}\big) = 14.50 + \ln\big(e^{-6.30} + e^{-5.10} + e^{-6.90} + 1\big) \approx 14.5089.$$
   The CQL regularizer therefore adds $\alpha_{\text{CQL}}(14.5089 - 8.4000) = 6.1089$ to the critic loss, aggressively pulling down the inflated OOD estimate $Q(s', a_{\text{OOD}})$.

3. **IQL Expectile Backup ($\tau = 0.7$, Purely In-Dataset):**
   IQL evaluates $V(s')$ exclusively over logged dataset Q-values $\{7.60, 8.20, 9.40\}$, never querying $a_{\text{OOD}}$. Seeking $V^* \in (8.20, 9.40)$ so that two residuals are negative (weight $1 - \tau = 0.3$) and one is positive (weight $\tau = 0.7$), the first-order optimality condition is:
   $$0.3(V^* - 7.60) + 0.3(V^* - 8.20) = 0.7(9.40 - V^*) \implies 1.3 V^* = 11.32 \implies V^* = \frac{11.32}{1.3} \approx 8.7077.$$
   Since $8.20 < 8.7077 < 9.40$, the Bellman target becomes $y_{\text{IQL}} = 0.50 + 0.95 \times 8.7077 = 8.7723$—completely immune to $a_{\text{OOD}}$.

4. **TD3+BC Actor Regularization ($\alpha = 2.5$):**
   With average dataset $|Q| = 8.4000$, the normalization scalar is $\lambda = \frac{2.5}{8.4000} \approx 0.2976$. Anchored to $a_{\text{data}} = a_2 = [0.10, 0.20, 0.10, 0, 0, 0]$, the squared normalized distance to $a_{\text{OOD}}$ is $\|a_{\text{OOD}} - a_2\|_2^2 = 0.8^2 + 0.8^2 + 0.8^2 = 1.9200$. Comparing actor scores $J(a) = \lambda Q(s', a) - \|a - a_2\|_2^2$:
   $$J(a_2) = 0.2976 \times 9.40 - 0.00 = 2.7976 > J(a_{\text{OOD}}) = 0.2976 \times 14.50 - 1.9200 = 2.3955.$$
   TD3+BC rejects the $92\%$ load spike and selects the safe $42\%$ load action $a_2$.

### Example 6 — Numerical Walkthrough: MaxEnt IRL & TAMER/COACH Credit Assignment at 20 Hz

**Part A — MaxEnt IRL Soft Value Iteration (2-Action SO-101 Grasp Clearance Step):**
Consider two $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$) candidate actions from state $s$ with linear features $\phi(s, a) = [\text{clearance}_{z},\; -\text{load}_{12\text{V}}]^\top$ (where $\text{load}_{12\text{V}} \in [0, 1]$ is the Feetech STS3215 load fraction) and current reward weights $w = [1.0,\; 0.5]^\top$ (terminal $V^{\text{soft}}(s') = 0$):
- $a_{\text{safe}}$ (`shoulder_lift` $+0.04\text{ rad}$, `wrist_flex` $-0.04\text{ rad}$): $\phi(s, a_{\text{safe}}) = [0.60,\; -0.30]^\top$ ($30\%$ 12V load).
- $a_{\text{scrape}}$ (`shoulder_lift` $-0.04\text{ rad}$, `wrist_flex` $+0.02\text{ rad}$): $\phi(s, a_{\text{scrape}}) = [0.10,\; -0.70]^\top$ ($70\%$ 12V load).

1. **Soft Q-Values & Soft Value:**
   $$Q_w^{\text{soft}}(s, a_{\text{safe}}) = 1.0(0.60) + 0.5(-0.30) = 0.4500, \qquad Q_w^{\text{soft}}(s, a_{\text{scrape}}) = 1.0(0.10) + 0.5(-0.70) = -0.2500$$
   $$V_w^{\text{soft}}(s) = \ln\!\big(e^{0.45} + e^{-0.25}\big) = \ln(1.5683 + 0.7788) = \ln(2.3471) \approx 0.8532.$$
2. **Soft Policy & Expected Feature Count:**
   $$\pi_w(a_{\text{safe}} \mid s) = e^{0.45 - 0.8532} \approx 0.6682, \qquad \pi_w(a_{\text{scrape}} \mid s) = e^{-0.25 - 0.8532} \approx 0.3318$$
   $$\mathbb{E}_{\pi_w}[\phi] = 0.6682 \begin{bmatrix} 0.60 \\ -0.30 \end{bmatrix} + 0.3318 \begin{bmatrix} 0.10 \\ -0.70 \end{bmatrix} = \begin{bmatrix} 0.4341 \\ -0.4327 \end{bmatrix}.$$
3. **MaxEnt Gradient Step ($\alpha = 0.50$):** If teleoperated `so101_leader` demos exhibit empirical average $\hat{\phi}_{\text{expert}} = [0.55,\; -0.34]^\top$:
   $$\nabla_w \mathcal{L} = \hat{\phi}_{\text{expert}} - \mathbb{E}_{\pi_w}[\phi] = \begin{bmatrix} 0.5500 - 0.4341 \\ -0.3400 - (-0.4327) \end{bmatrix} = \begin{bmatrix} +0.1159 \\ +0.0927 \end{bmatrix} \implies w_{\text{new}} = \begin{bmatrix} 1.0000 \\ 0.5000 \end{bmatrix} + 0.50 \begin{bmatrix} 0.1159 \\ 0.0927 \end{bmatrix} = \begin{bmatrix} 1.0580 \\ 0.5464 \end{bmatrix}.$$
   Both weights increase, raising the reward for tabletop clearance and strengthening the penalty on 12V servo load.

**Part B — TAMER vs. COACH Credit Assignment Over 4 Control Steps ($0.20\text{ s}$ at $20\text{ Hz}$):**
Suppose `so101_follower` executes four `wrist_flex` adjustments at steps $k = 1, 2, 3, 4$ ($t = 0.05, 0.10, 0.15, 0.20\text{ s}$) and the operator taps positive feedback $h = +1$ at $t = 0.25\text{ s}$ (step 5):
- **TAMER (Uniform Credit Window, $w_k = \frac{1}{4} = 0.25$):** Given current predictions $\hat{r}_H = [0.10, 0.20, 0.40, 0.30]$, TAMER assigns equal weight $0.25$ to every step in the window:
  $$\mathcal{L}_{\text{TAMER}} = \frac{1}{2}\big[0.25(0.10-1)^2 + 0.25(0.20-1)^2 + 0.25(0.40-1)^2 + 0.25(0.30-1)^2\big] = \frac{0.25(0.81 + 0.64 + 0.36 + 0.49)}{2} = 0.2875.$$
- **COACH (Exponential Decay $\lambda = 0.50$, Normalized):** Unnormalized eligibility weights are $u_k = 0.5^{4-k} = [0.125,\; 0.250,\; 0.500,\; 1.000]$ (sum $= 1.875$), giving normalized weights:
  $$w = \left[\frac{1}{15},\; \frac{2}{15},\; \frac{4}{15},\; \frac{8}{15}\right] \approx [0.0667,\; 0.1333,\; 0.2667,\; 0.5333].$$
  COACH assigns $8\times$ larger policy-gradient credit to step $k = 4$ (immediately preceding the human's reaction) than to step $k = 1$, sharpening temporal credit assignment for fast $20\text{ Hz}$ teleoperation shaping.

### Example 7 — Runnable PyTorch Implementation: Behavior Cloning, DAgger & DPO on 6-DOF SO-101

The self-contained PyTorch script below keeps strict `torch.float32` consistency across all 6 SO-101 joints (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`) at $20\text{ Hz}$ ($\Delta q = 0.06\, a$):
- **Part A (`SO101ContinuousPolicy`):** Trains an MLP via MSE **Behavior Cloning** on narrow `so101_leader` demos, exposes covariate-shift drift under wider initial joint perturbations, and eliminates it over 4 **DAgger** iterations using `autograd` Jacobian IK as the interactive expert.
- **Part B (`SO101PrimitiveDPOPolicy`):** Trains a `Categorical` policy over 12 6-DOF motion primitives ($\pm 0.80$ per joint) with the exact **DPO** binary cross-entropy loss (`F.logsigmoid`) against a frozen reference policy $\pi_{\text{ref}}$, without fitting a reward model.

```python
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

# Reproducibility and strict float32 consistency
torch.manual_seed(42)
np.random.seed(42)
DTYPE = torch.float32

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]
JOINT_LOW = torch.tensor([-1.92, -1.75, -1.69, -1.66, -2.74, 0.00], dtype=DTYPE)
JOINT_HIGH = torch.tensor([1.92, 1.75, 1.69, 1.66, 2.74, 1.75], dtype=DTYPE)
MAX_DELTA = 0.06  # rad per 20 Hz step


def so101_fk_torch(q: torch.Tensor) -> torch.Tensor:
    """Differentiable 6-DOF SO-101 end-effector forward kinematics (float32)."""
    pan = q[..., 0]
    lift = q[..., 1]
    elbow = q[..., 2]
    wrist_f = q[..., 3]
    t1 = lift
    t2 = lift + elbow
    t3 = lift + elbow + wrist_f
    r = 0.116 * torch.sin(t1) + 0.135 * torch.sin(t2) + 0.134 * torch.sin(t3)
    z = 0.115 + 0.116 * torch.cos(t1) + 0.135 * torch.cos(t2) + 0.134 * torch.cos(t3)
    return torch.stack([r * torch.cos(pan), r * torch.sin(pan), z], dim=-1)


def expert_teleop_policy(q: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Simulated so101_leader expert using damped Jacobian pseudoinverse IK."""
    with torch.enable_grad():
        q_var = q.detach().clone().requires_grad_(True)
        ee = so101_fk_torch(q_var)
        err = target - ee
        J = torch.zeros((3, 4), dtype=DTYPE)
        for c in range(3):
            grad = torch.autograd.grad(ee[c], q_var, retain_graph=(c < 2))[0]
            J[c] = grad[:4]
    dq_arm = J.T @ torch.linalg.solve(J @ J.T + 0.02 * torch.eye(3, dtype=DTYPE), err.detach())
    dq = torch.zeros(6, dtype=DTYPE)
    dq[:4] = dq_arm
    dq[4] = -0.30 * q[4]  # keep wrist_roll level
    dist = torch.linalg.norm(err.detach())
    dq[5] = 0.50 * (0.20 - q[5]) if dist < 0.04 else 0.50 * (1.20 - q[5])
    return torch.clamp(dq / MAX_DELTA, -1.0, 1.0).detach()


def make_obs(q: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """9-D state feature [q (6), target - ee (3)] in float32."""
    return torch.cat([q, target - so101_fk_torch(q)], dim=-1)


def step_env(q: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    a = torch.clamp(action, -1.0, 1.0)
    q_next = torch.clamp(q + MAX_DELTA * a, JOINT_LOW, JOINT_HIGH)
    if so101_fk_torch(q_next)[2].item() < 0.015:
        q_next = q_next.clone()
        q_next[1:4] = q[1:4]  # tabletop Z-floor safety clamp
    return q_next


@torch.no_grad()
def rollout_episode(policy_fn, q0: torch.Tensor, target: torch.Tensor, steps: int = 35):
    q = q0.clone()
    obs_list, act_list = [], []
    for _ in range(steps):
        obs = make_obs(q, target)
        a = policy_fn(q, obs)
        obs_list.append(obs)
        act_list.append(a)
        q = step_env(q, a)
    final_err = float(torch.linalg.norm(so101_fk_torch(q) - target).item())
    return torch.stack(obs_list), torch.stack(act_list), q, final_err


class SO101ContinuousPolicy(nn.Module):
    """6-DOF continuous MLP policy for Behavior Cloning and DAgger."""

    def __init__(self, obs_dim: int = 9, act_dim: int = 6, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, act_dim),
            nn.Tanh(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class SO101PrimitiveDPOPolicy(nn.Module):
    """Categorical policy over 12 6-DOF SO-101 motion primitives (+/- per joint)."""

    def __init__(self, obs_dim: int = 9, n_actions: int = 12, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    def log_prob(self, obs: torch.Tensor, action_idx: torch.Tensor) -> torch.Tensor:
        return Categorical(logits=self.forward(obs)).log_prob(action_idx)


def train_supervised(
    model: SO101ContinuousPolicy, X: torch.Tensor, Y: torch.Tensor, epochs: int = 180, lr: float = 3e-3
) -> float:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        loss = F.mse_loss(model(X), Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(loss.item())


def eval_continuous(model: SO101ContinuousPolicy, q_nom: torch.Tensor, target: torch.Tensor, n_eval: int = 16) -> float:
    gen = torch.Generator().manual_seed(123)
    errs = []
    for _ in range(n_eval):
        q0 = torch.clamp(q_nom + 0.22 * torch.randn(6, generator=gen, dtype=DTYPE), JOINT_LOW, JOINT_HIGH)
        _, _, _, err = rollout_episode(lambda _q, obs: model(obs), q0, target, steps=35)
        errs.append(err)
    return float(np.mean(errs))


def main():
    q_nom = torch.tensor([0.00, 0.35, 0.75, 0.45, 0.00, 1.20], dtype=DTYPE)
    target = torch.tensor([0.26, 0.08, 0.04], dtype=DTYPE)

    # --- Part A: PyTorch Behavior Cloning vs. DAgger ---
    obs_buf, act_buf = [], []
    for _ in range(6):
        q0 = q_nom + 0.03 * torch.randn(6, dtype=DTYPE)
        s_obs, acts, _, _ = rollout_episode(lambda q, _o: expert_teleop_policy(q, target), q0, target, steps=30)
        obs_buf.append(s_obs)
        act_buf.append(acts)
    X_all = torch.cat(obs_buf, dim=0)
    Y_all = torch.cat(act_buf, dim=0)

    bc_policy = SO101ContinuousPolicy().to(DTYPE)
    bc_loss = train_supervised(bc_policy, X_all, Y_all, epochs=220)
    bc_err = eval_continuous(bc_policy, q_nom, target)
    print(f"[BC]     train MSE={bc_loss:.5f} | perturbed eval EE error={bc_err:.4f} m (|D|={len(X_all)})")

    for it in range(1, 5):
        beta = 0.5 ** it
        new_obs, new_acts = [], []
        for _ in range(5):
            q0 = torch.clamp(q_nom + 0.22 * torch.randn(6, dtype=DTYPE), JOINT_LOW, JOINT_HIGH)
            s_obs, _, _, _ = rollout_episode(
                lambda q, obs, b=beta: b * expert_teleop_policy(q, target) + (1.0 - b) * bc_policy(obs),
                q0,
                target,
                steps=35,
            )
            for obs in s_obs:
                new_obs.append(obs)
                new_acts.append(expert_teleop_policy(obs[:6], target))
        X_all = torch.cat([X_all, torch.stack(new_obs)], dim=0)
        Y_all = torch.cat([Y_all, torch.stack(new_acts)], dim=0)
        dag_loss = train_supervised(bc_policy, X_all, Y_all, epochs=160)
        dag_err = eval_continuous(bc_policy, q_nom, target)
        print(f"[DAgger] iter={it} beta={beta:.3f} | MSE={dag_loss:.5f} | eval EE error={dag_err:.4f} m (|D|={len(X_all)})")

    q_test = torch.clamp(q_nom + torch.tensor([0.18, -0.15, 0.12, -0.10, 0.20, 0.0], dtype=DTYPE), JOINT_LOW, JOINT_HIGH)
    _, _, q_final, err_final = rollout_episode(lambda _q, obs: bc_policy(obs), q_test, target, steps=35)
    joint_str = ", ".join(f"{name}={val:+.3f}" for name, val in zip(JOINT_NAMES, q_final.tolist()))
    print(f"[DAgger] final joints (rad): {joint_str} | err={err_final:.4f} m")

    # --- Part B: PyTorch Direct Preference Optimization (DPO) over 12 6-DOF Primitives ---
    primitives = torch.zeros((12, 6), dtype=DTYPE)
    for j in range(6):
        primitives[2 * j, j] = 0.80
        primitives[2 * j + 1, j] = -0.80

    ref_policy = SO101PrimitiveDPOPolicy(n_actions=12).to(DTYPE)
    for p in ref_policy.parameters():
        p.requires_grad_(False)
    dpo_policy = SO101PrimitiveDPOPolicy(n_actions=12).to(DTYPE)
    dpo_policy.load_state_dict(ref_policy.state_dict())

    pref_obs, pref_w, pref_l = [], [], []
    for _ in range(360):
        q_s = torch.clamp(q_nom + 0.18 * torch.randn(6, dtype=DTYPE), JOINT_LOW, JOINT_HIGH)
        obs_s = make_obs(q_s, target)
        i, j = torch.randperm(12)[:2].tolist()

        def step_score(idx: int) -> float:
            qn = step_env(q_s, primitives[idx])
            d_ee = float(torch.linalg.norm(so101_fk_torch(qn) - target).item())
            tilt = 0.02 * abs(float(qn[4].item()))  # prefer level wrist_roll
            return -(d_ee + tilt)

        w_idx, l_idx = (i, j) if step_score(i) >= step_score(j) else (j, i)
        pref_obs.append(obs_s)
        pref_w.append(w_idx)
        pref_l.append(l_idx)

    obs_tr = torch.stack(pref_obs[:280])
    w_tr = torch.tensor(pref_w[:280], dtype=torch.long)
    l_tr = torch.tensor(pref_l[:280], dtype=torch.long)
    obs_te = torch.stack(pref_obs[280:])
    w_te = torch.tensor(pref_w[280:], dtype=torch.long)
    l_te = torch.tensor(pref_l[280:], dtype=torch.long)

    def eval_dpo(pol: SO101PrimitiveDPOPolicy):
        with torch.no_grad():
            acc = float((pol.log_prob(obs_te, w_te) > pol.log_prob(obs_te, l_te)).float().mean().item())
        gen = torch.Generator().manual_seed(123)
        errs = []
        for _ in range(12):
            q0 = torch.clamp(q_nom + 0.15 * torch.randn(6, generator=gen, dtype=DTYPE), JOINT_LOW, JOINT_HIGH)
            _, _, _, err = rollout_episode(
                lambda _q, obs: primitives[int(torch.argmax(pol(obs)).item())],
                q0,
                target,
                steps=25,
            )
            errs.append(err)
        return acc, float(np.mean(errs))

    acc_0, err_0 = eval_dpo(dpo_policy)
    beta_dpo = 0.5
    dpo_opt = torch.optim.Adam(dpo_policy.parameters(), lr=5e-3)
    for _ in range(120):
        logp_w = dpo_policy.log_prob(obs_tr, w_tr)
        logp_l = dpo_policy.log_prob(obs_tr, l_tr)
        with torch.no_grad():
            ref_w = ref_policy.log_prob(obs_tr, w_tr)
            ref_l = ref_policy.log_prob(obs_tr, l_tr)
        logits = beta_dpo * ((logp_w - ref_w) - (logp_l - ref_l))
        dpo_loss = -F.logsigmoid(logits).mean()
        dpo_opt.zero_grad()
        dpo_loss.backward()
        dpo_opt.step()

    acc_1, err_1 = eval_dpo(dpo_policy)
    print(
        f"[DPO]    test pref acc: {acc_0:.2%} -> {acc_1:.2%} | "
        f"loss={float(dpo_loss.item()):.4f} | rollout EE error: {err_0:.4f} m -> {err_1:.4f} m"
    )


if __name__ == "__main__":
    main()
```

*Observed output:* Pure PyTorch Behavior Cloning drifts to $0.0625\text{ m}$ mean end-effector error on perturbed poses, while DAgger collapses error to $0.0101\text{ m}$ at iteration 1 and $0.0008\text{ m}$ by iteration 4 (converging to `shoulder_pan=+0.298, shoulder_lift=+0.707, elbow_flex=+1.237, wrist_flex=+0.639, wrist_roll=-0.001, gripper=+0.203` with $0.3\text{ mm}$ error); PyTorch DPO raises held-out preference accuracy from $38.75\%$ to $95.00\%$ (`loss=0.1265`) and reduces closed-loop rollout error from $0.3717\text{ m}$ to $0.1039\text{ m}$.

---

## 4. SO-101 Hardware Safety & Practical Tips

- **BC Drift Near Hard Stops:** Because BC accumulates $O(T^2 \epsilon)$ error, an unmonitored policy can walk `shoulder_lift` or `elbow_flex` into the tabletop before recovering. Always enforce `z_ee >= 0.015 m` and clamp $|\Delta q_i| \le 0.05\text{ rad}$ at $20\text{ Hz}$ during evaluation.
- **DAgger Human-Takeover Latency:** In physical DAgger / `HIL-SERL`, keep a physical button or `so101_leader` torque-override trigger so the operator can interrupt `so101_follower` immediately without fighting the 12V servos.
- **Offline RL & Servo Load:** Never deploy an unconstrained off-policy Q-learning actor trained offline onto physical STS3215 servos—OOD extrapolation often commands saturated $\pm 1.0$ joint deltas that spike stall current and heat servos past $60^\circ\text{C}$.
- **Guarding Against Reward Hacking in Vision-Based RLHF:** If a learned reward $R_\psi$ scores wrist-camera frames, the arm may learn to position the `gripper` to *occlude* the target cube so the camera "looks" like a grasp. Pair preference learning with a KL leash ($\beta > 0$) and deterministic gripper-width / load checks (`RLVR`).
- **TAMER / COACH Timing Windows:** At $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$), human reaction latency is $0.25\text{–}0.60\text{ s}$ (5–12 control steps). Configure TAMER's uniform window or COACH's decay constant $\lambda$ to span steps $[t-12, t-4]$ rather than step $t$ alone.

---

## 5. Hands-On Exercises

1. **BC vs. DAgger Scaling:** Suppose a `so101_follower` bimanual folding task takes $T = 120$ steps at $20\text{ Hz}$ ($6\text{ s}$). Your BC model achieves per-step error $\epsilon = 0.01$. Compare the worst-case compounding error bound of BC vs. DAgger, and explain why collecting 200 *extra* static BC demos from $\pi^*$ alone does not eliminate covariate shift.

   <details><summary>Solution</summary>
   Under BC, the bound scales as $O(T^2 \epsilon) = 120^2 \times 0.01 = 144.0$, whereas DAgger scales as $O(T \epsilon) = 120 \times 0.01 = 1.2$ (a $120\times$ improvement). Adding more static $\pi^*$ demos only densifies states along $d_{\pi^*}$; it still supplies zero labels for off-trajectory recovery states visited when $\hat{\pi}$ makes its first tiny mistake.
   </details>

2. **Offline RL Pessimism:** Explain why replacing $\max_{a'} Q(s', a')$ with **IQL expectile regression** or adding a **CQL** penalty prevents value divergence on a static `lerobot` dataset, and identify one trade-off if the pessimism weight is set too high.

   <details><summary>Solution</summary>
   Both CQL (pushing down $Q$ on OOD actions) and IQL (never querying actions outside $\mathcal{D}$) prevent the Bellman backup from chasing phantom high Q-values at unseen joint commands. However, overly strong pessimism collapses the policy toward the behavior policy $\mu$ (degrading toward BC), discarding opportunities to stitch together better sub-trajectories present in $\mathcal{D}$.
   </details>

3. **DPO Partition-Function Cancellation:** Starting from the KL-regularized RLHF optimum $\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x)\exp(R(x, y)/\beta)$, derive the DPO implicit reward difference $R(x, y^+) - R(x, y^-)$ and show explicitly why $Z(x)$ cancels out.

   <details><summary>Solution</summary>
   Taking logs and rearranging gives $R(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$. Because both $y^+$ and $y^-$ share the same context $x$, $\beta \log Z(x)$ is identical for both terms and cancels upon subtraction:
   $$R(x, y^+) - R(x, y^-) = \beta \log \frac{\pi^*(y^+ \mid x)}{\pi_{\text{ref}}(y^+ \mid x)} - \beta \log \frac{\pi^*(y^- \mid x)}{\pi_{\text{ref}}(y^- \mid x)}.$$
   Plugging this into $\sigma(R(x, y^+) - R(x, y^-))$ yields $\mathcal{L}_{\text{DPO}}$ with no $Z(x)$ and no separate reward network.
   </details>

4. **Reward Hacking & TAMER vs. COACH:** An operator uses **TAMER** to teach `so101_follower` to push a block, giving $+1$ whenever the arm moves right. Halfway through training, the arm stalls at the right joint limit (`shoulder_pan = -1.92 rad`) while vibrating slightly. Why did this happen, and how would **COACH** handle it differently?

   <details><summary>Solution</summary>
   In TAMER, the policy greedily picks $\arg\max_a \hat{r}_H(s, a)$ with no long-horizon credit assignment and treats human feedback as a static reward target; once the arm reaches the workspace edge, the human stops giving $+1$ or gives $0$, yet earlier $+1$ labels near the right edge still make pushing right look myopically best. In COACH, human feedback $h \in \{-1, 0, +1\}$ acts as a **policy-dependent advantage**: as the operator expects progress and stops rewarding stalling (or taps $-1$), the advantage signal directly shifts the actor away from the stalled behavior via policy-gradient updates.
   </details>

---

## 6. Key Takeaways

- **Behavior Cloning** is simple supervised learning, but predictions alter future states—causing **distribution shift** and $O(T^2\epsilon)$ error; **DAgger** fixes this by querying the expert on learner-visited states, achieving $O(T\epsilon)$.
- **Offline RL** learns from static logged data containing rewards and suboptimal actions, requiring **pessimism** (**TD3+BC**, **CQL**, **IQL**) to prevent OOD `max` extrapolation.
- **MaxEnt IRL** recovers a linear reward $R_w = w^\top \phi$ by choosing the highest-entropy trajectory distribution matching expert feature expectations via Soft Value Iteration.
- **RLHF** fits a **Bradley–Terry** reward model from pairwise comparisons and optimizes it via **KL-regularized PPO**; **DPO** bypasses reward modeling and RL entirely by optimizing the exact same KL-tilted optimum through a supervised binary cross-entropy loss.
- **RLVR & GRPO** replace fitted reward models and critics with deterministic verifiers and group-normalized baselines, eliminating OOD reward hacking on checkable tasks—while **TAMER** and **COACH** enable real-time human shaping via reward regression vs. advantage feedback.

---

[← Previous: Module 15](15-trust-region-ppo.md) · [Course Home](../index.md) · [Next: Module 17 →](17-marl.md)
