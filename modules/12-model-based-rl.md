[Course Home](../index.md) · [SO-101 Guide](../so101-guide.md) · [← Previous: Module 11](11-off-policy-dqn.md) · [Next: Module 13 →](13-policy-search.md)

# Module 12: Model-Based RL, World Models & Sim-to-Real

> **Source Lecture:** `L12_model_based_rl.pdf` · **Signature SO-101 Task:** Learning an SO-101 dynamics world model & bridging MuJoCo-to-hardware via Dynamics Randomization

> **Interactive Lab:** [Launch Notebook (12_model_based_rl.ipynb)](../notebooks/12_model_based_rl.ipynb ':ignore')

---

## Learning Objectives

By the end of this module, you will be able to:
1. Explain why **Model-Based RL** and **World Models** dramatically improve sample efficiency and safety over model-free RL on physical manipulators, and formalize the **Full Model-Based RL Loop**.
2. State and interpret the **Simulation Lemma**, bounding policy performance error between a simulator/world model and true dynamics via total variation distance and the $\frac{\gamma}{(1-\gamma)^2}$ horizon factor.
3. Contrast **background planning** (**Dyna-Q**) with **decision-time planning** (**Rollout Planning**, **MCTS** with UCT, **AlphaGo / AlphaGo Zero / MuZero**) and choose the right planner for control-loop latency budgets.
4. Distinguish pixel-based latent world models—**PlaNet** (RSSM + CEM receding-horizon planning) vs. **Dreamer** (actor-critic learning via analytic gradients through imagined latent rollouts).
5. Design a **Sim-to-Real** transfer pipeline for `gym_hil` $\to$ `so101_follower` by comparing **Fine-Tuning**, **Progressive Neural Networks**, and **Dynamics Randomization** over servo gains, damping, mass, and latency.

---

## 1. Why This Matters on the Hugging Face SO-101 Arm

Model-free algorithms such as DQN (Module 11) and SAC learn exclusively from real environment interactions, often requiring $10^5\text{–}10^6$ steps. On a physical **Hugging Face LeRobot SO-101** manipulator (`so101_follower`) running at $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$), $10^6$ steps equals nearly **14 hours** of continuous motion—long before which the **Feetech STS3215** servos overheat above $60^\circ\text{C}$, PLA/PETG joints wear, or random exploration slams the end-effector into the table.

Across the six SO-101 joints:

$$q_t = [\text{shoulder\_pan}, \text{shoulder\_lift}, \text{elbow\_flex}, \text{wrist\_flex}, \text{wrist\_roll}, \text{gripper}]^\top \in \mathbb{R}^6$$

Model-Based RL attacks both **sample efficiency** and **safety**:
- **Learn from limited real data:** Collect a few dozen teleoperated (`so101_leader`) or exploratory episodes, fit a dynamics world model $\hat{P}(s' \mid s, a)$ (capturing link coupling, gravity droop on `shoulder_lift`/`elbow_flex`, and servo lag), and generate thousands of synthetic rollouts in memory without stressing hardware.
- **Look before you leap:** At decision time, simulate candidate action sequences through the world model to reject trajectories that collide with the tabletop ($z < 0.015\text{ m}$) or stall the `gripper` before sending commands over the 12V serial bus.
- **Bridge `gym_hil` to real hardware:** Even when we have an analytical physics simulator like MuJoCo (`gym_hil`) or `SO101SimEnv`, physical STS3215 gear backlash, 12V bus sag, cable drag, and USB-serial latency create a **Reality Gap**. **Dynamics Randomization**, **Progressive Neural Networks**, and careful fine-tuning bridge that gap safely.

---

## 2. Core Theory & Mathematics

### 2.1 Model-Based RL & World Models

> **Bridge from Model-Free Deep RL (Module 11):** Model-free methods rely on **Importance Sampling** for off-policy Monte-Carlo ($G^{\pi/\mu}$) and TD targets (noting that $Q$-learning avoids IS by maximizing directly over the target policy's greedy action $\max_{a'}$), **Deep Neural Networks** whose distributed representations can require exponentially fewer parameters than local kernel methods (e.g., SVMs) and learn via SGD + backpropagation, **Experience Replay** (characterized by capacity and transition age to break temporal correlation and reuse samples), **Double DQN (DDQN)** to cure maximization bias by decoupling action selection ($w$) from evaluation ($w^-$), and **Prioritized Experience Replay (PER)** ([Schaul et al., 2015](https://arxiv.org/abs/1511.05952)), which replays high-$|\text{TD error}|$ transitions while fixing loss of diversity via stochastic prioritization and bias via importance-sampling weights. Yet even with replay buffers, model-free agents must still discover dynamics solely through reward-driven trial and error.

In **model-free RL**, the agent maps observations directly to values $Q(s, a)$ or policies $\pi(a \mid s)$ using trial-and-error experience alone. In **model-based RL**, the agent uses collected transitions $\{ (s_t, a_t, r_t, s_{t+1}) \}$ to learn an approximate **World Model** $\hat{M} = (\hat{P}, \hat{R})$ predicting how the environment responds to actions, and then improves its policy via **planning** (and optionally model-free updates) inside $\hat{M}$:

- **Distribution model:** Explicitly outputs probabilities over all next states and rewards, $\hat{P}(s', r \mid s, a)$ (e.g., tabular transition tensor or Gaussian $\mathcal{N}(\mu_\theta(s,a), \Sigma_\theta(s,a))$).
- **Sample model:** Generates a single simulated outcome $(\hat{s}', \hat{r}) \sim \hat{P}(\cdot \mid s, a)$ (e.g., a MuJoCo physics step or generative neural rollout). Distribution models are strictly more informative (any distribution model can produce samples), whereas sample models scale cleanly to high-dimensional robotics and pixel spaces.

### 2.2 Basic World-Model Algorithm & Full Model-Based RL Loop

When we cannot write out exact analytical dynamics (e.g., gear backlash, cable stiffness, and soft contacts on the SO-101), the simplest three-step recipe is:
1. **Generate data:** Execute an initial exploratory or teleoperated policy $\pi_0$ in the real environment to collect $\mathcal{D} = \{(s_i, a_i, r_i, s'_i)\}$.
2. **Fit a model:** Estimate dynamics $\hat{P}$ and reward $\hat{R}$ via least-squares regression or maximum likelihood estimation (MLE).
3. **Plan on the model:** Solve for a policy $\pi$ on $\hat{M}$ (using Value Iteration, Policy Iteration, LQR in continuous space, CEM, or MCTS).

**Distribution-shift edge case:** Running steps 1–3 only once fails whenever the planned policy $\pi$ steers the robot into regions of state-action space absent from $\mathcal{D}$, where $\hat{M}$ extrapolates poorly. The **Full Model-Based RL Loop** closes the feedback cycle by repeatedly deploying $\pi$ on the real robot, appending new transitions to $\mathcal{D}$, refitting $\hat{M}$, and re-planning:

```mermaid
flowchart LR
    R["Real SO-101 / Env"] -->|"1. Collect Transitions (s, a, r, s')"| D["Replay Dataset D"]
    D -->|"2. Fit Dynamics & Reward"| W["World Model M_hat (P_hat, R_hat)"]
    W -->|"3. Plan / Imagine Rollouts"| P["Policy & Value (pi, V, Q)"]
    P -->|"4. Execute Updated Policy"| R
```

### 2.3 The Simulation Lemma

Suppose we evaluate a fixed policy $\pi$ in our learned world model (or simulator) $\hat{M} = (\mathcal{S}, \mathcal{A}, \hat{P}, R, \gamma)$ instead of the true world $M = (\mathcal{S}, \mathcal{A}, P, R, \gamma)$. How large can the value gap $\left| V^\pi_M(s_0) - V^\pi_{\hat{M}}(s_0) \right|$ be?

Assume bounded rewards $R(s, a) \in [0, 1]$, so every value satisfies $0 \le V^\pi(s) \le \frac{1}{1-\gamma}$ (i.e., $\|V^\pi\|_{\infty} \le \frac{1}{1-\gamma}$). Expanding both value functions by one step from $s_0$—which corresponds to stepping once in the real dynamics vs. the simulator under the same action distribution $a_0 \sim \pi(\cdot \mid s_0)$—the shared immediate reward $\mathbb{E}_{a_0 \sim \pi}[R(s_0, a_0)]$ cancels out:

$$V^\pi_M(s_0) - V^\pi_{\hat{M}}(s_0) = \gamma \mathbb{E}_{a_0 \sim \pi(\cdot \mid s_0)} \!\left[ \mathbb{E}_{s_1 \sim P(\cdot \mid s_0, a_0)}[V^\pi_M(s_1)] - \mathbb{E}_{s_1 \sim \hat{P}(\cdot \mid s_0, a_0)}[V^\pi_{\hat{M}}(s_1)] \right]$$

To isolate the one-step model discrepancy from future value errors, add and subtract $\gamma \mathbb{E}_{a_0 \sim \pi, s_1 \sim P}[V^\pi_{\hat{M}}(s_1)]$:

$$V^\pi_M(s_0) - V^\pi_{\hat{M}}(s_0) = \gamma \mathbb{E}_{a_0 \sim \pi, s_1 \sim P}\!\left[V^\pi_M(s_1) - V^\pi_{\hat{M}}(s_1)\right] + \gamma \mathbb{E}_{a_0 \sim \pi}\!\left[\mathbb{E}_{s_1 \sim P}[V^\pi_{\hat{M}}(s_1)] - \mathbb{E}_{s_1 \sim \hat{P}}[V^\pi_{\hat{M}}(s_1)]\right]$$

Recursing on $V^\pi_M(s_t) - V^\pi_{\hat{M}}(s_t)$ across all timesteps $t = 0, 1, 2, \dots$ yields an exponential average along true-dynamics trajectories starting from $s_0$:

$$V^\pi_M(s_0) - V^\pi_{\hat{M}}(s_0) = \frac{\gamma}{1-\gamma} \, \mathbb{E}_{(s,a) \sim d^\pi_M} \!\left[ \mathbb{E}_{s' \sim P(\cdot \mid s, a)}[V^\pi_{\hat{M}}(s')] - \mathbb{E}_{s' \sim \hat{P}(\cdot \mid s, a)}[V^\pi_{\hat{M}}(s')] \right]$$

where $d^\pi_M(s, a) = (1-\gamma) \sum_{t=0}^\infty \gamma^t \Pr^\pi_M(s_t=s, a_t=a \mid s_0)$ is the normalized discounted state-action occupancy under true dynamics $P$. Taking absolute values and applying Hölder's inequality for any bounded function $f$,

$$\left| \mathbb{E}_{x \sim P}[f(x)] - \mathbb{E}_{x \sim Q}[f(x)] \right| \le \|f\|_\infty \|P - Q\|_1 = 2\|f\|_\infty D_{\text{TV}}(P \,\|\, Q)$$

with $f = V^\pi_{\hat{M}}$ and $\|V^\pi_{\hat{M}}\|_\infty \le \frac{1}{1-\gamma}$ gives the **Simulation Lemma**:

$$\left| V^\pi_M(s_0) - V^\pi_{\hat{M}}(s_0) \right| \le \frac{\gamma}{(1-\gamma)^2} \, \mathbb{E}_{(s,a) \sim d^\pi_M} \!\left[ \left\| P(\cdot \mid s, a) - \hat{P}(\cdot \mid s, a) \right\|_1 \right]$$

- **Estimated rewards & worst-case bound:** If rewards are also learned with $|\hat{R}(s,a) - R(s,a)| \le \epsilon_R$ and $\max_{s,a}\|P(\cdot \mid s,a) - \hat{P}(\cdot \mid s,a)\|_1 \le \epsilon_P$, the worst-case bound becomes $\frac{\epsilon_R}{1-\gamma} + \frac{\gamma \epsilon_P}{(1-\gamma)^2}$.
- **Connection to MLE via Pinsker's Inequality:** Because $D_{\text{TV}}(P \,\|\, \hat{P}) = \frac{1}{2}\|P - \hat{P}\|_1 \le \sqrt{\frac{1}{2} D_{\text{KL}}(P \,\|\, \hat{P})}$, minimizing KL divergence (maximum likelihood model fitting) on data sampled from $d^\pi_M$ directly tightens the Simulation Lemma error bound.

**Key insight for SO-101:** Model errors compound quadratically with the effective horizon $\frac{1}{1-\gamma}$. Even a small $1\text{-step}$ prediction error in `shoulder_lift` gravity droop grows by $(1-\gamma)^{-2}$ over long reaching horizons unless we refit along the real trajectory distribution $d^\pi_M$ or re-plan frequently via MPC.

### 2.4 Model Fitting & Epistemic Uncertainty

- **Tabular MLE:** In finite MDPs with $N$ collected transitions, count empirical transitions via indicator functions $\mathbf{1}\{\cdot\}$:
  $$\hat{P}(s' \mid s, a) = \frac{\sum_{i=1}^N \mathbf{1}\{s_i = s, a_i = a, s'_i = s'\}}{\sum_{i=1}^N \mathbf{1}\{s_i = s, a_i = a\}}, \qquad \hat{R}(s, a) = \frac{1}{N(s,a)} \sum_{i: (s_i, a_i)=(s,a)} r_i$$
  By the law of large numbers, $\hat{P} \to P$ as $N(s,a) \to \infty$. *Edge case:* when $N(s,a) = 0$ (unvisited state-action pair), the ratio is undefined; practical tabular implementations apply Laplace smoothing ($+\alpha$ pseudocounts) or restrict planning to visited $(s,a)$ pairs.
- **Parametric / Neural Probabilistic Dynamics:** In continuous 6-DOF joint space, we learn a residual predictor $\hat{s}_{t+1} = s_t + f_\theta(s_t, a_t)$ (predicting state deltas $\Delta s_t$ avoids wasting capacity re-learning the identity mapping) parameterized as a diagonal Gaussian $\mathcal{N}(\mu_\theta(s, a), \text{diag}(\sigma_\theta^2(s, a)))$ trained via Gaussian negative log-likelihood (NLL):
  $$\mathcal{L}_{\text{NLL}}(\theta) = \frac{1}{2}\sum_{i=1}^N \left[ \left(\Delta s_i - \mu_\theta(s_i, a_i)\right)^\top \Sigma_\theta^{-1}(s_i, a_i)\left(\Delta s_i - \mu_\theta(s_i, a_i)\right) + \log \det \Sigma_\theta(s_i, a_i) \right]$$
  with smooth softplus bounds $[\sigma_{\min}^2, \sigma_{\max}^2]$ on log-variance to prevent variance collapse or blow-up.
- **Epistemic vs. Aleatoric Uncertainty:** A single deterministic neural network will confidently hallucinate high rewards in unvisited regions (**model exploitation**). Training a **bootstrap ensemble** $\{(\mu_{\theta_k}, \sigma^2_{\theta_k})\}_{k=1}^K$ on resampled subsets of $\mathcal{D}$ decomposes total predictive variance into **aleatoric uncertainty** (inherent sensor/process noise) and **epistemic uncertainty** (model disagreement where data is scarce):
  $$\bar{\mu} = \frac{1}{K}\sum_{k=1}^K \mu_{\theta_k}(s,a), \qquad \sigma^2_{\text{tot}}(s,a) = \underbrace{\frac{1}{K}\sum_{k=1}^K \sigma^2_{\theta_k}(s,a)}_{\text{Aleatoric variance}} + \underbrace{\frac{1}{K}\sum_{k=1}^K \left(\mu_{\theta_k}(s,a) - \bar{\mu}\right)^2}_{\text{Epistemic variance}}$$
  Planners penalize high epistemic variance $\sigma^2_{\text{ep}}$ to keep trajectories inside well-modeled workspace regions.

### 2.5 Planning: Dyna-Q, LQR & Rollout Planning

Planning algorithms split into two complementary paradigms that can be **blended together** (e.g., using background-trained value/policy networks to guide decision-time search):

| Paradigm | When Planning Runs | Focus | Representative Algorithms |
| :--- | :--- | :--- | :--- |
| **Background Planning** | Continuously between/during episodes | Global policy or value table across visited states | **Dyna-Q**, Dreamer |
| **Decision-Time Planning** | After encountering each new state $s_t$ | Best action right now for current state $s_t$ | **Rollout Planning**, **MCTS**, PlaNet (CEM), **LQR / iLQR** |

- **Continuous-Space LQR / iLQR:** For smooth continuous dynamics $\Delta s_t \approx A_t \delta s_t + B_t \delta a_t$ and quadratic costs, **Linear-Quadratic Regulator (LQR)** and iterative LQR (**iLQR**) compute optimal feedback gains analytically by linearizing the learned world model around a nominal trajectory.
- **Dyna-Q (Model Fitting + Direct RL + Q-Planning):** Integrates direct model-free updates and background simulated planning in one loop:
  1. Observe real transition $(s, a, r, s')$; perform **direct RL** $Q$-learning update:
     $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$
  2. **Update world model** $\text{Model}(s, a) \leftarrow (r, s')$.
  3. Repeat $n$ **planning steps**: sample previously observed $(s_p, a_p)$, query $(r_p, s'_p) \leftarrow \text{Model}(s_p, a_p)$, and apply the same $Q$-learning update to $Q(s_p, a_p)$.
  *Edge case (non-stationary hardware):* If the physical SO-101 picks up a heavier payload or servo friction drifts, stale $\text{Model}(s,a)$ entries mislead $Q$-planning until revisited; adding an exploration bonus proportional to elapsed time $\kappa\sqrt{\tau(s,a)}$ (**Dyna-Q+**) forces periodic re-verification.
- **Rollout Planning:** Pure decision-time planning using Monte-Carlo control on simulated trajectories starting at the *current* state $s_t$. For each candidate first action $a \in \mathcal{A}$, simulate $K$ trajectories of horizon $H$ using the world model and a fast rollout policy $\pi_{\text{rollout}}$ to estimate $\hat{Q}(s_t, a)$ by averaging returns, then execute $\arg\max_a \hat{Q}(s_t, a)$. Unlike global MC control, it estimates values *only* for $s_t$ (requiring $O(|\mathcal{A}| \cdot K \cdot H)$ simulated steps per decision) and discards them immediately after stepping.

### 2.6 Monte-Carlo Tree Search (MCTS)

**MCTS** upgrades Rollout Planning by **accumulating value estimates in a search tree** rooted at $s_t$, focusing simulation budget on promising branches. Each iteration executes four phases:

1. **Selection:** Starting at root $s_t$, traverse known tree nodes by maximizing the **UCT (Upper Confidence Bound for Trees)** score until reaching an expandable leaf:
   $$a^* = \arg\max_a \left( Q(s, a) + c \sqrt{\frac{\ln N(s)}{N(s, a)}} \right)$$
   where $N(s)$ is parent visits, $N(s,a)$ is child edge visits, and $c > 0$ balances exploitation and exploration. *(Edge case: any untried action with $N(s,a)=0$ is assigned score $+\infty$ so every legal child is expanded before UCT compares averages.)*
2. **Expansion:** Add one (or more) new child state node(s) $s'$ for an untried action from the leaf.
3. **Simulation (Rollout):** Run a fast rollout policy $\pi_{\text{rollout}}$ from $s'$ until termination or depth limit $H$, obtaining return $G$.
4. **Backup:** Propagate $G$ back along the visited path $(s_0, a_0), \dots, (s_L, a_L)$ to the root, incrementing $N(s,a) \leftarrow N(s,a) + 1$ and updating the running mean $Q(s,a) \leftarrow Q(s,a) + \frac{G - Q(s,a)}{N(s,a)}$.

After the search budget expires, execute the root action with highest visit count $N(s_t, a)$ (most robust to outlier rollouts) or highest $Q(s_t, a)$.

### 2.7 AlphaGo, AlphaGo Zero & MuZero

Deep RL scaled MCTS from small games to superhuman play by replacing uniform tree search with learned neural priors, value estimators, and latent world models:

- **AlphaGo ([Silver et al., 2016](https://www.nature.com/articles/nature16961)):** Combined four components: (i) a **SL policy network** trained on millions of human Go positions ($19\times 19\times 48$ board feature planes), (ii) a **fast rollout policy** (faster than SL, less accurate, used during leaf simulation), (iii) an **RL policy network** initialized at SL weights and refined via self-play against prior checkpoints using game outcomes $z \in \{-1, +1\}$, and (iv) a **value network** $v_\theta(s)$. MCTS selection used **PUCT (Predictor + UCT)** biased by prior $P(s, a)$:
  $$a_t = \arg\max_a \left( Q(s_t, a) + c_{\text{puct}} \, P(s_t, a) \frac{\sqrt{\sum_b N(s_t, b)}}{1 + N(s_t, a)} \right)$$
  and backed up a convex mixture of the value network and fast rollout outcome: $V(s_L) = (1 - \lambda)\, v_\theta(s_L) + \lambda\, z_L$.
- **AlphaGo Zero:** Eliminated *all* human data and hand-crafted features (input is raw black/white stones), collapsed policy and value into a **single dual-head network** $(p, v) = f_\theta(s)$, and **removed Monte-Carlo rollouts entirely** ($\lambda = 0$, evaluating leaves purely via $v$). At each move, MCTS search probabilities $\pi_{\text{MCTS}}(a \mid s) \propto N(s, a)^{1/\tau}$ act as an improved policy target trained via:
  $$\ell(\theta) = (z - v)^2 - \pi_{\text{MCTS}}^\top \log p + c\|\theta\|^2$$
- **MuZero:** Dropped the requirement of knowing environment rules or simulator transitions during search! MuZero learns a **task-grounded latent world model** covering four outputs (policy, value, reward, and new hidden state) via three networks:
  1. **Representation:** $s^0 = h_\theta(o_1, \dots, o_t)$ encodes observations into an initial hidden state.
  2. **Dynamics:** $(r^k, s^k) = g_\theta(s^{k-1}, a^k)$ predicts immediate reward and next hidden state.
  3. **Prediction:** $(p^k, v^k) = f_\theta(s^k)$ outputs policy logits and value from any hidden state.
  MCTS runs purely in latent space on $(g_\theta, f_\theta)$, trained end-to-end by unrolling $K$ hypothetical steps against real trajectories and matching predicted rewards $u_{t+k}$, MCTS policies $\pi_{t+k}$, and value targets $z_{t+k}$:
  $$\mathcal{L}_t(\theta) = \sum_{k=0}^K \left[ \ell^r(u_{t+k}, r_t^k) + \ell^v(z_{t+k}, v_t^k) + \ell^p(\pi_{t+k}, p_t^k) \right] + c\|\theta\|^2$$
  Because MuZero never reconstructs raw observations, it avoids wasting capacity modeling irrelevant background pixels.

### 2.8 Learning Dynamics from Pixels: PlaNet & Dreamer

When the SO-101 relies on wrist/overhead RGB cameras without exact object coordinates, the environment is a **POMDP**. Both **PlaNet** and **Dreamer** learn a compact **Recurrent State-Space Model (RSSM)** combining a deterministic recurrent memory $h_t$ and a stochastic latent $z_t$ (full latent state $s_t = (h_t, z_t)$):

$$h_t = f_\theta(h_{t-1}, z_{t-1}, a_{t-1}), \quad z_t \sim p_\theta(z_t \mid h_t) \text{ (prior)}, \quad z_t \sim q_\theta(z_t \mid h_t, o_t) \text{ (posterior)}$$

alongside an observation decoder $p_\theta(o_t \mid s_t)$ and reward predictor $p_\theta(r_t \mid s_t)$, trained by maximizing the variational **ELBO** (observation log-likelihood + reward log-likelihood minus $-D_{\text{KL}}(q_\theta(z_t \mid h_t, o_t) \,\|\, p_\theta(z_t \mid h_t))$), often augmented with multi-step *latent overshooting* for open-loop accuracy.

- **PlaNet ([Hafner et al., 2019](https://arxiv.org/abs/1811.04551)):** Does **not** train an explicit policy network. At every real step $t$, it encodes past images $(o_{\le t}, a_{<t})$ into $s_t$ and runs **Cross-Entropy Method (CEM)** optimization in latent space: initialize a Gaussian $\mathcal{N}(\mu, \text{diag}(\sigma^2))$ over action sequences $a_{t:t+H}$, sample $M$ candidate sequences, evaluate predicted returns via RSSM rollouts, refit $(\mu, \sigma)$ to the top-$E$ elite sequences for $I$ iterations, and execute *only the first planned action* $a_t^*$ (receding-horizon MPC).
- **Dreamer (v1 / v2 / v3):** Amortizes decision-time search into an **Actor-Critic trained purely in imagination**:
  1. Unroll imagined trajectories $\{s_\tau, a_\tau, r_\tau\}_{\tau=t}^{t+H}$ in the RSSM using actor $a_\tau \sim \pi_\phi(a_\tau \mid s_\tau)$.
  2. Compute exponentially weighted **$\lambda$-returns** combining $1$-step rewards and bootstrapped critic values $V_\psi$:
     $$V^\lambda_\tau = r_\tau + \gamma \begin{cases} (1 - \lambda) V_\psi(s_{\tau+1}) + \lambda V^\lambda_{\tau+1} & \text{if } \tau < t + H \\ V_\psi(s_{t+H}) & \text{if } \tau = t + H \end{cases}$$
     and train the critic to minimize $\frac{1}{2}\left\| V_\psi(s_\tau) - \text{sg}(V^\lambda_\tau) \right\|^2$, where $\text{sg}(\cdot)$ stops gradients at the target.
  3. Update the actor $\pi_\phi$ by **backpropagating analytic value gradients $\nabla_\phi \sum_\tau V^\lambda_\tau$ directly through the differentiable RSSM dynamics**—enabling fast single-pass deployment with zero online search:
     - **DreamerV1:** Continuous Gaussian latents with reparameterization gradients.
     - **DreamerV2 ([Hafner et al., 2021](https://arxiv.org/abs/2010.02193)):** Discrete categorical latents ($32 \times 32$ one-hot vectors) using **straight-through gradients** and **KL balancing** (weighting prior-vs-posterior KL terms asymmetrically to prevent posterior collapse), mastering Atari.
     - **DreamerV3 ([Hafner et al., Nature 2025](https://www.nature.com/articles/s41586-025-08744-2)):** Single fixed hyperparameter set working "out of the box" across DMControl, Atari, Procgen, Minecraft, and robotics via **symlog transformation** $\text{symlog}(x) = \text{sign}(x)\ln(|x|+1)$ on observations/rewards/values, percentile return normalization, and regularized free-bits KL losses.

### 2.9 Sim-to-Real & Narrowing the Reality Gap

Training in `SO101SimEnv` or MuJoCo (`gym_hil`) avoids hardware wear, yet policies degrade when transferred onto physical `so101_follower` hardware due to the **Reality Gap** (unmodeled joint friction, STS3215 backlash, 12V droop, cable stiffness, and camera lighting shifts). Four complementary techniques from **Tan et al. ([2018](https://arxiv.org/abs/1804.10332))** narrow this gap:

1. **Improved Modeling / System Identification:** Fit physical parameters (link inertias, PD gains, latency) directly from real `so101_follower` telemetry logs.
2. **Fine-Tuning:** Pre-train in simulation, then continue gradient updates on real hardware rollouts.
3. **Progressive Neural Networks:** Freeze simulation columns and attach trainable target columns via lateral connections.
4. **Randomization (Dynamics & Domain Randomization):** Train under random physical perturbations and randomized dynamics/visual parameters each episode.

### 2.10 Progressive Neural Networks vs. Fine-Tuning

- **Fine-Tuning:** Simple and parameter-efficient ($O(1)$ model size), ideal when target data is abundant. However, on a physical SO-101 where collecting $10^4$ real trajectories is expensive, fine-tuning risks **overfitting small real datasets** and **catastrophic forgetting** of broad kinematic skills learned in simulation.
- **Progressive Neural Networks ([Rusu et al., 2016](https://arxiv.org/abs/1610.04286)):** Freeze the weights of pre-trained source (sim) network columns and add a new trainable column for the target (real) task, connected through lateral projections at each hidden layer $i$:
  $$h_i^{(k)} = f\!\left(W_i^{(k)} h_{i-1}^{(k)} + \sum_{j < k} U_i^{(k:j)} h_{i-1}^{(j)}\right)$$
  Freezing column $1$ completely prevents catastrophic forgetting, preserves low-level sim features (kinematics, visual edge detectors), and supports multi-task transfer—trading off growing parameters ($O(K^2)$ lateral adapters across $K$ sequential columns).

### 2.11 Dynamics Randomization

Rather than trying to identify one exact simulator model $\xi^*$, **Dynamics Randomization** ([Tan et al., 2018](https://arxiv.org/abs/1804.10332)) samples physical parameters $\xi \sim p(\Xi)$ at every simulation episode—randomizing link masses, joint viscous damping, Coulomb friction, servo PD gains, observation noise, external perturbations, and control latency $\Delta_{\text{delay}}$—and maximizes expected return across the parameter distribution:

$$\max_\theta \; \mathbb{E}_{\xi \sim p(\Xi)} \!\left[ \mathbb{E}_{\tau \sim P_\xi, \pi_\theta} \left[ \sum_{t=0}^{H-1} \gamma^t R(s_t, a_t) \right] \right]$$

- **Conservatism vs. Coverage Tradeoff:** If $p(\Xi)$ is too narrow, $\xi_{\text{real}} \notin \text{supp}(p(\Xi))$ causes Sim-to-Real failure; if $p(\Xi)$ is overly wide, no single open-loop policy can succeed across extreme dynamics, producing overly conservative behavior.
- **Adaptive / History-Aware Policies:** Pairing Dynamics Randomization with recurrent (LSTM/GRU) or stacked state-action histories enables implicit **online system identification**, allowing the policy to infer `so101_follower`'s actual 12V sag and friction within the first few $20\text{ Hz}$ steps for **zero-shot Sim-to-Real transfer** (often paired with visual **Domain Randomization** over lighting/textures for RGB policies).

---

## 3. Worked SO-101 Examples

### Example 1 — SO-101 Problem Formulation (World Model + Sim-to-Real)

Formulate the signature task—**learning an SO-101 dynamics world model & bridging MuJoCo-to-hardware via Dynamics Randomization**—as a finite-horizon / discounted MDP with uncertainty:
- **State ($s_t \in \mathbb{R}^{18}$):** Matching `SO101SimEnv`, $s_t = [q_t, \dot{q}_t, p_{\text{ee}}(q_t), p_{\text{target}} - p_{\text{ee}}(q_t)]^\top$, where $q_t \in \mathbb{R}^6$ covers `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, and `gripper` (radians), and $\dot{q}_t \in \mathbb{R}^6$ (rad/s).
- **Action ($a_t \in [-1, 1]^6$):** Normalized joint increments scaled by $0.06\text{ rad}$ ($\Delta q_t = 0.06\,a_t$ at $20\text{ Hz}$).
- **Learned Residual World Model:** An ensemble $\{f_{\theta_k}\}_{k=1}^K$ predicting joint deltas $\Delta \hat{q}_{t+1}^{(k)} = f_{\theta_k}(q_t, \dot{q}_t, a_t)$ trained on $\mathcal{D}$ with MSE + L2 weight decay, giving mean $\bar{\Delta q}$ and epistemic variance $\sigma^2_{\text{ep}}(s_t, a_t)$.
- **Reward / Cost:**
  $$R(s_t, a_t) = -\|p_{\text{ee}}(q_{t+1}) - p_{\text{target}}\|_2 - 0.02\|a_t\|_2^2 - \beta\,\sigma^2_{\text{ep}}(s_t, a_t) - 1.0\,\mathbf{1}\{z_{\text{ee}} < 0.015\} + 5.0\,\mathbf{1}\{d < 0.025\}$$
- **Dynamics Randomization Vector ($\xi$):** Randomized per training episode over STS3215 gain scale $\in [0.75, 1.15]$, joint damping $\in [0.02, 0.20]$, `shoulder_lift`/`elbow_flex` gravity droop $\in [0.0, 0.018]\text{ rad}$, and serial latency $\in \{0, 1\}\text{ steps}$.

### Example 2 — Step-by-Step Numerical Walkthrough

**Part A: Simulation Lemma Bound on `shoulder_lift` Gravity Droop.**
Suppose an SO-101 reaching policy $\pi$ operates at $\gamma = 0.90$ with normalized per-step reward $R \in [0, 1]$ (max value $\frac{1}{1-\gamma} = 10$). Suppose the nominal world model $\hat{P}$ underestimates `shoulder_lift` gravity droop, giving expected $L_1$ transition error $\mathbb{E}_{(s,a)\sim d^\pi_M}[\|P(\cdot\mid s,a) - \hat{P}(\cdot\mid s,a)\|_1] = 0.04$ while the reward function $R$ is known. By the Simulation Lemma:

$$\left| V^\pi_M(s_0) - V^\pi_{\hat{M}}(s_0) \right| \le \frac{\gamma}{(1-\gamma)^2} (0.04) = \frac{0.90}{(0.10)^2} (0.04) = 90 \times 0.04 = 3.60$$

Notice why a seemingly tiny $4\%$ single-step distribution discrepancy permits up to a $3.60$-unit value gap ($36\%$ of the maximum possible return $10$): errors compound over the effective horizon $\frac{1}{1-\gamma} = 10$ steps.

**Part B: One MCTS UCT Selection & Backup Step.**
At root state $s_0$ (`shoulder_lift` $= 0.35\text{ rad}$, `elbow_flex` $= 0.75\text{ rad}$, total visits $N(s_0) = 16$), the planner evaluates two macro-actions with exploration constant $c = 1.0$:
- Action $a_1$ (`lift_up`: $\Delta q_{\text{lift}} = -0.05\text{ rad}$): $N(s_0, a_1) = 10$, current mean $Q(s_0, a_1) = -0.42$.
- Action $a_2$ (`extend_forward`: $\Delta q_{\text{elbow}} = +0.05\text{ rad}$): $N(s_0, a_2) = 6$, current mean $Q(s_0, a_2) = -0.48$.

1. **Selection (UCT):**
   $$\text{UCT}(s_0, a_1) = -0.42 + 1.0\sqrt{\frac{\ln 16}{10}} = -0.42 + \sqrt{0.2773} = -0.42 + 0.5266 = +0.1066$$
   $$\text{UCT}(s_0, a_2) = -0.48 + 1.0\sqrt{\frac{\ln 16}{6}} = -0.48 + \sqrt{0.4621} = -0.48 + 0.6798 = +0.1998$$
   Because $+0.1998 > +0.1066$, MCTS selects **$a_2$** (`extend_forward`).
2. **Simulation & Backup:** Expanding and rolling out from $s'(s_0, a_2)$ via the world model returns $G = -0.20$. Updating edge $(s_0, a_2)$:
   $$N(s_0, a_2) \leftarrow 6 + 1 = 7, \qquad Q(s_0, a_2) \leftarrow -0.48 + \frac{-0.20 - (-0.48)}{7} = -0.48 + 0.04 = -0.44$$
   Root count increments to $N(s_0) = 17$.

### Example 3 — Runnable Python Implementation (Ensemble World Model + CEM + Dynamics Randomization)

This self-contained NumPy script fits a $K=3$ bootstrapped ensemble world model on `SO101DynamicsEnv`—once with **nominal** physics and once with **Dynamics Randomization**—then plans with **PlaNet-style CEM receding-horizon MPC** (penalizing epistemic variance) on a mismatched "real" SO-101 arm:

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
    th1, th2, th3 = lift, lift + elbow, lift + elbow + wrist_f
    r = l1 * np.sin(th1) + l2 * np.sin(th2) + l3 * np.sin(th3)
    z = z0 + l1 * np.cos(th1) + l2 * np.cos(th2) + l3 * np.cos(th3)
    return np.array([r * np.cos(pan), r * np.sin(pan), z], dtype=np.float64)


class SO101DynamicsEnv:
    """SO-101 kinematic-dynamic env supporting Dynamics Randomization."""

    def __init__(self, gain_scale=1.0, damping=0.08, gravity_droop=0.0,
                 step_scale=0.06, seed=0):
        self.rng = np.random.default_rng(seed)
        self.gain_scale = gain_scale
        self.damping = damping
        self.gravity_droop = gravity_droop
        self.step_scale = step_scale
        self.q = np.zeros(6)
        self.q_dot = np.zeros(6)

    def reset(self):
        self.q = np.array([0.0, 0.35, 0.75, 0.45, 0.0, 1.20], dtype=np.float64)
        self.q_dot = np.zeros(6, dtype=np.float64)
        return self.q.copy(), self.q_dot.copy()

    def step(self, action: np.ndarray):
        a = np.clip(action, -1.0, 1.0)
        droop = np.array([
            0.0, self.gravity_droop * np.sin(self.q[1]),
            0.5 * self.gravity_droop * np.sin(self.q[1] + self.q[2]),
            0.0, 0.0, 0.0,
        ])
        dq = self.gain_scale * self.step_scale * a - self.damping * 0.05 * self.q_dot + droop
        next_q = np.clip(self.q + dq, JOINT_LOW, JOINT_HIGH)
        if so101_forward_kinematics(next_q)[2] < 0.015:
            next_q[1:4] = self.q[1:4]
        self.q_dot = (next_q - self.q) / 0.05
        self.q = next_q
        return self.q.copy(), self.q_dot.copy()


def featurize(q: np.ndarray, q_dot: np.ndarray, a: np.ndarray) -> np.ndarray:
    return np.concatenate([q, q_dot * 0.05, a, np.sin(q), np.cos(q), [1.0]])


def collect_dataset(n_episodes=30, horizon=25, randomize=False, seed=42):
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for ep in range(n_episodes):
        env = SO101DynamicsEnv(
            gain_scale=rng.uniform(0.75, 1.15) if randomize else 1.0,
            damping=rng.uniform(0.02, 0.20) if randomize else 0.08,
            gravity_droop=rng.uniform(0.0, 0.018) if randomize else 0.0,
            seed=seed + ep,
        )
        q, qd = env.reset()
        for _ in range(horizon):
            a = rng.uniform(-1.0, 1.0, size=6)
            nq, nqd = env.step(a)
            X.append(featurize(q, qd, a))
            Y.append(nq - q)
            q, qd = nq, nqd
    return np.array(X), np.array(Y)


def fit_ensemble(X, Y, k_models=3, l2=1e-2, seed=0):
    rng = np.random.default_rng(seed)
    models, n = [], len(X)
    for _ in range(k_models):
        idx = rng.integers(0, n, size=n)
        Xb, Yb = X[idx], Y[idx]
        W = np.linalg.solve(Xb.T @ Xb + l2 * np.eye(Xb.shape[1]), Xb.T @ Yb)
        models.append(W)
    return models


def cem_plan(q0, qd0, target, models, horizon=8, pop=64, elites=12,
             iters=3, unc_weight=2.0, seed=7):
    rng = np.random.default_rng(seed)
    mean, std = np.zeros((horizon, 6)), np.ones((horizon, 6)) * 0.7
    for _ in range(iters):
        acts = np.clip(mean + std * rng.standard_normal((pop, horizon, 6)), -1.0, 1.0)
        returns = np.zeros(pop)
        for m in range(pop):
            q, qd = q0.copy(), qd0.copy()
            for h in range(horizon):
                feat = featurize(q, qd, acts[m, h])
                preds = np.array([feat @ W for W in models])
                nq = np.clip(q + preds.mean(axis=0), JOINT_LOW, JOINT_HIGH)
                qd = (nq - q) / 0.05
                q = nq
                ee = so101_forward_kinematics(q)
                z_pen = 5.0 if ee[2] < 0.015 else 0.0
                returns[m] += (-np.linalg.norm(ee - target) - 0.02 * np.sum(acts[m, h] ** 2)
                               - unc_weight * preds.var(axis=0).sum() - z_pen)
        elite_idx = np.argsort(returns)[-elites:]
        mean = acts[elite_idx].mean(axis=0)
        std = np.maximum(acts[elite_idx].std(axis=0), 0.05)
    return mean[0]


def evaluate(models, target, steps=35):
    real_env = SO101DynamicsEnv(gain_scale=0.80, damping=0.16, gravity_droop=0.014, seed=99)
    q, qd = real_env.reset()
    for t in range(steps):
        q, qd = real_env.step(cem_plan(q, qd, target, models, seed=100 + t))
    ee = so101_forward_kinematics(q)
    return float(np.linalg.norm(ee - target)), ee


if __name__ == "__main__":
    target = np.array([0.24, 0.08, 0.06])
    X_nom, Y_nom = collect_dataset(randomize=False, seed=1)
    X_dr, Y_dr = collect_dataset(randomize=True, seed=2)
    err_nom, ee_nom = evaluate(fit_ensemble(X_nom, Y_nom, seed=10), target)
    err_dr, ee_dr = evaluate(fit_ensemble(X_dr, Y_dr, seed=20), target)
    print(f"Nominal World Model -> Real Arm Error: {err_nom:.4f} m, EE={np.round(ee_nom, 4)}")
    print(f"DR World Model      -> Real Arm Error: {err_dr:.4f} m, EE={np.round(ee_dr, 4)}")
```

Typical output shows the nominal model lagging in height due to unmodeled droop (`0.0117 m` error), whereas the Dynamics-Randomized ensemble halves the Sim-to-Real error (`0.0050 m`).

### Example 4 — Algorithm Comparison & Real-World LeRobot Transfer Case

When deploying onto a physical `so101_follower` from `gym_hil` MuJoCo simulation, choose your planning and Sim-to-Real strategy based on compute latency and real-world data budget:

| Method | Planning / Transfer Mechanism | Compute at 20 Hz | Real Data Needed | Best SO-101 Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **Dyna-Q** | Tabular/small-net background $Q$-planning | $< 1\text{ ms}$ | Low–Moderate | Discrete macro-skills (approach, grasp, lift) |
| **PlaNet (RSSM + CEM)** | Decision-time receding-horizon latent search | $15\text{–}40\text{ ms}$ | Moderate | Wrist/overhead RGB pick-and-place with no policy net |
| **Dreamer (v1–v3)** | Actor-critic via analytic gradients in imagination | $< 2\text{ ms}$ | Moderate | Fast $20\text{–}30\text{ Hz}$ vision-based servoing |
| **Fine-Tuning** | Warm-start sim weights on real episodes | $< 2\text{ ms}$ | Low (risks overfitting) | Minor payload shift on a fixed tabletop task |
| **Progressive Nets** | Freeze sim column + lateral connections to real column | $< 3\text{ ms}$ | Low–Moderate | Transferring `gym_hil` vision features without forgetting |
| **Dynamics Randomization** | Train across randomized $\xi$ (gain, friction, latency) | $< 2\text{ ms}$ | Zero (for zero-shot) | Robust zero-shot `gym_hil` $\to$ `so101_follower` baseline |

**Recommended LeRobot Pipeline:** Pre-train in `gym_hil` with **Dynamics Randomization** over STS3215 PD gains ($\pm 20\%$), link mass ($\pm 15\%$), and $0\text{–}50\text{ ms}$ serial latency; deploy zero-shot on `so101_follower` with strict safety clamping; and optionally add a **Progressive Net** column or **HIL-SERL** human-intervened fine-tuning for sub-centimeter insertion tasks.

### Example 5 — Probabilistic Ensemble Uncertainty, Gaussian NLL & 12V STS3215 Load Safety Penalty

At a $20\text{ Hz}$ step ($\Delta t = 0.05\text{ s}$), the SO-101 arm is at `shoulder_lift` $= 0.60\text{ rad}$ and `elbow_flex` $= 0.85\text{ rad}$. A $K=3$ probabilistic ensemble predicts the next `shoulder_lift` delta $\Delta q_{\text{lift}}$ (in radians) and 12V Feetech STS3215 load fraction $\hat{\tau}_{\text{load}} \in [0, 1]$ (where $1.0 = 30\text{ kg}\cdot\text{cm}$ stall rating, safe limit $\le 0.80$) for two candidate actions:

| Candidate Action | Ensemble Means $\mu_{1,2,3}$ ($\text{rad}$) | Predicted Variances $\sigma_{1,2,3}^2$ ($\text{rad}^2$) | Task Reward $r_{\text{prog}}$ | Control Cost $0.02\|a\|^2$ | Predicted STS3215 Load $\hat{\tau}_{\text{load}}$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **$a_A$ (aggressive reach)** | $(0.048,\; 0.063,\; 0.033)$ | $(0.0004,\; 0.0009,\; 0.0005)$ | $+0.350$ | $0.025$ | $0.88$ ($> 0.80$ limit) |
| **$a_B$ (controlled reach)** | $(0.037,\; 0.040,\; 0.043)$ | $(0.0001,\; 0.0001,\; 0.0001)$ | $+0.290$ | $0.015$ | $0.62$ ($\le 0.80$ limit) |

1. **Ensemble Mean, Aleatoric Variance, and Epistemic Variance:**
   - For **$a_A$**:
     $$\bar{\mu}_A = \frac{0.048 + 0.063 + 0.033}{3} = 0.048\text{ rad}$$
     $$\bar{\sigma}^2_{\text{al},A} = \frac{0.0004 + 0.0009 + 0.0005}{3} = 0.0006\text{ rad}^2$$
     $$\sigma^2_{\text{ep},A} = \frac{(0.048 - 0.048)^2 + (0.063 - 0.048)^2 + (0.033 - 0.048)^2}{3} = \frac{0 + 0.000225 + 0.000225}{3} = 0.000150\text{ rad}^2$$
     Total predictive variance: $\sigma^2_{\text{tot},A} = 0.0006 + 0.000150 = 0.000750\text{ rad}^2$.
   - For **$a_B$**:
     $$\bar{\mu}_B = \frac{0.037 + 0.040 + 0.043}{3} = 0.040\text{ rad}$$
     $$\bar{\sigma}^2_{\text{al},B} = \frac{0.0001 + 0.0001 + 0.0001}{3} = 0.0001\text{ rad}^2$$
     $$\sigma^2_{\text{ep},B} = \frac{(-0.003)^2 + 0^2 + (+0.003)^2}{3} = \frac{0.000018}{3} = 0.000006\text{ rad}^2$$
     Total predictive variance: $\sigma^2_{\text{tot},B} = 0.0001 + 0.000006 = 0.000106\text{ rad}^2$.

2. **Gaussian NLL Update on Observed $20\text{ Hz}$ Transition:**
   Suppose executing $a_B$ produces actual joint motion $y = 0.041\text{ rad}$. For model $k=1$ ($\mu_1 = 0.037$, $\sigma_1^2 = 0.0001$):
   $$\mathcal{L}_{\text{NLL}}^{(1)} = \frac{1}{2}\left[\ln(2\pi \cdot 0.0001) + \frac{(0.041 - 0.037)^2}{0.0001}\right] = \frac{1}{2}\left[-7.3724 + \frac{0.000016}{0.0001}\right] = \frac{1}{2}(-7.3724 + 0.1600) = -3.6062$$

3. **Risk- & Load-Sensitive Planner Score:**
   Using epistemic penalty $\beta = 500\text{ rad}^{-2}$ and STS3215 overload penalty $1.0\,\mathbf{1}\{\hat{\tau}_{\text{load}} > 0.80\}$:
   $$J(a_A) = 0.350 - 0.025 - 500(0.000150) - 1.0 = 0.325 - 0.075 - 1.0 = -0.750$$
   $$J(a_B) = 0.290 - 0.015 - 500(0.000006) - 0.0 = 0.275 - 0.003 - 0.0 = +0.272$$
   Because $+0.272 > -0.750$, the planner rejects the aggressive out-of-distribution / high-load command $a_A$ and executes **$a_B$**.

### Example 6 — Dreamer $\lambda$-Return, Symlog Critic Loss & Dynamics Randomization Expected Return

**Part A: Dreamer Imagined $\lambda$-Return & Symlog Critic Loss ($20\text{ Hz}$ Grasp Rollout).**
During an $H = 3$ imagined RSSM rollout at $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$) for `wrist_flex` + `gripper` grasp closure ($\gamma = 0.90$, $\lambda = 0.95$), the reward head and critic predict:
- Imagined rewards: $r_0 = 0.20$, $r_1 = 0.40$, $r_2 = 1.00$
- Critic values: $V_\psi(s_0) = 0.80$, $V_\psi(s_1) = 1.20$, $V_\psi(s_2) = 1.60$, $V_\psi(s_3) = 2.00$

Computing the $\lambda$-returns backward from $\tau = 3$ ($V^\lambda_3 = V_\psi(s_3) = 2.000$):
- $\tau = 2$:
  $$V^\lambda_2 = 1.00 + 0.90\bigl[(0.05)(2.000) + (0.95)(2.000)\bigr] = 1.00 + 0.90(2.000) = 2.800$$
- $\tau = 1$:
  $$V^\lambda_1 = 0.40 + 0.90\bigl[(0.05)(1.600) + (0.95)(2.800)\bigr] = 0.40 + 0.90(0.080 + 2.660) = 0.40 + 2.466 = 2.866$$
- $\tau = 0$:
  $$V^\lambda_0 = 0.20 + 0.90\bigl[(0.05)(1.200) + (0.95)(2.866)\bigr] = 0.20 + 0.90(0.060 + 2.7227) = 0.20 + 2.50443 = 2.70443$$

With DreamerV3's $\text{symlog}(x) = \text{sign}(x)\ln(|x| + 1)$ compression (with target $\text{sg}(V^\lambda_0)$ treated as constant):
$$\text{symlog}(V_\psi(s_0)) = \ln(1 + 0.80) = 0.58779, \qquad \text{symlog}(V^\lambda_0) = \ln(1 + 2.70443) = 1.30953$$
$$\mathcal{L}_{\text{critic}}(\psi, s_0) = \frac{1}{2}\left(0.58779 - 1.30953\right)^2 = \frac{1}{2}(-0.72174)^2 = 0.26045$$
Notice how symlog compresses the raw squared error from $\frac{1}{2}(0.80 - 2.70443)^2 = 1.81343$ down to $0.26045$, stabilizing critic gradients across tasks with wildly different reward scales.

**Part B: Dynamics Randomization Expected Return Across 12V STS3215 Regimes.**
Suppose `so101_follower` encounters three physical operating regimes $\xi \in \Xi$ with prior probabilities $p(\xi)$:

| Regime $\xi$ | Probability $p(\xi)$ | Nominal Policy Return $J_\xi(\pi_{\text{nom}})$ | DR Policy Return $J_\xi(\pi_{\text{DR}})$ |
| :--- | :--- | :--- | :--- |
| **$\xi_1$: Nominal $12.0\text{ V}$** | $0.50$ | $+9.20$ | $+8.60$ |
| **$\xi_2$: Warm servo ($55^\circ\text{C}$, $11.4\text{ V}$ sag)** | $0.30$ | $+3.00$ (droop miss) | $+8.10$ |
| **$\xi_3$: Heavy payload ($11.0\text{ V}$, $+20\text{ ms}$ lag)** | $0.20$ | $-4.00$ ($>80\%$ stall) | $+7.00$ |

Computing the exact expected return $\mathbb{E}_{\xi \sim p(\Xi)}[J_\xi(\pi)]$:
$$\mathbb{E}[J(\pi_{\text{nom}})] = 0.50(9.20) + 0.30(3.00) + 0.20(-4.00) = 4.60 + 0.90 - 0.80 = +4.70$$
$$\mathbb{E}[J(\pi_{\text{DR}})] = 0.50(8.60) + 0.30(8.10) + 0.20(7.00) = 4.30 + 2.43 + 1.40 = +8.13$$
Even though $\pi_{\text{DR}}$ sacrifices $0.60$ return on nominal $12.0\text{ V}$ physics (conservatism tradeoff), it improves expected real-world return by $+3.43$ ($+73\%$) and avoids the STS3215 stall regime completely.

### Example 7 — Runnable PyTorch Implementation (Probabilistic Ensemble World Model + CEM + Dynamics Randomization)

This self-contained PyTorch script trains a $K=3$ **probabilistic Gaussian neural ensemble** (`ProbabilisticDynamicsNet` predicting $(\mu_\theta, \log\sigma_\theta^2)$ via Gaussian NLL with bounded log-variances) in strict `torch.float32`, compares **nominal** vs. **Dynamics-Randomized** training across the 6 SO-101 joints (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`), and evaluates batched **CEM receding-horizon planning** on a mismatched $20\text{ Hz}$ physical arm with gravity droop and $1$-step serial latency:

```python
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
np.random.seed(0)

JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]
JOINT_LOW = torch.tensor([-1.92, -1.75, -1.69, -1.66, -2.74, 0.00], dtype=torch.float32)
JOINT_HIGH = torch.tensor([1.92, 1.75, 1.69, 1.66, 2.74, 1.75], dtype=torch.float32)


def so101_fk_torch(q: torch.Tensor) -> torch.Tensor:
    """Batched 6-DOF SO-101 forward kinematics in float32: (..., 6) -> (..., 3)."""
    pan, lift, elbow, wrist_f = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    l1, l2, l3, z0 = 0.116, 0.135, 0.134, 0.115
    th1 = lift
    th2 = lift + elbow
    th3 = lift + elbow + wrist_f
    r = l1 * torch.sin(th1) + l2 * torch.sin(th2) + l3 * torch.sin(th3)
    z = z0 + l1 * torch.cos(th1) + l2 * torch.cos(th2) + l3 * torch.cos(th3)
    return torch.stack([r * torch.cos(pan), r * torch.sin(pan), z], dim=-1)


class SO101DynamicsEnvTorch:
    """20 Hz SO-101 manipulator env with 12V STS3215 droop, damping, and latency."""

    def __init__(self, gain_scale=1.0, damping=0.08, gravity_droop=0.0,
                 action_delay=0, step_scale=0.06):
        self.gain_scale = float(gain_scale)
        self.damping = float(damping)
        self.gravity_droop = float(gravity_droop)
        self.action_delay = int(action_delay)
        self.step_scale = float(step_scale)
        self.q = torch.zeros(6, dtype=torch.float32)
        self.q_dot = torch.zeros(6, dtype=torch.float32)
        self.prev_a = torch.zeros(6, dtype=torch.float32)

    def reset(self):
        self.q = torch.tensor([0.0, 0.35, 0.75, 0.45, 0.0, 1.20], dtype=torch.float32)
        self.q_dot = torch.zeros(6, dtype=torch.float32)
        self.prev_a = torch.zeros(6, dtype=torch.float32)
        return self.q.clone(), self.q_dot.clone()

    def step(self, action: torch.Tensor):
        a_cmd = torch.clamp(action.to(torch.float32), -1.0, 1.0)
        a_eff = self.prev_a if self.action_delay > 0 else a_cmd
        self.prev_a = a_cmd.clone()

        droop = torch.zeros(6, dtype=torch.float32)
        droop[1] = self.gravity_droop * torch.sin(self.q[1])
        droop[2] = 0.5 * self.gravity_droop * torch.sin(self.q[1] + self.q[2])

        dq = self.gain_scale * self.step_scale * a_eff - self.damping * 0.05 * self.q_dot + droop
        next_q = torch.clamp(self.q + dq, JOINT_LOW, JOINT_HIGH)
        if so101_fk_torch(next_q)[2] < 0.015:
            next_q[1:4] = self.q[1:4]
        self.q_dot = (next_q - self.q) / 0.05
        self.q = next_q
        return self.q.clone(), self.q_dot.clone()


class ProbabilisticDynamicsNet(nn.Module):
    """Gaussian dynamics head predicting joint delta mean and bounded log-variance."""

    def __init__(self, in_dim=18, out_dim=6, hidden=64):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.mean_head = nn.Linear(hidden, out_dim)
        self.logvar_head = nn.Linear(hidden, out_dim)
        self.min_logvar = nn.Parameter(torch.full((out_dim,), -10.0, dtype=torch.float32))
        self.max_logvar = nn.Parameter(torch.full((out_dim,), -2.0, dtype=torch.float32))

    def forward(self, x: torch.Tensor):
        h = self.trunk(x)
        mean = self.mean_head(h)
        raw_lv = self.logvar_head(h)
        logvar = self.max_logvar - nn.functional.softplus(self.max_logvar - raw_lv)
        logvar = self.min_logvar + nn.functional.softplus(logvar - self.min_logvar)
        return mean, logvar


class ProbabilisticEnsembleWorldModel:
    def __init__(self, k_models=3, lr=3e-3, seed=0):
        torch.manual_seed(seed)
        self.models = nn.ModuleList([ProbabilisticDynamicsNet() for _ in range(k_models)])
        self.optimizers = [
            torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
            for m in self.models
        ]

    @staticmethod
    def build_features(q: torch.Tensor, q_dot: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return torch.cat([q, q_dot * 0.05, a], dim=-1).to(torch.float32)

    def fit(self, X: torch.Tensor, Y: torch.Tensor, epochs=50, batch_size=128, seed=0):
        rng = np.random.default_rng(seed)
        n = X.shape[0]
        for model, opt in zip(self.models, self.optimizers):
            boot_idx = torch.tensor(rng.integers(0, n, size=n), dtype=torch.long)
            Xb, Yb = X[boot_idx], Y[boot_idx]
            model.train()
            for _ in range(epochs):
                perm = torch.randperm(n)
                for start in range(0, n, batch_size):
                    idx = perm[start:start + batch_size]
                    mean, logvar = model(Xb[idx])
                    inv_var = torch.exp(-logvar)
                    nll = 0.5 * (inv_var * (Yb[idx] - mean) ** 2 + logvar).mean()
                    bound_reg = 0.01 * (model.max_logvar.sum() - model.min_logvar.sum())
                    loss = nll + bound_reg
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

    @torch.no_grad()
    def predict_stats(self, q: torch.Tensor, q_dot: torch.Tensor, a: torch.Tensor):
        x = self.build_features(q, q_dot, a)
        means, vars_ = [], []
        for m in self.models:
            m.eval()
            mu, lv = m(x)
            means.append(mu)
            vars_.append(torch.exp(lv))
        means = torch.stack(means, dim=0)
        vars_ = torch.stack(vars_, dim=0)
        mean_dq = means.mean(dim=0)
        ep_var = means.var(dim=0, unbiased=False).sum(dim=-1)
        al_var = vars_.mean(dim=0).sum(dim=-1)
        return mean_dq, ep_var, al_var


def collect_torch_dataset(n_episodes=30, horizon=25, randomize=False, seed=42):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for _ in range(n_episodes):
        env = SO101DynamicsEnvTorch(
            gain_scale=rng.uniform(0.75, 1.15) if randomize else 1.0,
            damping=rng.uniform(0.02, 0.20) if randomize else 0.08,
            gravity_droop=rng.uniform(0.0, 0.018) if randomize else 0.0,
            action_delay=int(rng.integers(0, 2)) if randomize else 0,
        )
        q, qd = env.reset()
        for _ in range(horizon):
            a = torch.tensor(rng.uniform(-1.0, 1.0, size=6), dtype=torch.float32)
            nq, nqd = env.step(a)
            xs.append(ProbabilisticEnsembleWorldModel.build_features(q, qd, a))
            ys.append(nq - q)
            q, qd = nq, nqd
    return torch.stack(xs), torch.stack(ys)


@torch.no_grad()
def cem_plan_torch(q0: torch.Tensor, qd0: torch.Tensor, target: torch.Tensor,
                   ensemble: ProbabilisticEnsembleWorldModel,
                   horizon=8, pop=96, elites=16, iters=3, unc_weight=50.0):
    mean = torch.zeros((horizon, 6), dtype=torch.float32)
    std = torch.full((horizon, 6), 0.7, dtype=torch.float32)
    for _ in range(iters):
        noise = torch.randn((pop, horizon, 6), dtype=torch.float32)
        acts = torch.clamp(mean.unsqueeze(0) + std.unsqueeze(0) * noise, -1.0, 1.0)
        q = q0.unsqueeze(0).expand(pop, 6).clone()
        qd = qd0.unsqueeze(0).expand(pop, 6).clone()
        returns = torch.zeros(pop, dtype=torch.float32)
        for h in range(horizon):
            a_h = acts[:, h, :]
            dq_mean, ep_var, _ = ensemble.predict_stats(q, qd, a_h)
            nq = torch.clamp(q + dq_mean, JOINT_LOW, JOINT_HIGH)
            qd = (nq - q) / 0.05
            q = nq
            ee = so101_fk_torch(q)
            z_pen = torch.where(ee[:, 2] < 0.015, 5.0, 0.0)
            dist = torch.linalg.norm(ee - target.unsqueeze(0), dim=-1)
            ctrl_cost = 0.02 * (a_h ** 2).sum(dim=-1)
            returns += -dist - ctrl_cost - unc_weight * ep_var - z_pen
        elite_idx = torch.topk(returns, k=elites).indices
        elite_acts = acts[elite_idx]
        mean = elite_acts.mean(dim=0)
        std = torch.clamp(elite_acts.std(dim=0, unbiased=False), min=0.05)
    _, ep0, al0 = ensemble.predict_stats(q0.unsqueeze(0), qd0.unsqueeze(0), mean[0].unsqueeze(0))
    return mean[0], float(ep0.item()), float(al0.item())


def evaluate_torch(ensemble, target, steps=35):
    real_env = SO101DynamicsEnvTorch(
        gain_scale=0.80, damping=0.16, gravity_droop=0.014, action_delay=1
    )
    q, qd = real_env.reset()
    ep_vars, al_vars = [], []
    for _ in range(steps):
        a, ep_v, al_v = cem_plan_torch(q, qd, target, ensemble)
        ep_vars.append(ep_v)
        al_vars.append(al_v)
        q, qd = real_env.step(a)
    ee = so101_fk_torch(q)
    assert q.dtype == torch.float32 and ee.dtype == torch.float32
    return float(torch.linalg.norm(ee - target).item()), ee, q, float(np.mean(ep_vars)), float(np.mean(al_vars))


if __name__ == "__main__":
    target = torch.tensor([0.24, 0.08, 0.06], dtype=torch.float32)
    X_nom, Y_nom = collect_torch_dataset(randomize=False, seed=1)
    X_dr, Y_dr = collect_torch_dataset(randomize=True, seed=2)

    ens_nom = ProbabilisticEnsembleWorldModel(k_models=3, seed=10)
    ens_nom.fit(X_nom, Y_nom, epochs=50, seed=10)
    err_nom, ee_nom, q_nom, ep_nom, al_nom = evaluate_torch(ens_nom, target)

    ens_dr = ProbabilisticEnsembleWorldModel(k_models=3, seed=20)
    ens_dr.fit(X_dr, Y_dr, epochs=50, seed=20)
    err_dr, ee_dr, q_dr, ep_dr, al_dr = evaluate_torch(ens_dr, target)

    print(f"Nominal PyTorch -> Real Error: {err_nom:.4f} m | EE={np.round(ee_nom.numpy(), 4)} | mean ep_var={ep_nom:.2e}, al_var={al_nom:.2e}")
    print(f"DR PyTorch      -> Real Error: {err_dr:.4f} m | EE={np.round(ee_dr.numpy(), 4)} | mean ep_var={ep_dr:.2e}, al_var={al_dr:.2e}")
    print("Final DR joint angles (rad):", {name: round(float(val), 3) for name, val in zip(JOINT_NAMES, q_dr)})
```

Observed output on CPU (`torch.float32`):
```text
Nominal PyTorch -> Real Error: 0.0096 m | EE=[0.242  0.0782 0.0508] | mean ep_var=1.16e-04, al_var=3.85e-04
DR PyTorch      -> Real Error: 0.0076 m | EE=[0.2441 0.0743 0.0629] | mean ep_var=2.09e-04, al_var=4.45e-03
Final DR joint angles (rad): {'shoulder_pan': 0.295, 'shoulder_lift': 0.541, 'elbow_flex': 1.287, 'wrist_flex': 0.808, 'wrist_roll': -0.041, 'gripper': 1.149}
```
Notice how the **Dynamics-Randomized** probabilistic ensemble captures higher aleatoric spread across randomized physical regimes (`al_var=4.45e-03` vs `3.85e-04`) instead of overfitting nominal dynamics, eliminating the $9.2\text{ mm}$ height droop (`z = 0.0508` $\to$ `0.0629` m) on the mismatched arm.

---

## 4. SO-101 Hardware Safety & Practical Tips

- **Never trust a learned world model alone near boundaries:** Neural or ensemble dynamics models can under-predict downward travel and hallucinate safe tabletop clearance. Always enforce the deterministic Z-floor ($z \ge 0.015\text{ m}$) and joint limits (`JOINT_LOW`/`JOINT_HIGH`) *outside* the planner before writing to the STS3215 serial bus.
- **Clamp deltas & monitor thermal/stall limits:** Cap every planned command to $|\Delta q_i| \le 0.05\text{ rad}$ per $20\text{ Hz}$ step, and abort episodes if any STS3215 reports temperature $> 60^\circ\text{C}$ or sustained load $> 80\%$ of its $30\text{ kg}\cdot\text{cm}$ stall rating (model exploitation often commands aggressive high-torque postures).
- **Respect the 50 ms real-time budget:** At `fps: 20` ($\Delta t = 50\text{ ms}$), heavy decision-time planners (deep MCTS or large CEM populations) can miss deadlines, injecting variable control latency that destabilizes `shoulder_lift`. If planning takes $> 25\text{ ms}$, switch to an amortized **Dreamer** actor or reduce horizon $H$.
- **Include 12V droop & cable drag in randomization:** When running `so101_follower`, slight 12V supply sag under simultaneous `shoulder_lift` + `elbow_flex` motion slows tracking; include randomized gain scaling and 1-step action delay in simulation, and keep a physical 12V kill switch within reach.

---

## 5. Hands-On Exercises

1. **Simulation Lemma Horizon Sensitivity:** Using the Simulation Lemma bound $\frac{\gamma}{(1-\gamma)^2} \epsilon_P$, compute how small the expected $L_1$ dynamics error $\epsilon_P$ must be to guarantee $|V^\pi_M - V^\pi_{\hat{M}}| \le 0.5$ when $\gamma = 0.90$ versus $\gamma = 0.99$ (assuming $R \in [0, 1]$). What does this imply for planning long SO-101 pick-and-place sequences?
   <details><summary>Solution</summary>
   Set $\frac{\gamma}{(1-\gamma)^2} \epsilon_P \le 0.5$:
   <ul>
     <li>For $\gamma = 0.90$: $\frac{0.90}{0.01} \epsilon_P = 90\,\epsilon_P \le 0.5 \implies \epsilon_P \le 0.00556$ ($\approx 0.56\%$).</li>
     <li>For $\gamma = 0.99$: $\frac{0.99}{0.0001} \epsilon_P = 9900\,\epsilon_P \le 0.5 \implies \epsilon_P \le 5.05 \times 10^{-5}$.</li>
   </ul>
   Long effective horizons make open-loop world-model rollouts ultra-sensitive to small errors, motivating short-horizon MPC re-planning (like PlaNet) or frequent real-data refitting.
   </details>

2. **MCTS UCT & Backup Calculation:** At an SO-101 grasp node $s$ with $N(s) = 20$ and $c = 1.4$, compare three actions: $a_1$ (`gripper` close: $N=8, Q=0.60$), $a_2$ (`wrist_roll` align: $N=10, Q=0.65$), and $a_3$ (`elbow_flex` lower: $N=2, Q=0.25$). Which action does UCT pick, and what is its new $Q$ if the rollout yields $G = 0.85$?
   <details><summary>Solution</summary>
   Compute $\ln 20 \approx 2.9957$:
   <ul>
     <li>$\text{UCT}(s, a_1) = 0.60 + 1.4\sqrt{2.9957/8} = 0.60 + 0.857 = 1.457$</li>
     <li>$\text{UCT}(s, a_2) = 0.65 + 1.4\sqrt{2.9957/10} = 0.65 + 0.766 = 1.416$</li>
     <li>$\text{UCT}(s, a_3) = 0.25 + 1.4\sqrt{2.9957/2} = 0.25 + 1.713 = 1.963$</li>
   </ul>
   UCT selects **$a_3$** due to high exploration bonus. After backup with $G = 0.85$: $N(s, a_3) = 3$ and $Q(s, a_3) = 0.25 + \frac{0.85 - 0.25}{3} = 0.45$.
   </details>

3. **Epistemic Uncertainty Penalty in Example 3:** In the Example 3 script, set `unc_weight = 0.0` vs `unc_weight = 5.0` and cut `n_episodes` from `30` down to `5` (sparse data). Observe how the reaching error and trajectory stability change on the mismatched real arm.
   <details><summary>Solution</summary>
   With only 5 training episodes, large parts of $(q, \dot{q}, a)$ space are unvisited. Setting `unc_weight = 0.0` allows CEM to exploit spurious extrapolations of the linear-in-features models, driving joints toward poorly sampled configurations with larger final error. Increasing `unc_weight` steers CEM toward actions where the $K=3$ bootstrap models agree, trading slightly more conservative steps for safer, lower-error convergence.
   </details>

4. **Designing a `gym_hil` $\to$ `so101_follower` Transfer Pipeline:** Suppose a policy trained in `gym_hil` succeeds $95\%$ of the time in MuJoCo, but fails $60\%$ of grasps on your physical SO-101 because the 3D-printed `gripper` jaws flex and USB latency adds $35\text{ ms}$. Propose a two-stage fix using concepts from Section 2.9–2.11 without overwriting general reaching skills.
   <details><summary>Solution</summary>
   <ol>
     <li><strong>Stage 1 (Zero-shot baseline):</strong> Re-train in <code>gym_hil</code> with <strong>Dynamics Randomization</strong> adding random action buffering ($0\text{–}2$ steps at $20\text{ Hz}$ for $0\text{–}100\text{ ms}$ latency) and randomized <code>gripper</code> compliance / contact friction.</li>
     <li><strong>Stage 2 (Targeted adaptation):</strong> Collect 20–30 real episodes on <code>so101_follower</code> and attach a <strong>Progressive Neural Network</strong> target column (freezing the MuJoCo column to prevent catastrophic forgetting) so the real column adapts only the final wrist/gripper grasp timing to physical jaw flex.</li>
   </ol>
   </details>

---

## 6. Key Takeaways

- **Model-Based RL** learns a world model $\hat{M}$ from experience and plans on it to slash real-robot sample complexity and prevent unsafe exploration on the SO-101.
- The **Simulation Lemma** proves that policy value error grows as $\frac{\gamma}{(1-\gamma)^2}$ times the expected $L_1$ transition error along the true policy distribution—motivating iterative model refitting and short-horizon MPC.
- **Dyna-Q** blends real $Q$-updates with background simulated planning, while **Rollout Planning** and **MCTS (UCT)** perform decision-time tree search (scaled to deep latent spaces in **AlphaGo / AlphaGo Zero / MuZero**).
- For camera-based POMDPs, **PlaNet** plans online with CEM in an RSSM latent space, whereas **Dreamer** trains an actor-critic offline in imagination by backpropagating value gradients through differentiable latent dynamics.
- **Dynamics Randomization** and **Progressive Neural Networks** (unlike naive fine-tuning, which risks catastrophic forgetting) bridge the `gym_hil` $\to$ `so101_follower` Reality Gap robustly.

---

[← Previous: Module 11](11-off-policy-dqn.md) · [Course Home](../index.md) · [Next: Module 13 →](13-policy-search.md)
