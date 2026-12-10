[Course Home](../index.md) · [SO-101 Guide](../so101-guide.md) · [← Previous: Module 16](16-imitation-irl.md) · [Next: Prompts & Offloading →](../prompts-and-offloading.md)

# Module 17: Multi-Agent Reinforcement Learning (MARL)

**Source Lecture:** `L17_marl.pdf` · **Signature SO-101 Task:** **Bimanual dual-SO-101 cooperative handover & shared-workspace assembly**.

> **Interactive Lab:** [Launch Notebook (17_marl.ipynb)](../notebooks/17_marl.ipynb ':ignore')

---

## Learning Objectives

By the end of this module, you will be able to:
- Formulate multi-robot coordination (such as dual-arm SO-101 handover) as a **Partially Observable Markov Game (POMG)** across cooperative, competitive, and mixed reward settings, and explain why **partial observability**, **non-stationarity**, and **credit assignment** break single-agent RL.
- Contrast **Independent Learners**, **Joint Centralized Learners**, and **Centralized Training with Decentralized Execution (CTDE)**, and stabilize decentralized replay via **Multi-Agent Importance Sampling** and **Fingerprints**.
- Derive and implement continuous-action **MADDPG**, counterfactual credit-assignment **COMA**, and value-factorization methods (**VDN** and **QMIX** hypernetworks), identifying QMIX's monotonic expressivity limit.
- Explain **LOLA** opponent-learning awareness for shaping co-adapting agents, and scale MARL across growing populations using **Evolutionary Population Curriculum (EPC)** and **Malthusian RL**.
- Evaluate **autocurricula** and emergent multi-agent skills (OpenAI Hide & Seek's six stages, object permanence, and sample-complexity bottlenecks) alongside bimanual **Feetech STS3215** hardware safety constraints.

---

## 1. Why This Matters on the Hugging Face SO-101 Arm

A single **Hugging Face SO-101** (`so101_follower`) excels at tabletop pick-and-place, but many real assembly workflows—passing a USB-C cable from a left-side bin to a right-side soldering jig, holding a housing steady while a second arm inserts a fastener, or handing off an object whose grasp orientation blocks direct placement—require **two (or more) SO-101 arms** sharing a $0.50\text{ m}$ overlapping tabletop workspace.

In a **LeRobot** bimanual cell, each `so101_follower` runs its own 6-DOF chain (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`) over an independent USB-to-Serial bus (`CH340`/`CP2102`) with private wrist-camera views and **Feetech STS3215** telemetry (12-bit encoder position $q_i$, velocity $\dot{q}_i$, normalized load $\tau_{\text{load}}$, temperature $T_{\text{servo}}$). Deploying independent single-agent policies immediately fails:
1. **Mutual non-stationarity:** When Arm A adjusts `shoulder_pan` and `elbow_flex` to reach the mid-air handover point, Arm B's perceived environment dynamics shift continuously.
2. **Credit assignment:** If the object drops during transfer, did Arm A release `gripper` too early, or did Arm B close `gripper` off-axis? A single shared team reward does not say which servo command caused the failure.
3. **Decentralized execution:** At $20\text{–}30\text{ Hz}$ deployment, each arm may have only local camera/encoder observations (or asynchronous serial latency), yet during simulation training in `gym_hil` we *can* access the global joint state $s$.

MARL provides the mathematical frameworks—especially **CTDE** (**MADDPG**, **COMA**, **VDN**, **QMIX**)—to train coordinated bimanual policies offline using global simulator state while executing cleanly on each arm's local observations.

---

## 2. Core Theory & Mathematics

### 2.1 Multi-Agent RL Problem & Settings

Whereas Module 16 recovered policies or rewards from expert demonstrations (BC, DAgger, MaxEnt IRL) for a single agent, real multi-robot cells involve multiple simultaneously acting learners. Multi-agent RL generalizes MDPs to **Partially Observable Markov (or Stochastic) Games (POMGs)** of $N$ agents:
$$\mathcal{G} = \langle N, \mathcal{S}, \{\mathcal{A}_i\}_{i=1}^N, P, \{R_i\}_{i=1}^N, \{\Omega_i\}_{i=1}^N, \{O_i\}_{i=1}^N, \gamma \rangle$$
At step $t$, each agent $i \in \{1, \dots, N\}$ receives a private observation $o_i \sim O_i(\cdot \mid s_t)$ correlated with the true state $s_t \in \mathcal{S}$ and selects an action $a_i \in \mathcal{A}_i$ from $\pi_i(a_i \mid \tau_i)$, where $\tau_i = (o_{i,0}, a_{i,0}, \dots, o_{i,t})$ is its local action-observation history. The environment transitions via $s_{t+1} \sim P(\cdot \mid s_t, \mathbf{a}_t)$ under the **joint action** $\mathbf{a}_t = (a_{1,t}, \dots, a_{N,t})$. When $\Omega_i = \mathcal{S}$ and $O_i$ is the identity, $\mathcal{G}$ reduces to a fully observable **Markov Game**; when all agents share one reward ($R_i = R_{\text{team}}$) under partial observability, it is a **Dec-POMDP**. A canonical cooperative benchmark is PettingZoo's **Pistonball**, where a row of vertically actuated pistons only observes local pixels around adjacent pistons yet must coordinate upward/downward waves to roll a ball across the arena.

| Setting | Reward Structure | Typical Examples |
| :--- | :--- | :--- |
| **Cooperative** | Shared team reward $R_1 = \dots = R_N = R_{\text{team}}$ | Urban/air traffic control, electricity generator scheduling, dual-SO-101 handover |
| **Competitive** | Zero-sum $\sum_{i=1}^N R_i = 0$ (one's gain is another's loss) | Backgammon, Go, StarCraft II 1v1 |
| **Mixed** | General-sum (both cooperative & competitive incentives) | RoboCup soccer, shared-tabletop resource contention |

Three architectural paradigms span decentralization vs. centralization:
- **Independent Learners:** Train and execute each $\pi_i$ independently in a decentralized manner, ignoring other agents; simple, but **over-optimistic** (an agent attributes team success or failure to its own action alone, ignoring co-agent variance) and destabilized by non-stationarity.
- **Joint (Centralized) Learners:** Treat all $N$ arms as a single centralized meta-agent over $\prod_{i=1}^N \mathcal{A}_i$; eliminates non-stationarity, but both observation input width and joint action cardinality scale poorly with $N$—with action space growing **exponentially** as $|\mathcal{A}|^N$.
- **Centralized Training with Decentralized Execution (CTDE):** Bridges both extremes by exploiting global state $s$ and joint actions $\mathbf{a}$ in centralized critics or mixing networks during offline/simulated training, while deploying purely decentralized actors $\pi_i(\tau_i)$ at execution time.

```mermaid
flowchart LR
    S["Global State s (Training Only)"] --> C["Centralized Critic / Mixer Q_tot(s, a)"]
    O1["Arm 1 Local Obs tau_1"] --> A1["Actor / Utility Q_1(tau_1, a_1)"]
    O2["Arm 2 Local Obs tau_2"] --> A2["Actor / Utility Q_2(tau_2, a_2)"]
    A1 -->|"Action a_1"| E["Shared Environment P(s' | s, a_1, a_2)"]
    A2 -->|"Action a_2"| E
    A1 -->|"Gradient / Utility"| C
    A2 -->|"Gradient / Utility"| C
```

### 2.2 Core MARL Challenges

1. **Partial Observability (PO):** Each agent sees only private $o_i \sim O_i(\cdot \mid s_t)$, not full $s_t$, forcing policies to condition on observation-action histories $\tau_i$ (e.g., via recurrent GRUs) rather than instantaneous Markov states.
2. **Non-Stationarity (NS):** From agent $i$'s viewpoint, effective transition dynamics depend on all co-agents' policies:
   $$P_i(s' \mid s, a_i) = \sum_{\mathbf{a}_{-i}} P(s' \mid s, a_i, \mathbf{a}_{-i}) \prod_{j \neq i} \pi_j(a_j \mid \tau_j)$$
   Whenever co-agents $\boldsymbol{\pi}_{-i}$ update, $P_i$ shifts—breaking convergence guarantees of single-agent Q-learning.
3. **Credit Assignment (CA):** Under a single shared reward $R_{\text{team}}(s, \mathbf{a})$, determining which agent's action produced the reward (or caused a failure) is ambiguous.
4. **Resulting Breakdown of Single-Agent RL Assumptions:**
   - **Markov assumption violated ($\text{PO} + \text{NS}$):** $o_i$ alone does not render future states conditionally independent of history.
   - **Experience replay invalidated ($\text{NS}$):** Transitions collected under past policies $\boldsymbol{\pi}_{-i}^{\text{old}}$ reflect obsolete environment dynamics.
   - **High variance exacerbated ($\text{CA}$):** Unattributed team rewards inflate score-function gradient variance.
   - **Sample inefficiency exacerbated ($\text{PO} + \text{NS} + \text{CA}$):** Joint exploration and shifting targets demand orders of magnitude more interactions than single-agent RL.

### 2.3 Learning to Cooperate: Multi-Agent IS & Fingerprints

Surveying cooperative deep MARL (Hernandez-Leal, Kartal, & Taylor, 2019), a foundational question is whether **Independent Q-Learning (IQL)** with Experience Replay can be rescued without full centralization. Foerster et al. (2017) identify that replay transitions $(o_i, a_i, r, o_i')$ become obsolete when co-agents' policies evolve from collection time $t_c$ to replay time $t_r$, and propose two remedies:

1. **Multi-Agent Importance Sampling (IS):** Treat non-stationarity as *off-environment* learning. Store collection-time co-agent action probabilities $\pi_{-i}^{t_c}(\mathbf{a}_{-i} \mid \boldsymbol{\tau}_{-i})$ in the replay buffer and reweight the TD loss at replay time $t_r$:
   $$\mathcal{L}_{\text{IS}}(\theta_i) = \mathbb{E}_{(\tau_i, a_i, r, \tau_i') \sim \mathcal{D}} \left[ \rho_{t_c \to t_r} \left( r + \gamma \max_{a_i'} Q_i(\tau_i', a_i'; \theta_i^-) - Q_i(\tau_i, a_i; \theta_i) \right)^2 \right], \qquad \rho_{t_c \to t_r} = \frac{\prod_{j \neq i} \pi_j^{t_r}(a_j \mid \tau_j)}{\prod_{j \neq i} \pi_j^{t_c}(a_j \mid \tau_j)}$$
   For $k$-step replay traces, $\rho$ multiplies ratios across both all co-agents $j \neq i$ and all $k$ steps. While unbiased in expectation, products of ratios across agents and steps suffer **exponentially high variance** and degenerate toward zero or infinity when policies become near-greedy ($\epsilon \to 0$).
2. **Multi-Agent Fingerprints:** Avoid importance weights altogether by conditioning each $Q$-network on a compact, low-dimensional **fingerprint** $f = (\epsilon, e)$ capturing *where* along co-agent policy evolution the replay transition originated—specifically the exploration rate $\epsilon$ (strongly correlated with co-agent policy quality) and training iteration/epoch $e$:
   $$Q_i(\tau_i, a_i, \epsilon, e) \approx \mathbb{E}\!\left[G_t \mid \tau_i, a_i, \boldsymbol{\pi}_{-i}^{(\epsilon, e)}\right]$$
   Augmenting the replay tuple with $(\epsilon_{t_c}, e_{t_c})$ lets the neural network disambiguate stale vs. current co-agent regimes smoothly without IS variance or storing $\pi_{-i}^{t_c}$.

### 2.4 Multi-Agent DDPG (MADDPG)

For continuous control (such as 6-DOF joint deltas), **MADDPG** (Lowe et al., 2017) extends DDPG to CTDE across cooperative, competitive, and mixed settings. Each agent $i$ maintains:
- An observation space $o_i$ and continuous action space $a_i = \mu_i(o_i; \theta_i)$.
- A decentralized deterministic **actor** $\mu_i(o_i; \theta_i)$ and target actor $\mu_i'(o_i; \theta_i')$ acting solely on local observations.
- A **centralized critic** $Q_i^\mu(\mathbf{x}, a_1, \dots, a_N; \phi_i)$ (and target $Q_i'$) conditioned on the joint state representation $\mathbf{x}$ (e.g., $\mathbf{x} = (o_1, \dots, o_N)$ or global state $s$) and *all* agents' actions. In homogeneous or cooperative teams, Q-networks can also be **shared** across agents.

**Why MADDPG Restores Stationarity:** Conditioning $Q_i^\mu$ on the full joint action $\mathbf{a} = (a_1, \dots, a_N)$ renders the transition dynamics stationary even as every agent updates its policy simultaneously, because for any updated policies $\mu_j' \neq \mu_j$:
$$P(\mathbf{x}' \mid \mathbf{x}, a_1, \dots, a_N, \mu_1, \dots, \mu_N) = P(\mathbf{x}' \mid \mathbf{x}, a_1, \dots, a_N) = P(\mathbf{x}' \mid \mathbf{x}, a_1, \dots, a_N, \mu_1', \dots, \mu_N').$$
Thus Experience Replay storing $(\mathbf{x}, \mathbf{x}', a_1, \dots, a_N, r_1, \dots, r_N)$ remains valid off-policy. Critic $i$ minimizes:
$$\mathcal{L}(\phi_i) = \mathbb{E}_{\mathbf{x}, \mathbf{a}, \mathbf{r}, \mathbf{x}' \sim \mathcal{D}} \left[ \left( Q_i^\mu(\mathbf{x}, a_1, \dots, a_N; \phi_i) - y_i \right)^2 \right], \qquad y_i = r_i + \gamma \, Q_i'\!\left(\mathbf{x}', a_1', \dots, a_N'\right)\Big|_{a_j' = \mu_j'(o_j')}$$
and actor $i$ ascends the deterministic policy gradient:
$$\nabla_{\theta_i} J(\theta_i) = \mathbb{E}_{\mathbf{x}, \mathbf{a} \sim \mathcal{D}} \left[ \nabla_{\theta_i} \mu_i(o_i; \theta_i) \, \nabla_{a_i} Q_i^\mu(\mathbf{x}, a_1, \dots, a_N)\Big|_{a_i = \mu_i(o_i)} \right]$$
followed by Polyak target updates $\theta_i' \leftarrow \tau \theta_i + (1 - \tau)\theta_i'$ and $\phi_i' \leftarrow \tau \phi_i + (1 - \tau)\phi_i'$. When other agents' parameters $\mu_j'$ are unavailable during training, agent $i$ can maintain learned **policy approximations** $\hat{\mu}_{i,j}(o_j)$ fit by behavioral cloning on replay actions; in competitive/mixed games, training against an **ensemble of $K$ sub-policies** prevents overfitting to a single co-agent strategy.

### 2.5 Counterfactual Multi-Agent Policy Gradients (COMA)

**COMA** (Foerster et al., 2018) targets **multi-agent credit assignment** using a single fully centralized critic $Q(s, \mathbf{a})$ paired with decentralized stochastic actors $\pi_i(a_i \mid \tau_i; \theta_i)$. For each agent $i$, COMA computes a **counterfactual baseline** by marginalizing over agent $i$'s own action distribution while holding all other agents' executed actions $\mathbf{a}_{-i}$ fixed:
$$A^i(s, \mathbf{a}) = Q(s, \mathbf{a}) - b^i(s, \mathbf{a}_{-i}), \qquad b^i(s, \mathbf{a}_{-i}) = \sum_{a_i' \in \mathcal{A}_i} \pi_i(a_i' \mid \tau_i) \, Q\!\left(s, (\mathbf{a}_{-i}, a_i')\right)$$
Intuitively, $A^i$ asks: *"how much better was my action $a_i$ than my average action, given what everyone else just did?"*

**Zero-Bias Proof & Global Alignment:** Because $b^i(s, \mathbf{a}_{-i})$ depends only on $(s, \mathbf{a}_{-i})$ and *not* on the sampled action $a_i$, subtracting it introduces **zero bias** into the policy gradient:
$$\mathbb{E}_{s, \mathbf{a} \sim \boldsymbol{\pi}}\!\left[\nabla_{\theta_i} \log \pi_i(a_i \mid \tau_i)\, b^i(s, \mathbf{a}_{-i})\right] = \mathbb{E}_{s, \mathbf{a}_{-i}}\!\left[b^i(s, \mathbf{a}_{-i}) \sum_{a_i \in \mathcal{A}_i} \nabla_{\theta_i} \pi_i(a_i \mid \tau_i)\right] = \mathbb{E}_{s, \mathbf{a}_{-i}}\!\left[b^i(s, \mathbf{a}_{-i}) \nabla_{\theta_i} 1\right] = 0.$$
Consequently, the centralized actor-critic gradient $\nabla_{\theta_i} J = \mathbb{E}[\nabla_{\theta_i}\log \pi_i(a_i \mid \tau_i)\, A^i(s, \mathbf{a})]$ remains an unbiased estimate of the global return gradient, converges to a local optimum of the centralized return, and ensures that any action improving $A^i$ increases expected global reward while slashing variance.

**Single-Pass Critic Representation & Trade-Off:** To compute $b^i$ without $|\mathcal{A}_i|$ separate critic calls, COMA feeds $(s, \mathbf{a}_{-i}, \tau_i, i)$ into the critic and outputs a vector of $Q$-values for **all** $a_i' \in \mathcal{A}_i$ in one forward pass. While COMA eliminates non-stationarity and credit-assignment ambiguity, its centralized critic input $(s, \mathbf{a}_{-i})$ still scales poorly when $N$ or $|\mathcal{A}|$ is large.

### 2.6 Value Decomposition Networks (VDN)

In cooperative value-based MARL, **VDN** (Sunehag et al., 2017) avoids centralized joint-action $\arg\max$ by factorizing the team value function additively into per-agent functions:
$$Q_{\text{tot}}(\boldsymbol{\tau}, \mathbf{a}) = \sum_{i=1}^N Q_i(\tau_i, a_i; \theta_i)$$
Because maximizing a sum of independent terms equals summing their individual maxima, greedy decentralized execution ($\arg\max_{a_i} Q_i$) automatically achieves the joint optimum with linear $O(N)$ scaling. However, additivity forces $\frac{\partial Q_{\text{tot}}}{\partial Q_i} = 1$ everywhere, so VDN ignores the global state $s$ during mixing and cannot model state-dependent coupling between agents.

### 2.7 QMIX: Monotonic Value Function Factorisation

**QMIX** (Rashid et al., 2018) generalizes VDN by observing that decentralized execution only requires **Individual-Global-Max (IGM)** consistency:
$$\arg\max_{\mathbf{a}} Q_{\text{tot}}(\boldsymbol{\tau}, \mathbf{a}) = \begin{pmatrix} \arg\max_{a_1} Q_1(\tau_1, a_1) \\ \vdots \\ \arg\max_{a_N} Q_N(\tau_N, a_N) \end{pmatrix}$$
A sufficient condition for IGM is **monotonicity** of $Q_{\text{tot}}$ with respect to every agent's output:
$$\frac{\partial Q_{\text{tot}}}{\partial Q_i} \ge 0 \qquad \forall i \in \{1, \dots, N\}$$

**Critical Interpretation — Utilities, Not Value Functions:** Unlike IQL or per-agent Bellman backups, the individual outputs $Q_i(\tau_i, a_i)$ in QMIX (and VDN) are **not true value functions**—they do not estimate expected individual discounted returns $\mathbb{E}[\sum_t \gamma^t r_{i,t}]$. Instead, they are **utility functions**: any strictly increasing transformation of $Q_i$ leaves $\arg\max_{a_i} Q_i$ invariant, and only $Q_{\text{tot}}$ is regressed against the team TD target $r + \gamma \max_{\mathbf{a}'} Q_{\text{tot}}^-(\boldsymbol{\tau}', \mathbf{a}')$.

**Hypernetwork Architecture:** Each agent $i$ runs a recurrent DRQN/GRU network outputting $Q_i(\tau_i, a_i)$. These utilities feed into a feed-forward **mixing network** (typically with an **ELU** hidden activation) whose layer weights $W_1(s) = |h_{W_1}(s)| \ge 0$ and $W_2(s) = |h_{W_2}(s)| \ge 0$ are generated by **hypernetworks** conditioned on the global state $s$ followed by an absolute-value activation $|\cdot|$. Biases $b_1(s)$ and the final state-value offset $b_2(s) = V(s)$ (a 2-layer ReLU MLP) remain unconstrained so $Q_{\text{tot}}$ can shift freely with $s$.

- **Properties:** Represents **any monotonic** $Q_{\text{tot}}(s, \mathbf{Q})$—a strictly broader class than VDN's additive decomposition—while keeping decentralized execution $O(N)$ linear in agent count.
- **Limitations (Non-Monotonicity):** Even though QMIX represents any monotonic $Q_{\text{tot}}$, it **cannot** approximate arbitrary non-monotonic joint value functions (unlike COMA). Whenever one agent's optimal action flips sign depending on another agent's simultaneous hidden choice at the same step—such as the **Prisoner's Dilemma** or simultaneous anti-coordination games where $(L, R)$ and $(R, L)$ beat $(L, L)$ and $(R, R)$—no monotonic mixer can satisfy IGM simultaneously for both outcomes (proven numerically in Example 6).

### 2.8 Modeling Other Agents: LOLA

Naive learners optimize $V_1(\theta_1, \theta_2)$ assuming opponent parameters $\theta_2$ are fixed. **Learning with Opponent-Learning Awareness (LOLA)** (Foerster et al., 2017) explicitly anticipates one step of the opponent's learning update $\Delta \theta_2 = \eta \nabla_{\theta_2} V_2(\theta_1, \theta_2)$ via a first-order Taylor expansion:
$$V_1(\theta_1, \theta_2 + \Delta \theta_2) \approx V_1(\theta_1, \theta_2) + (\Delta \theta_2)^\top \nabla_{\theta_2} V_1(\theta_1, \theta_2) = V_1(\theta_1, \theta_2) + \eta \left(\nabla_{\theta_2} V_2(\theta_1, \theta_2)\right)^\top \nabla_{\theta_2} V_1(\theta_1, \theta_2)$$
Differentiating with respect to $\theta_1$ (ignoring the higher-order cross-term $\eta (\nabla_{\theta_1}\nabla_{\theta_2} V_1)\nabla_{\theta_2} V_2$, as established in Foerster et al., 2017) yields the **opponent-shaping** update:
$$\nabla_{\theta_1} V_1^{\text{LOLA}} = \nabla_{\theta_1} V_1(\theta_1, \theta_2) + \eta \left(\nabla_{\theta_1}\nabla_{\theta_2} V_2(\theta_1, \theta_2)\right)^\top \nabla_{\theta_2} V_1(\theta_1, \theta_2)$$
When $\theta_2$ and $V_2$ are not directly observable, LOLA estimates opponent parameters $\hat{\theta}_2$ and gradient terms from rollout samples via **opponent modeling** (e.g., maximum-likelihood policy fitting plus policy-gradient Hessian estimators). In Iterated Prisoner's Dilemma, LOLA discovers cooperative *Tit-for-Tat* shaping where naive learners collapse to mutual defection.

### 2.9 Scalability & Population-Based MARL: EPC & Malthusian RL

Scaling MARL to large $N$ increases both compute and coordination difficulty. Two population-based methods address this:

- **Evolutionary Population Curriculum (EPC)** (Long et al., 2020): **Vanilla Population Curriculum (PC)** trains a small group of $N_0$ agents (e.g., with MADDPG) and repeatedly doubles the population $N_k \to N_{k+1} = 2N_k$ up to target $N^*$. However, not all policies trained at stage $k$ transfer cleanly to $2N_k$ crowding. **EPC** wraps PC inside an evolutionary loop over a population $\mathcal{P}_0 = \{A_1, \dots, A_K\}$ of $N_0$-agent groups: at each stage $i$:
  1. **Mix-and-match (crossover):** Sample pairs/subsets from $\mathcal{P}_i$ to build $C$ offspring groups $\mathcal{O}_i = \{A_1', \dots, A_C'\}$, each containing $2N_i$ agents.
  2. **Mutation:** Train each offspring group $A_c'$ with MADDPG in the $2N_i$-agent environment.
  3. **Selection:** Evaluate fitness (task return) and retain the best $K$ groups from $\mathcal{O}_i$ to form $\mathcal{P}_{i+1}$.
- **Malthusian Reinforcement Learning** (Leibo et al., 2019): Named after Thomas Malthus (1798)—who argued preindustrial income levels drove subsequent population growth—Malthusian RL couples policy optimization with ecological population dynamics. Agents belong to **species** $l \in \{1, \dots, L\}$ (each sharing policy $\pi_l(\cdot; \theta_l)$) distributed across **islands** $i \in \{1, \dots, I\}$ (environment instances) via a categorical distribution over logits $w_l = (w_{l1}, \dots, w_{lI}) \in \mathbb{R}^I$:
  $$\mu_l(i) = \frac{\exp(w_{li})}{\sum_{j=1}^I \exp(w_{lj})}, \qquad \sum_{i=1}^I \mu_l(i) = 1.$$
  At each **ecological time step** $e$: (1) sample $M$ islands from $\mu_l(i)$ per species to form subpopulation $\mathcal{I}_{l,i}^e$ on island $i$; (2) collect one episode per island; (3) update each species policy $\pi_l$ with any RL algorithm; (4) compute individual fitness $F_l = \sum_t r_t$ (sum of rewards obtained by individual $k_l$); and (5) update island logits $w_l$ with an **entropy-regularized** gradient rule so successful species expand without overcommitting to a single island:
  $$\nabla_{w_l} J(w_l) = \mathbb{E}\!\left[F_l \, \nabla_{w_l} \log \mu_l(i)\right] + \alpha_{\text{ent}} \nabla_{w_l} \mathcal{H}(\mu_l), \qquad \mathcal{H}(\mu_l) = -\sum_{i=1}^I \mu_l(i) \log \mu_l(i).$$

### 2.10 Emergent Behaviours & Autocurricula

Rather than treating non-stationarity purely as a bug, **OpenAI Hide & Seek** (Baker et al., 2019) demonstrates that mutual competition and co-adaptation create an **arms race**—an implicit **autocurriculum** analogous to biological evolution. For emergence to continue indefinitely, the challenges posed to each agent by (1) co-agents and (2) the environment must remain within a Goldilocks band: neither trivial nor impossibly difficult relative to the RL optimizer's adaptation capacity.

With **domain randomization**, Hide & Seek agents progressed through **6 emergent behavioral stages**: (1) *Running and chasing*, (2) *Shelter construction*, (3) *Ramp use*, (4) *Ramp defense*, (5) *Box surfing*, and (6) *Box defense* (after which hiders became dominant and emergence stopped; notably, **deterministic** environments stalled at only **4 stages**). Emergent capabilities are evaluated via transfer performance on general **motor skills** (navigation, object manipulation such as lock-and-return or blueprint construction) and **cognitive skills** (**object permanence** and **long-term memory**). Three open challenges remain:
- **Open-endedness:** Designing environments that avoid terminal dominating strategies (deterministic maps plateau early).
- **Evaluation:** Selecting representative downstream test skills and verifying whether transfer learning performance is the right metric.
- **Sample efficiency:** Hide & Seek required $500\text{ million episodes} \times 200\text{ steps} = 100\text{ billion steps}$—far beyond direct physical robot experience without massive simulation pre-training.

---

## 3. Worked SO-101 Examples

### Example 1 — SO-101 Problem Formulation (Dual-Arm Cooperative Handover)

Formulate a **Bimanual Dual-SO-101 Mid-Air Handover** between Arm 1 (`so101_follower_left`, mounted at $y = -0.22\text{ m}$) and Arm 2 (`so101_follower_right`, mounted at $y = +0.22\text{ m}$) as a 2-agent cooperative POMG:

- **Global State $s_t \in \mathcal{S}$:** Joint angles and velocities $(q^{(1)}_t, \dot{q}^{(1)}_t, q^{(2)}_t, \dot{q}^{(2)}_t) \in \mathbb{R}^{24}$ across `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`, plus world-frame object pose $p_{\text{obj}} \in \mathbb{R}^3$ and grasp flags $(g_1, g_2) \in \{0, 1\}^2$.
- **Private Observations $o_{i,t} \in \Omega_i$:** Own joint vector $q^{(i)}_t \in \mathbb{R}^6$, own STS3215 servo loads $\tau_{\text{load}}^{(i)} \in [0, 1000]^6$, wrist-camera relative target vector $\Delta p_i = p_{\text{zone}} - p_{\text{ee}}^{(i)} \in \mathbb{R}^3$, and 1-bit contact/load transfer indicator $c_i \in \{0, 1\}$. Neither arm directly reads the other arm's internal motor bus during decentralized execution.
- **Actions $\mathcal{A}_i$:** Continuous clamped joint position deltas $\Delta q^{(i)}_t \in [-0.05, +0.05]^6\text{ rad}$ at $20\text{ Hz}$ (or discrete joint/gripper primitives for value-factorization methods).
- **Shared Team Reward $R_{\text{team}}(s_t, \mathbf{a}_t)$:**
  $$R_{\text{team}} = -\alpha \left(\|p_{\text{ee}}^{(1)} - p_{\text{zone}}\|_2 + \|p_{\text{ee}}^{(2)} - p_{\text{zone}}\|_2\right) - \beta \|p_{\text{ee}}^{(1)} - p_{\text{ee}}^{(2)}\|_2 + R_{\text{handover}} - P_{\text{drop}} - P_{\text{coll}} - \lambda \sum_{i=1}^2 \|\Delta q^{(i)}\|_2^2$$
  where $R_{\text{handover}} = +8.0$ triggers when $\|p_{\text{ee}}^{(1)} - p_{\text{ee}}^{(2)}\|_2 < 0.06\text{ m}$, Arm 2 closes (`gripper` $< 0.45\text{ rad}$), and Arm 1 releases (`gripper` $> 0.85\text{ rad}$); $P_{\text{drop}} = 3.0$ penalizes premature release; and $P_{\text{coll}} = 5.0$ penalizes tabletop violation ($z < 0.015\text{ m}$) or inter-wrist collision outside the grasp envelope.

### Example 2 — Step-by-Step Numerical Walkthrough (COMA vs. QMIX)

Suppose both SO-101 arms have met at the handover pose ($q^{(1)} = [0.68, 0.62, 0.70, 0.40, 0.00, 0.25]^\top$, $q^{(2)} = [-0.68, 0.62, 0.70, 0.40, 0.00, 1.25]^\top$). Each arm chooses a discrete `gripper` macro-action: Arm 1 selects $a_1 \in \{\text{Hold}, \text{Release}\}$ with $\pi_1(\text{Hold} \mid \tau_1) = 0.4$, $\pi_1(\text{Release} \mid \tau_1) = 0.6$; Arm 2 selects $a_2 \in \{\text{Wait}, \text{Close}\}$. The centralized critic gives:

| $Q(s, a_1, a_2)$ | Arm 2: `Wait` | Arm 2: `Close` |
| :--- | :---: | :---: |
| **Arm 1: `Hold`** | $+2.0$ | $+4.0$ |
| **Arm 1: `Release`** | $-8.0$ (drop!) | $+10.0$ (handover!) |

**1. COMA Counterfactual Advantage for Arm 1:**
- Suppose the joint action executed is $(a_1 = \text{Release}, a_2 = \text{Close})$, yielding $Q(s, \text{Release}, \text{Close}) = +10.0$. Holding Arm 2's action fixed at `Close`, Arm 1's counterfactual baseline is:
  $$b^1(s, \text{Close}) = 0.4 \cdot Q(s, \text{Hold}, \text{Close}) + 0.6 \cdot Q(s, \text{Release}, \text{Close}) = 0.4(4.0) + 0.6(10.0) = 7.6$$
  Thus $A^1(s, \text{Release}, \text{Close}) = 10.0 - 7.6 = +2.4 > 0$, reinforcing `Release` *specifically* because Arm 2 closed.
- Conversely, if Arm 2 mistakenly picked `Wait` while Arm 1 picked `Release`, $b^1(s, \text{Wait}) = 0.4(2.0) + 0.6(-8.0) = -4.0$, giving $A^1(s, \text{Release}, \text{Wait}) = -8.0 - (-4.0) = -4.0 < 0$—correctly blaming `Release` for the drop!

**2. QMIX Monotonic Mixing Pass & Expressivity Check:**
Suppose for state $s$, the hypernetwork outputs positive weights $W_1 = \begin{bmatrix} 0.8 & 0.3 \\ 0.5 & 0.9 \end{bmatrix} \ge 0$, $b_1 = [-0.2, 0.1]^\top$, $W_2 = [0.7, 0.6]^\top \ge 0$, $b_2 = 0.0$, and linear mixing (or ReLU/ELU hidden layer with utilities $Q_1 = 2.0, Q_2 = 3.0$):
$$h = \text{ReLU}(W_1^\top [Q_1, Q_2]^\top + b_1) = \text{ReLU}\!\left(\begin{bmatrix} 0.8(2.0) + 0.5(3.0) - 0.2 \\ 0.3(2.0) + 0.9(3.0) + 0.1 \end{bmatrix}\right) = [2.9, 3.4]^\top$$
$$Q_{\text{tot}} = W_2^\top h + b_2 = 0.7(2.9) + 0.6(3.4) = 2.03 + 2.04 = 4.07, \qquad \frac{\partial Q_{\text{tot}}}{\partial Q_1} = 0.7(0.8) + 0.6(0.3) = +0.74 \ge 0$$
Because $\frac{\partial Q_{\text{tot}}}{\partial Q_i} \ge 0$ everywhere, QMIX **cannot** represent a non-monotonic anti-coordination table like simultaneous handover vs. drop if optimal $a_1$ reverses sign across $a_2$ without conditioning $Q_i$ on observations (e.g., notice in our table above: for `Wait`, `Hold` beats `Release` ($+2 > -8$), whereas for `Close`, `Release` beats `Hold` ($+10 > +4$)! Without observing Arm 2's grasp state in $\tau_1$, a pure monotonic $Q_{\text{tot}}(Q_1, Q_2)$ cannot flip Arm 1's $\arg\max_{a_1} Q_1$ conditioned on Arm 2's simultaneous hidden choice).

### Example 3 — Runnable Python Implementation (Pure-NumPy QMIX on Dual-SO-101 Handover)

Below is a self-contained pure-NumPy implementation of **QMIX** with a hypernetwork `MonotonicMixer` ($\partial Q_{\text{tot}} / \partial Q_i \ge 0$ via $|W|$) solving **bimanual dual-SO-101 cooperative handover** using exact `JOINT_NAMES` and `SO101SimEnv` forward kinematics (`so101-guide.md`). Save as `so101_qmix_handover.py` and run with `python so101_qmix_handover.py`:

```python
import numpy as np

JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
JOINT_LOW = np.array([-1.92, -1.75, -1.69, -1.66, -2.74, 0.00])
JOINT_HIGH = np.array([1.92, 1.75, 1.69, 1.66, 2.74, 1.75])


def so101_fk_world(q: np.ndarray, base_xy: np.ndarray) -> np.ndarray:
    """World-frame (x, y, z) tip pose for an SO-101 mounted at base_xy."""
    pan, lift, elbow, wrist_f, _, _ = q
    t1, t2, t3 = lift, lift + elbow, lift + elbow + wrist_f
    r = 0.116 * np.sin(t1) + 0.135 * np.sin(t2) + 0.134 * np.sin(t3)
    z = 0.115 + 0.116 * np.cos(t1) + 0.135 * np.cos(t2) + 0.134 * np.cos(t3)
    return np.array([base_xy[0] + r * np.cos(pan), base_xy[1] + r * np.sin(pan), z])


class DualSO101QMIXEnv:
    """Dual SO-101 cooperative handover: 6 discrete deltas on [pan, lift, gripper]."""
    DELTAS = np.array([
        [+0.10, 0.0, 0.0], [-0.10, 0.0, 0.0],
        [0.0, +0.10, 0.0], [0.0, -0.10, 0.0],
        [0.0, 0.0, +0.85], [0.0, 0.0, -0.85],  # open / close gripper
    ])

    def __init__(self, max_steps: int = 25, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.bases = [np.array([0.0, -0.22]), np.array([0.0, 0.22])]
        self.zone = np.array([0.22, 0.0, 0.22])

    def reset(self):
        self.q = [np.array([0.45, 0.50, 0.70, 0.40, 0.0, 0.20]),
                  np.array([-0.45, 0.50, 0.70, 0.40, 0.0, 1.25])]
        for i in range(2):
            self.q[i][:2] += self.rng.uniform(-0.08, 0.08, size=2)
        self.steps, self.stage1_done, self.handed_over = 0, False, False
        return self._obs(), self._state()

    def _obs(self):
        p0, p1 = so101_fk_world(self.q[0], self.bases[0]), so101_fk_world(self.q[1], self.bases[1])
        close = float(np.linalg.norm(p0 - p1) < 0.08)
        o0 = np.concatenate([self.q[0][[0, 1, 5]], (self.zone - p0) * 4.0, [close, float(self.q[1][5] < 0.45)]])
        o1 = np.concatenate([self.q[1][[0, 1, 5]], (self.zone - p1) * 4.0, [close, float(self.q[0][5] > 0.85)]])
        return [o0, o1]

    def _state(self):
        p0, p1 = so101_fk_world(self.q[0], self.bases[0]), so101_fk_world(self.q[1], self.bases[1])
        return np.concatenate([self.q[0][[0, 1, 5]], self.q[1][[0, 1, 5]], (p0 - p1) * 4.0])

    def step(self, a0: int, a1: int):
        prev_d = [np.linalg.norm(so101_fk_world(self.q[i], self.bases[i]) - self.zone) for i in range(2)]
        for i, a in enumerate([a0, a1]):
            dq = np.zeros(6)
            dq[[0, 1, 5]] = self.DELTAS[a]
            self.q[i] = np.clip(self.q[i] + dq, JOINT_LOW, JOINT_HIGH)

        p0, p1 = so101_fk_world(self.q[0], self.bases[0]), so101_fk_world(self.q[1], self.bases[1])
        d0, d1 = float(np.linalg.norm(p0 - self.zone)), float(np.linalg.norm(p1 - self.zone))
        close = float(np.linalg.norm(p0 - p1)) < 0.08
        arm1_closed, arm0_open = self.q[1][5] < 0.45, self.q[0][5] > 0.85

        reward = 4.0 * ((prev_d[0] - d0) + (prev_d[1] - d1)) - 0.04
        if arm0_open and not (close and arm1_closed):
            reward -= 0.3
        if close and arm1_closed and not arm0_open and not self.stage1_done:
            self.stage1_done = True
            reward += 2.0
        if self.stage1_done and close and arm1_closed and arm0_open:
            self.handed_over = True
            reward += 6.0

        self.steps += 1
        done = self.handed_over or (self.steps >= self.max_steps)
        return self._obs(), self._state(), reward, done, {"success": self.handed_over}


class QMIXAgent:
    def __init__(self, in_dim: int, hid: int, n_act: int, seed: int):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(1.0 / in_dim), (in_dim, hid))
        self.b1, self.W2, self.b2 = np.zeros(hid), rng.normal(0, 0.05, (hid, n_act)), np.zeros(n_act)

    def forward(self, x: np.ndarray):
        h = np.tanh(x @ self.W1 + self.b1)
        return h @ self.W2 + self.b2, (x, h)

    def step_grad(self, dq: np.ndarray, cache, lr: float):
        x, h = cache
        dz = (dq @ self.W2.T) * (1.0 - h ** 2)
        for p, g in [(self.W2, h.T @ dq), (self.b2, dq.sum(0)), (self.W1, x.T @ dz), (self.b1, dz.sum(0))]:
            p -= lr * np.clip(g / len(x), -2.0, 2.0)

    def copy_from(self, src, tau: float = 0.02):
        for p, sp in [(self.W1, src.W1), (self.b1, src.b1), (self.W2, src.W2), (self.b2, src.b2)]:
            p[:] = (1.0 - tau) * p + tau * sp


class MonotonicMixer:
    """Hypernetwork mixer enforcing dQ_tot/dQ_i >= 0 via |W|."""
    def __init__(self, s_dim: int, n_ag: int = 2, emb: int = 16, seed: int = 99):
        rng = np.random.default_rng(seed)
        self.n_ag, self.emb = n_ag, emb
        self.HW1, self.Hb1 = rng.normal(0, 0.1, (s_dim, n_ag * emb)), np.full(n_ag * emb, 0.1)
        self.HW_b1 = rng.normal(0, 0.1, (s_dim, emb))
        self.HW2, self.Hb2 = rng.normal(0, 0.1, (s_dim, emb)), np.full(emb, 0.1)
        self.HW_b2 = rng.normal(0, 0.1, (s_dim, 1))

    def forward(self, qs: np.ndarray, s: np.ndarray):
        rw1 = s @ self.HW1 + self.Hb1
        W1 = np.abs(rw1).reshape(len(s), self.n_ag, self.emb)
        h = np.tanh(np.einsum("bi,bij->bj", qs, W1) + s @ self.HW_b1)
        rw2 = s @ self.HW2 + self.Hb2
        W2 = np.abs(rw2)
        return np.sum(h * W2, axis=1, keepdims=True) + s @ self.HW_b2, (qs, s, rw1, W1, h, rw2, W2)

    def backward(self, d_qtot: np.ndarray, cache, lr: float):
        qs, s, rw1, W1, h, rw2, W2 = cache
        B = len(s)
        dz = (d_qtot * W2) * (1.0 - h ** 2)
        d_rw2 = (d_qtot * h) * np.sign(rw2)
        d_rw1 = np.einsum("bi,bj->bij", qs, dz).reshape(B, -1) * np.sign(rw1)
        for p, g in [(self.HW2, s.T @ d_rw2), (self.Hb2, d_rw2.sum(0)), (self.HW_b2, s.T @ d_qtot),
                     (self.HW1, s.T @ d_rw1), (self.Hb1, d_rw1.sum(0)), (self.HW_b1, s.T @ dz)]:
            p -= lr * np.clip(g / B, -2.0, 2.0)
        return np.einsum("bj,bij->bi", dz, W1)

    def copy_from(self, src, tau: float = 0.02):
        for k in ["HW1", "Hb1", "HW_b1", "HW2", "Hb2", "HW_b2"]:
            getattr(self, k)[:] = (1.0 - tau) * getattr(self, k) + tau * getattr(src, k)


def train_qmix(episodes: int = 400):
    env = DualSO101QMIXEnv(seed=42)
    agents = [QMIXAgent(8, 32, 6, seed=10 + i) for i in range(2)]
    t_agents = [QMIXAgent(8, 32, 6, seed=10 + i) for i in range(2)]
    mixer, t_mixer = MonotonicMixer(9), MonotonicMixer(9)
    buf, rng, gamma, steps = [], np.random.default_rng(42), 0.95, 0

    for ep in range(episodes):
        obs, state = env.reset()
        eps = max(0.05, 0.70 * (1.0 - ep / (0.65 * episodes)))
        while True:
            acts = [int(rng.integers(0, 6)) if rng.random() < eps else int(np.argmax(agents[i].forward(obs[i][None, :])[0][0])) for i in range(2)]
            n_obs, n_state, r, done, _ = env.step(acts[0], acts[1])
            buf.append((obs, state, acts, r, n_obs, n_state, float(done)))
            if len(buf) > 6000:
                buf.pop(0)
            obs, state, steps = n_obs, n_state, steps + 1

            if len(buf) >= 200 and steps % 2 == 0:
                idx = rng.integers(0, len(buf), size=48)
                b = [buf[k] for k in idx]
                bo = [np.array([x[0][i] for x in b]) for i in range(2)]
                bs, ba0, ba1 = np.array([x[1] for x in b]), np.array([x[2][0] for x in b]), np.array([x[2][1] for x in b])
                br = np.array([x[3] for x in b])[:, None]
                bno = [np.array([x[4][i] for x in b]) for i in range(2)]
                bns, bd = np.array([x[5] for x in b]), np.array([x[6] for x in b])[:, None]

                tq = [np.max(t_agents[i].forward(bno[i])[0], axis=1) for i in range(2)]
                y = br + gamma * (1.0 - bd) * t_mixer.forward(np.stack(tq, 1), bns)[0]
                q_all = [agents[i].forward(bo[i]) for i in range(2)]
                qs = np.stack([q_all[0][0][np.arange(48), ba0], q_all[1][0][np.arange(48), ba1]], 1)
                q_tot, mc = mixer.forward(qs, bs)
                d_qs = mixer.backward(2.0 * (q_tot - y), mc, lr=5e-3)
                for i, ba in enumerate([ba0, ba1]):
                    dq = np.zeros_like(q_all[i][0])
                    dq[np.arange(48), ba] = d_qs[:, i]
                    agents[i].step_grad(dq, q_all[i][1], lr=5e-3)
                    t_agents[i].copy_from(agents[i])
                t_mixer.copy_from(mixer)
            if done:
                break

        if (ep + 1) % 100 == 0:
            ev, wins, rets = DualSO101QMIXEnv(seed=999), 0, []
            for _ in range(20):
                eo, _, er, d = *ev.reset(), 0.0, False
                while not d:
                    ea = [int(np.argmax(agents[i].forward(eo[i][None, :])[0][0])) for i in range(2)]
                    eo, _, r, d, inf = ev.step(ea[0], ea[1])
                    er += r
                wins += int(inf["success"]); rets.append(er)
            print(f"Ep {ep+1:3d} | Eval Return: {np.mean(rets):5.2f} | Handover Success: {5*wins:5.1f}%")


if __name__ == "__main__":
    train_qmix()
```

Observed output from running this exact script:
```text
Ep 100 | Eval Return:  1.44 | Handover Success:   0.0%
Ep 200 | Eval Return:  2.95 | Handover Success:  40.0%
Ep 300 | Eval Return:  8.20 | Handover Success: 100.0%
Ep 400 | Eval Return:  7.51 | Handover Success:  90.0%
```

### Example 4 — Algorithm Comparison & Real-World LeRobot Bimanual Deployment

| Algorithm | Action Space | Credit Assignment / Factorization | Scaling in $N$ | Best SO-101 Multi-Arm Fit |
| :--- | :--- | :--- | :--- | :--- |
| **IQL + Fingerprints** | Discrete | None (individual $Q_i$ + $(\epsilon, e)$) | $O(N)$ | Simple non-overlapping bin sorting |
| **MADDPG** | Continuous | Centralized critic $Q_i(\mathbf{x}, \mathbf{a})$ | Critic $O(N)$ actions | Continuous 6-DOF bimanual insertion & trajectory handover |
| **COMA** | Discrete | Counterfactual baseline $A^i(s, \mathbf{a})$ | Exponential joint critic | Diagnosing exact drop/release credit for 2–3 arms |
| **VDN** | Discrete | Additive $Q_{\text{tot}} = \sum_i Q_i$ | $O(N)$ | Independent pick tasks with shared throughput reward |
| **QMIX** | Discrete | Hypernetwork monotonic mixing | $O(N)$ | Discrete grasp/release macro-skills with state-dependent coupling |

**Recommended LeRobot + `gym_hil` Workflow:** Pre-train decentralized actors in a dual-arm **MuJoCo / `gym_hil`** scene using **MADDPG** (for continuous `shoulder_pan`–`gripper` deltas) or **QMIX** (for discrete grasp primitives) with **domain randomization** over USB bus latency ($0\text{–}50\text{ ms}$) and object mass ($50\text{–}400\text{ g}$). At deployment, run each learned actor locally on its respective `so101_follower` thread (`fps: 20`), sharing only low-bandwidth contact/load triggers over IPC rather than raw joint state—while keeping a hardware safety supervisor outside the policies.

### Example 5 — Worked Numerical Example: Multi-Agent Importance Sampling vs. Fingerprints & LOLA Opponent Shaping at 20 Hz

Consider two `so101_follower` arms operating at $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$) near the mid-air handover pose: Arm 1 at $q^{(1)} = [+0.65, +0.55, +0.72, +0.42, 0.00, +0.30]^\top\text{ rad}$ (`shoulder_pan` through `gripper`, holding a $250\text{ g}$ part with 12V **Feetech STS3215** load $\tau_{\text{load}}^{(1)} = 410/1000$) and Arm 2 at $q^{(2)} = [-0.65, +0.55, +0.72, +0.42, 0.00, +1.25]^\top\text{ rad}$ ($\tau_{\text{load}}^{(2)} = 120/1000$ unloaded).

1. **Multi-Agent Importance Sampling Explosion vs. Fingerprints:**
   Suppose a $3$-step ($0.15\text{ s}$) replay trace for Arm 1 was stored at epoch $e_{t_c} = 50$ when Arm 2 explored with $\epsilon_{t_c} = 0.60$, assigning collection probabilities $\pi_2^{t_c} = [0.25, 0.25, 0.50]$ across those three steps. At replay time $t_r$ ($e_{t_r} = 400$, $\epsilon_{t_r} = 0.10$), Arm 2's updated policy assigns $\pi_2^{t_r} = [0.80, 0.75, 0.90]$. The $3$-step off-environment importance weight is:
   $$\rho_{t_c \to t_r} = \prod_{k=0}^{2} \frac{\pi_2^{t_r}(a_{2,k} \mid \tau_{2,k})}{\pi_2^{t_c}(a_{2,k} \mid \tau_{2,k})} = \frac{0.80}{0.25} \times \frac{0.75}{0.25} \times \frac{0.90}{0.50} = 3.20 \times 3.00 \times 1.80 = 17.28.$$
   If a premature `gripper` release yields TD error $\delta = -1.50$, Importance Sampling amplifies the TD update to $17.28 \times (-1.50) = -25.92$—a $17.28\times$ variance spike even for $N=2$ arms. By contrast, **Fingerprints** keep the TD weight at $1.00$ and pass $f_{t_c} = (\epsilon_{t_c}, e_{t_c}) = (0.60, 50)$ into $Q_1(\tau_1, a_1, \epsilon, e)$, isolating obsolete dynamics without multiplying probability ratios.

2. **LOLA Opponent Shaping for Load-Safe Handover:**
   Let $\theta_1, \theta_2 \in \mathbb{R}$ parameterize Arm 1's `gripper`-release aggressiveness and Arm 2's `gripper`-close aggressiveness over a $20\text{ Hz}$ transfer window, with asymmetric general-sum returns reflecting shared handover reward minus each arm's 12V STS3215 load cost:
   $$V_1(\theta_1, \theta_2) = 4.0\,\theta_1\theta_2 - 1.5\,\theta_1^2 - 0.5\,\theta_2, \qquad V_2(\theta_1, \theta_2) = 4.0\,\theta_1\theta_2 - 2.0\,\theta_2^2 - 0.4\,\theta_1.$$
   At $(\theta_1, \theta_2) = (0.40, 0.30)$ with opponent learning rate $\eta = 0.50$:
   - **Naive learner gradient:** $\nabla_{\theta_1} V_1 = 4.0(0.30) - 3.0(0.40) = 1.20 - 1.20 = 0.00$. A naive learner stalls immediately!
   - **LOLA shaping gradient:** With $\nabla_{\theta_2} V_1 = 4.0(0.40) - 0.5 = +1.10$ and mixed Hessian $\nabla_{\theta_1}\nabla_{\theta_2} V_2 = \frac{\partial}{\partial \theta_1}(4.0\,\theta_1 - 4.0\,\theta_2) = +4.00$:
     $$\nabla_{\theta_1} V_1^{\text{LOLA}} = 0.00 + 0.50 \times (+4.00) \times (+1.10) = +2.20.$$
     LOLA drives $\theta_1$ upward, anticipating Arm 2's response $\Delta \theta_2 = 0.50(4.0(0.40) - 4.0(0.30)) = +0.20$ to synchronize release and closure without an opposing STS3215 stall.

### Example 6 — Worked Numerical Example: MADDPG Critic & Actor Update, Non-Monotonic QMIX Proof & Malthusian Island Allocation

1. **Exact 1-Step MADDPG Centralized Critic & Actor Update ($20\text{ Hz}$):**
   At step $t$, Arm 1 commands $20\text{ Hz}$ joint deltas $a_1 = [+0.04, 0, 0, 0, 0, +0.05]^\top\text{ rad}$ (`shoulder_pan`, `gripper`) and Arm 2 commands $a_2 = [-0.04, 0, 0, 0, 0, -0.05]^\top\text{ rad}$. During contact transfer, Arm 1's 12V STS3215 load reads $\tau_{\text{load}}^{(1)} = 650/1000$, yielding net reward $r_1 = +0.75 - 0.15 = +0.60$. Given $\gamma = 0.95$, current critic estimate $Q_1^\mu(\mathbf{x}, a_1, a_2) = 3.20$, and target critic value $Q_1'(\mathbf{x}', \mu_1'(o_1'), \mu_2'(o_2')) = 3.80$:
   - **Critic target & loss:**
     $$y_1 = 0.60 + 0.95 \times 3.80 = 0.60 + 3.61 = 4.21, \qquad \delta_1 = 4.21 - 3.20 = +1.01, \qquad \mathcal{L}(\phi_1) = \frac{1}{2}(3.20 - 4.21)^2 = 0.51005.$$
   - **Deterministic policy gradient:** If $\nabla_{a_1} Q_1^\mu$ along `[shoulder_pan, gripper]` is $[+2.40, +1.60]^\top$ and the actor Jacobian $\nabla_{\theta_{1,0}} \mu_1(o_1)$ on those two joints is $[+0.25, +0.50]^\top$, then:
     $$\nabla_{\theta_{1,0}} J(\theta_1) = 0.25(2.40) + 0.50(1.60) = 0.60 + 0.80 = +1.40.$$

2. **Exact Arithmetic Proof of QMIX's Non-Monotonicity Limit:**
   Suppose both arms enter the handover zone simultaneously and must pick opposite lateral `shoulder_pan` offsets ($L = -0.05\text{ rad}$ vs. $R = +0.05\text{ rad}$) to avoid a wrist collision that spikes 12V STS3215 load to $\tau_{\text{load}} = 950/1000$ (reward $-4.0$ vs. $+6.0$ for complementary offsets):
   $$Q^*(s, L, L) = -4.0, \qquad Q^*(s, R, R) = -4.0, \qquad Q^*(s, L, R) = +6.0, \qquad Q^*(s, R, L) = +6.0.$$
   Assume *any* monotonic mixer satisfies $\frac{\partial Q_{\text{tot}}}{\partial Q_i} \ge 0$. Without loss of generality, suppose $Q_1(L) \ge Q_1(R)$ and $Q_2(L) \ge Q_2(R)$ (all other inequality signs yield the symmetric contradiction). Monotonicity in $Q_2$ requires:
   $$Q_{\text{tot}}(Q_1(L), Q_2(L)) \ge Q_{\text{tot}}(Q_1(L), Q_2(R)) \implies -4.0 \ge +6.0,$$
   a contradiction! Hence no monotonic QMIX network can represent simultaneous anti-coordination without observation-conditioned symmetry breaking, whereas COMA's joint critic models all four entries directly.

3. **Malthusian RL Entropy-Regularized Island Update:**
   Consider $I = 2$ training islands (`Island 1`: nominal $200\text{ g}$ handover; `Island 2`: domain-randomized $350\text{ g}$ payload + $50\text{ ms}$ USB jitter). Species $l$ holds island logits $w_l = [+0.40, -0.40]^\top$, giving softmax probabilities:
   $$\mu_l(1) = \frac{e^{0.40}}{e^{0.40} + e^{-0.40}} \approx 0.68997, \qquad \mu_l(2) = 1 - \mu_l(1) \approx 0.31003,$$
   with entropy $\mathcal{H}(\mu_l) = -(0.68997\ln 0.68997 + 0.31003\ln 0.31003) \approx 0.61912\text{ nats}$. If an individual sampled onto `Island 2` earns fitness $F_l = +4.50$, then $\nabla_{w_l}(F_l \log \mu_l(2)) = 4.50[-0.68997, +0.68997]^\top = [-3.10489, +3.10489]^\top$, and the entropy gradient is $\nabla_{w_l}\mathcal{H} = [-\mu_l(1)(\ln \mu_l(1) + \mathcal{H}),\, -\mu_l(2)(\ln \mu_l(2) + \mathcal{H})]^\top = [-0.17113, +0.17113]^\top$. With $\alpha_{\text{ent}} = 0.20$ and step size $\eta_w = 0.10$:
   $$w_l^{\text{new}} = \begin{bmatrix} +0.40 \\ -0.40 \end{bmatrix} + 0.10\left(\begin{bmatrix} -3.10489 \\ +3.10489 \end{bmatrix} + 0.20 \begin{bmatrix} -0.17113 \\ +0.17113 \end{bmatrix}\right) = \begin{bmatrix} +0.08609 \\ -0.08609 \end{bmatrix},$$
   lifting `Island 2` sampling probability from $31.00\%$ to $\mu_l^{\text{new}}(2) = 45.71\%$ while entropy regularization prevents collapsing exclusively onto `Island 2`.

### Example 7 — Runnable PyTorch Implementation (Centralized-Critic MADDPG & COMA vs. QMIX Monotonic Mixing on Dual 6-DOF SO-101 Handover)

Save and run this self-contained `torch.float32` script (`so101_pytorch_maddpg_coma_qmix.py`) tailored to all 6 SO-101 joints (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`) at $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$) with simulated 12V Feetech STS3215 load telemetry:
1. **Centralized-Critic MADDPG** learns continuous 6-DOF joint deltas $\Delta q^{(i)} \in [-0.05, +0.05]^5 \times [-0.35, +0.35]\text{ rad}$ using global-state critics $Q_i^\mu(s, a_1, a_2)$ and Polyak target networks.
2. **COMA** trains decentralized stochastic actors against a single-pass counterfactual critic $Q(s, a_{-i}, \cdot)$ with $\text{TD}(\lambda = 0.85)$ targets and counterfactual baseline $b^i(s, a_{-i}) = \sum_{a_i'} \pi_i(a_i' \mid o_i) Q(s, a_{-i}, a_i')$.
3. **QMIX** optimizes a state-conditioned hypernetwork monotonic mixer ($|W_1(s)|, |W_2(s)|$ with ELU hidden layer) and verifies $\partial Q_{\text{tot}} / \partial Q_i \ge 0$ via `torch.autograd.grad`.

```python
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
DT_20HZ = 0.05


def so101_fk_world(q: np.ndarray, base_xy: np.ndarray) -> np.ndarray:
    """World-frame (x, y, z) end-effector pose for 6-DOF SO-101."""
    pan, lift, elbow, wrist_f, _, _ = q
    t1, t2, t3 = lift, lift + elbow, lift + elbow + wrist_f
    r = 0.116 * np.sin(t1) + 0.135 * np.sin(t2) + 0.134 * np.sin(t3)
    z = 0.115 + 0.116 * np.cos(t1) + 0.135 * np.cos(t2) + 0.134 * np.cos(t3)
    return np.array([base_xy[0] + r * np.cos(pan), base_xy[1] + r * np.sin(pan), z], dtype=np.float32)


def sts3215_load(q: np.ndarray, dq: np.ndarray, holding_obj: bool) -> float:
    """Simulated normalized 12V Feetech STS3215 load (0..1000)."""
    grav = 200.0 * abs(np.sin(float(q[1]))) + 130.0 * abs(np.sin(float(q[1] + q[2])))
    dyn = 85.0 * float(np.linalg.norm(dq[:5] / DT_20HZ)) / 2.5
    payload = 160.0 if holding_obj else 0.0
    return float(np.clip(80.0 + grav + dyn + payload, 40.0, 1000.0))


class DualSO101HandoverEnv:
    """Dual 6-DOF SO-101 bimanual handover at 20 Hz (continuous or discrete macro-actions)."""

    DISCRETE_DELTAS = np.array([
        [+0.05,  0.00,  0.00,  0.00, 0.00,  0.00],  # shoulder_pan +
        [-0.05,  0.00,  0.00,  0.00, 0.00,  0.00],  # shoulder_pan -
        [ 0.00, +0.05, -0.02, +0.01, 0.00,  0.00],  # shoulder_lift + (elbow/wrist trim)
        [ 0.00, -0.05, +0.02, -0.01, 0.00,  0.00],  # shoulder_lift - (elbow/wrist trim)
        [ 0.00,  0.00,  0.00,  0.00, 0.00, +0.40],  # gripper open
        [ 0.00,  0.00,  0.00,  0.00, 0.00, -0.40],  # gripper close
    ], dtype=np.float32)

    def __init__(self, max_steps: int = 20, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.max_steps = max_steps
        self.bases = [np.array([0.0, -0.22], dtype=np.float32), np.array([0.0, 0.22], dtype=np.float32)]
        self.zone = np.array([0.23, 0.0, 0.23], dtype=np.float32)

    def reset(self):
        self.q = [
            np.array([0.56, 0.60, 0.70, 0.40, 0.00, 0.25], dtype=np.float32),
            np.array([-0.56, 0.60, 0.70, 0.40, 0.00, 1.15], dtype=np.float32),
        ]
        for i in range(2):
            self.q[i][:2] += self.rng.uniform(-0.04, 0.04, size=2).astype(np.float32)
        self.loads = [
            sts3215_load(self.q[0], np.zeros(6, np.float32), True),
            sts3215_load(self.q[1], np.zeros(6, np.float32), False),
        ]
        self.steps, self.stage1_done, self.handed_over = 0, False, False
        self.peak_load = max(self.loads)
        return self._obs(), self._state()

    def _obs(self):
        p0 = so101_fk_world(self.q[0], self.bases[0])
        p1 = so101_fk_world(self.q[1], self.bases[1])
        close = np.float32(np.linalg.norm(p0 - p1) < 0.085)
        o0 = np.concatenate([self.q[0], (self.zone - p0) * 5.0, [self.loads[0] / 1000.0, close, np.float32(self.q[1][5] < 0.45)]]).astype(np.float32)
        o1 = np.concatenate([self.q[1], (self.zone - p1) * 5.0, [self.loads[1] / 1000.0, close, np.float32(self.q[0][5] > 0.85)]]).astype(np.float32)
        return [o0, o1]

    def _state(self):
        p0 = so101_fk_world(self.q[0], self.bases[0])
        p1 = so101_fk_world(self.q[1], self.bases[1])
        return np.concatenate([
            self.q[0], self.q[1], (p0 - p1) * 5.0,
            [self.loads[0] / 1000.0, self.loads[1] / 1000.0, np.float32(self.stage1_done)],
        ]).astype(np.float32)

    def step_continuous(self, a0: np.ndarray, a1: np.ndarray):
        """Continuous 6-DOF control: a_i in [-1, 1]^6 -> clamped 20 Hz joint deltas."""
        scale = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.35], dtype=np.float32)
        dqs = [
            np.clip(a0, -1.0, 1.0).astype(np.float32) * scale,
            np.clip(a1, -1.0, 1.0).astype(np.float32) * scale,
        ]
        return self._apply_deltas(dqs)

    def step_discrete(self, a0: int, a1: int):
        return self._apply_deltas([self.DISCRETE_DELTAS[a0], self.DISCRETE_DELTAS[a1]])

    def _apply_deltas(self, dqs):
        prev_d = [float(np.linalg.norm(so101_fk_world(self.q[i], self.bases[i]) - self.zone)) for i in range(2)]
        for i in range(2):
            next_q = np.clip(self.q[i] + dqs[i], JOINT_LOW, JOINT_HIGH)
            if so101_fk_world(next_q, self.bases[i])[2] < 0.015:
                next_q[:4] = self.q[i][:4]
            self.q[i] = next_q

        p0 = so101_fk_world(self.q[0], self.bases[0])
        p1 = so101_fk_world(self.q[1], self.bases[1])
        d0, d1 = float(np.linalg.norm(p0 - self.zone)), float(np.linalg.norm(p1 - self.zone))
        close = float(np.linalg.norm(p0 - p1)) < 0.085
        arm1_closed, arm0_open = self.q[1][5] < 0.45, self.q[0][5] > 0.85

        self.loads = [
            sts3215_load(self.q[0], dqs[0], holding_obj=(not arm0_open)),
            sts3215_load(self.q[1], dqs[1], holding_obj=(close and arm1_closed)),
        ]
        if close and arm1_closed and not arm0_open and float(np.linalg.norm(dqs[0][:3] - dqs[1][:3])) > 0.05:
            self.loads[0] = min(1000.0, self.loads[0] + 220.0)
            self.loads[1] = min(1000.0, self.loads[1] + 220.0)
        self.peak_load = max(self.peak_load, max(self.loads))

        reward = 6.0 * ((prev_d[0] - d0) + (prev_d[1] - d1)) - 0.02
        if close and not self.stage1_done:
            reward += 0.40 * float(-dqs[1][5]) - 0.30 * float(dqs[0][5] > 0.05)
        if self.stage1_done:
            reward += 0.50 * float(dqs[0][5])
        if arm0_open and not (close and arm1_closed):
            reward -= 0.25
        if close and arm1_closed and not arm0_open and not self.stage1_done:
            self.stage1_done = True
            reward += 2.0
        if self.stage1_done and close and arm1_closed and arm0_open:
            self.handed_over = True
            reward += 6.0

        self.steps += 1
        done = self.handed_over or (self.steps >= self.max_steps)
        return self._obs(), self._state(), float(reward), done, {"success": self.handed_over, "peak_load": self.peak_load}


# ============================================================
# 1. PyTorch Centralized-Critic MADDPG (Continuous 6-DOF)
# ============================================================
class MADDPGActor(nn.Module):
    def __init__(self, obs_dim: int = 12, act_dim: int = 6):
        super().__init__()
        self.l1, self.l2 = nn.Linear(obs_dim, 64), nn.Linear(64, 64)
        self.out = nn.Linear(64, act_dim)
        nn.init.uniform_(self.out.weight, -3e-3, 3e-3)
        nn.init.zeros_(self.out.bias)

    def forward(self, o: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.out(F.relu(self.l2(F.relu(self.l1(o))))))


class MADDPGCritic(nn.Module):
    def __init__(self, state_dim: int = 18, total_act_dim: int = 12):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(state_dim + total_act_dim, 96), nn.ReLU(), nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, s: torch.Tensor, a_joint: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([s, a_joint], dim=-1))


def run_maddpg(episodes: int = 240):
    torch.manual_seed(7)
    np_rng = np.random.default_rng(7)
    env = DualSO101HandoverEnv(seed=7)
    actors, t_actors = [MADDPGActor() for _ in range(2)], [MADDPGActor() for _ in range(2)]
    critics, t_critics = [MADDPGCritic() for _ in range(2)], [MADDPGCritic() for _ in range(2)]
    for i in range(2):
        t_actors[i].load_state_dict(actors[i].state_dict())
        t_critics[i].load_state_dict(critics[i].state_dict())
    opt_a = [torch.optim.Adam(actors[i].parameters(), lr=1e-3) for i in range(2)]
    opt_c = [torch.optim.Adam(critics[i].parameters(), lr=2e-3) for i in range(2)]
    buf, gamma, tau = [], 0.95, 0.05

    for ep in range(episodes):
        obs, state = env.reset()
        noise = max(0.05, 0.35 * (1.0 - ep / (0.85 * episodes)))
        while True:
            if ep < 20:
                acts = [np_rng.uniform(-1.0, 1.0, size=6).astype(np.float32) for _ in range(2)]
            else:
                with torch.no_grad():
                    acts = [np.clip(actors[i](torch.from_numpy(obs[i]).unsqueeze(0)).squeeze(0).numpy() + np_rng.normal(0.0, noise, size=6), -1.0, 1.0).astype(np.float32) for i in range(2)]
            n_obs, n_state, r, done, _ = env.step_continuous(acts[0], acts[1])
            buf.append((obs, state, acts, np.float32(r), n_obs, n_state, np.float32(done)))
            if len(buf) > 4000:
                buf.pop(0)
            obs, state = n_obs, n_state

            if len(buf) >= 200 and ep >= 20:
                idx = np_rng.integers(0, len(buf), size=64)
                b = [buf[k] for k in idx]
                bo = [torch.tensor(np.array([x[0][i] for x in b]), dtype=torch.float32) for i in range(2)]
                bs = torch.tensor(np.array([x[1] for x in b]), dtype=torch.float32)
                ba = [torch.tensor(np.array([x[2][i] for x in b]), dtype=torch.float32) for i in range(2)]
                br = torch.tensor(np.array([x[3] for x in b]), dtype=torch.float32).unsqueeze(-1)
                bno = [torch.tensor(np.array([x[4][i] for x in b]), dtype=torch.float32) for i in range(2)]
                bns = torch.tensor(np.array([x[5] for x in b]), dtype=torch.float32)
                bd = torch.tensor(np.array([x[6] for x in b]), dtype=torch.float32).unsqueeze(-1)

                with torch.no_grad():
                    na_joint = torch.cat([t_actors[j](bno[j]) for j in range(2)], dim=-1)
                a_joint = torch.cat(ba, dim=-1)

                for i in range(2):
                    with torch.no_grad():
                        y = br + gamma * (1.0 - bd) * t_critics[i](bns, na_joint)
                    loss_c = F.mse_loss(critics[i](bs, a_joint), y)
                    opt_c[i].zero_grad(); loss_c.backward(); nn.utils.clip_grad_norm_(critics[i].parameters(), 1.0); opt_c[i].step()

                    cur_a = [actors[j](bo[j]) if j == i else ba[j].detach() for j in range(2)]
                    loss_a = -critics[i](bs, torch.cat(cur_a, dim=-1)).mean() + 0.005 * (cur_a[i] ** 2).mean()
                    opt_a[i].zero_grad(); loss_a.backward(); nn.utils.clip_grad_norm_(actors[i].parameters(), 1.0); opt_a[i].step()

                    for p, tp in zip(actors[i].parameters(), t_actors[i].parameters()):
                        tp.data.lerp_(p.data, tau)
                    for p, tp in zip(critics[i].parameters(), t_critics[i].parameters()):
                        tp.data.lerp_(p.data, tau)
            if done:
                break

    ev, wins, rets, loads = DualSO101HandoverEnv(seed=101), 0, [], []
    for _ in range(20):
        eo, _, er, d = *ev.reset(), 0.0, False
        while not d:
            with torch.no_grad():
                ea = [actors[i](torch.from_numpy(eo[i]).unsqueeze(0)).squeeze(0).numpy() for i in range(2)]
            eo, _, r, d, inf = ev.step_continuous(ea[0], ea[1])
            er += r
        wins += int(inf["success"]); rets.append(er); loads.append(inf["peak_load"])
    return float(np.mean(rets)), 5.0 * wins, float(np.mean(loads))


# ============================================================
# 2. PyTorch COMA (Single-Pass Counterfactual Critic + TD(lambda))
# ============================================================
class COMAActor(nn.Module):
    def __init__(self, obs_dim: int = 12, n_act: int = 6):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU(), nn.Linear(64, n_act))

    def forward(self, o: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.net(o), dim=-1)


class COMACritic(nn.Module):
    def __init__(self, state_dim: int = 18, n_act: int = 6):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(state_dim + n_act + 2, 96), nn.ReLU(), nn.Linear(96, 64), nn.ReLU(), nn.Linear(64, n_act))

    def forward(self, s: torch.Tensor, other_act_onehot: torch.Tensor, agent_onehot: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([s, other_act_onehot, agent_onehot], dim=-1))


def run_coma(episodes: int = 320):
    torch.manual_seed(11)
    env = DualSO101HandoverEnv(seed=11)
    actors = [COMAActor() for _ in range(2)]
    critic, t_critic = COMACritic(), COMACritic()
    t_critic.load_state_dict(critic.state_dict())
    opt_a = [torch.optim.Adam(actors[i].parameters(), lr=3e-3) for i in range(2)]
    opt_c = torch.optim.Adam(critic.parameters(), lr=5e-3)
    gamma, lam, mean_abs_adv = 0.95, 0.85, 0.0

    for ep in range(episodes):
        obs, state = env.reset()
        traj = []
        eps = max(0.02, 0.25 * (1.0 - ep / (0.8 * episodes)))
        while True:
            with torch.no_grad():
                acts = []
                for i in range(2):
                    p = (1.0 - eps) * actors[i](torch.from_numpy(obs[i]).unsqueeze(0)).squeeze(0) + eps / 6.0
                    acts.append(int(torch.multinomial(p, 1).item()))
            n_obs, n_state, r, done, _ = env.step_discrete(acts[0], acts[1])
            traj.append((obs, state, acts, np.float32(r), n_obs, n_state, np.float32(done)))
            obs, state = n_obs, n_state
            if done:
                break

        T = len(traj)
        bs = torch.tensor(np.array([x[1] for x in traj]), dtype=torch.float32)
        bns = torch.tensor(np.array([x[5] for x in traj]), dtype=torch.float32)
        br = torch.tensor(np.array([x[3] for x in traj]), dtype=torch.float32)
        bd = torch.tensor(np.array([x[6] for x in traj]), dtype=torch.float32)
        ba = [torch.tensor([x[2][i] for x in traj], dtype=torch.long) for i in range(2)]
        bo = [torch.tensor(np.array([x[0][i] for x in traj]), dtype=torch.float32) for i in range(2)]
        bno = [torch.tensor(np.array([x[4][i] for x in traj]), dtype=torch.float32) for i in range(2)]

        for i in range(2):
            ag_id = F.one_hot(torch.full((T,), i, dtype=torch.long), 2).to(torch.float32)
            oth_oh = F.one_hot(ba[1 - i], 6).to(torch.float32)
            with torch.no_grad():
                na_self = actors[i](bno[i]).argmax(dim=-1)
                na_oth = actors[1 - i](bno[1 - i]).argmax(dim=-1)
                nq = t_critic(bns, F.one_hot(na_oth, 6).to(torch.float32), ag_id).gather(1, na_self.unsqueeze(-1)).squeeze(-1)
                g_lam = torch.zeros(T, dtype=torch.float32)
                g = nq[-1] * (1.0 - bd[-1])
                for t in reversed(range(T)):
                    g = br[t] + gamma * ((1.0 - lam) * (nq[t] * (1.0 - bd[t])) + lam * g)
                    g_lam[t] = g
            for _ in range(2):
                loss_c = F.mse_loss(critic(bs, oth_oh, ag_id).gather(1, ba[i].unsqueeze(-1)).squeeze(-1), g_lam)
                opt_c.zero_grad(); loss_c.backward(); opt_c.step()

            with torch.no_grad():
                q_all = critic(bs, oth_oh, ag_id)
            pi_i = actors[i](bo[i])
            baseline = (pi_i * q_all).sum(dim=-1)
            adv = (q_all.gather(1, ba[i].unsqueeze(-1)).squeeze(-1) - baseline).detach()
            mean_abs_adv = 0.9 * mean_abs_adv + 0.1 * float(adv.abs().mean().item())
            logp = torch.log(pi_i.gather(1, ba[i].unsqueeze(-1)).squeeze(-1) + 1e-8)
            ent = -(pi_i * torch.log(pi_i + 1e-8)).sum(dim=-1).mean()
            loss_a = -(logp * adv).mean() - 0.02 * ent
            opt_a[i].zero_grad(); loss_a.backward(); opt_a[i].step()

        for p, tp in zip(critic.parameters(), t_critic.parameters()):
            tp.data.lerp_(p.data, 0.05)

    ev, wins, rets, loads = DualSO101HandoverEnv(seed=101), 0, [], []
    for _ in range(20):
        eo, _, er, d = *ev.reset(), 0.0, False
        while not d:
            with torch.no_grad():
                ea = [int(actors[i](torch.from_numpy(eo[i]).unsqueeze(0)).argmax(dim=-1).item()) for i in range(2)]
            eo, _, r, d, inf = ev.step_discrete(ea[0], ea[1])
            er += r
        wins += int(inf["success"]); rets.append(er); loads.append(inf["peak_load"])
    return float(np.mean(rets)), 5.0 * wins, float(np.mean(loads)), mean_abs_adv


# ============================================================
# 3. PyTorch QMIX (Hypernetwork Monotonic Mixer + Autograd Check)
# ============================================================
class QMIXNet(nn.Module):
    def __init__(self, obs_dim: int = 12, n_act: int = 6):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU(), nn.Linear(64, n_act))

    def forward(self, o: torch.Tensor) -> torch.Tensor:
        return self.net(o)


class QMIXHyperMixer(nn.Module):
    def __init__(self, state_dim: int = 18, n_agents: int = 2, embed_dim: int = 16):
        super().__init__()
        self.n_agents, self.embed_dim = n_agents, embed_dim
        self.hw1, self.hb1 = nn.Linear(state_dim, n_agents * embed_dim), nn.Linear(state_dim, embed_dim)
        self.hw2 = nn.Linear(state_dim, embed_dim)
        self.hb2 = nn.Sequential(nn.Linear(state_dim, embed_dim), nn.ReLU(), nn.Linear(embed_dim, 1))

    def forward(self, qs: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        w1 = torch.abs(self.hw1(s)).view(-1, self.n_agents, self.embed_dim)
        h = F.elu(torch.bmm(qs.unsqueeze(1), w1) + self.hb1(s).unsqueeze(1))
        w2 = torch.abs(self.hw2(s)).unsqueeze(-1)
        return torch.bmm(h, w2).squeeze(-1) + self.hb2(s)


def run_qmix(episodes: int = 180):
    torch.manual_seed(17)
    np_rng = np.random.default_rng(17)
    env = DualSO101HandoverEnv(seed=17)
    agents, t_agents = [QMIXNet() for _ in range(2)], [QMIXNet() for _ in range(2)]
    mixer, t_mixer = QMIXHyperMixer(), QMIXHyperMixer()
    for i in range(2):
        t_agents[i].load_state_dict(agents[i].state_dict())
    t_mixer.load_state_dict(mixer.state_dict())
    opt = torch.optim.Adam(list(agents[0].parameters()) + list(agents[1].parameters()) + list(mixer.parameters()), lr=3e-3)
    buf, gamma, steps = [], 0.95, 0

    for ep in range(episodes):
        obs, state = env.reset()
        eps = max(0.05, 0.75 * (1.0 - ep / (0.65 * episodes)))
        while True:
            with torch.no_grad():
                acts = [int(np_rng.integers(0, 6)) if np_rng.random() < eps else int(agents[i](torch.from_numpy(obs[i]).unsqueeze(0)).argmax(dim=-1).item()) for i in range(2)]
            n_obs, n_state, r, done, _ = env.step_discrete(acts[0], acts[1])
            buf.append((obs, state, acts, np.float32(r), n_obs, n_state, np.float32(done)))
            if len(buf) > 4000:
                buf.pop(0)
            obs, state, steps = n_obs, n_state, steps + 1

            if len(buf) >= 128 and steps % 2 == 0:
                idx = np_rng.integers(0, len(buf), size=64)
                b = [buf[k] for k in idx]
                bo = [torch.tensor(np.array([x[0][i] for x in b]), dtype=torch.float32) for i in range(2)]
                bs = torch.tensor(np.array([x[1] for x in b]), dtype=torch.float32)
                ba = [torch.tensor([x[2][i] for x in b], dtype=torch.long) for i in range(2)]
                br = torch.tensor(np.array([x[3] for x in b]), dtype=torch.float32).unsqueeze(-1)
                bno = [torch.tensor(np.array([x[4][i] for x in b]), dtype=torch.float32) for i in range(2)]
                bns = torch.tensor(np.array([x[5] for x in b]), dtype=torch.float32)
                bd = torch.tensor(np.array([x[6] for x in b]), dtype=torch.float32).unsqueeze(-1)

                with torch.no_grad():
                    tqs = torch.stack([t_agents[i](bno[i]).max(dim=-1).values for i in range(2)], dim=-1)
                    y = br + gamma * (1.0 - bd) * t_mixer(tqs, bns)
                qs = torch.stack([agents[i](bo[i]).gather(1, ba[i].unsqueeze(-1)).squeeze(-1) for i in range(2)], dim=-1)
                loss = F.mse_loss(mixer(qs, bs), y)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(mixer.parameters(), 2.0); opt.step()

                for i in range(2):
                    for p, tp in zip(agents[i].parameters(), t_agents[i].parameters()):
                        tp.data.lerp_(p.data, 0.03)
                for p, tp in zip(mixer.parameters(), t_mixer.parameters()):
                    tp.data.lerp_(p.data, 0.03)
            if done:
                break

    s_test = torch.zeros((1, 18), dtype=torch.float32)
    q_test = torch.tensor([[1.0, 1.0]], dtype=torch.float32, requires_grad=True)
    grads = torch.autograd.grad(mixer(q_test, s_test).sum(), q_test)[0].squeeze(0).detach().numpy()

    ev, wins, rets, loads = DualSO101HandoverEnv(seed=101), 0, [], []
    for _ in range(20):
        eo, _, er, d = *ev.reset(), 0.0, False
        while not d:
            with torch.no_grad():
                ea = [int(agents[i](torch.from_numpy(eo[i]).unsqueeze(0)).argmax(dim=-1).item()) for i in range(2)]
            eo, _, r, d, inf = ev.step_discrete(ea[0], ea[1])
            er += r
        wins += int(inf["success"]); rets.append(er); loads.append(inf["peak_load"])
    return float(np.mean(rets)), 5.0 * wins, float(np.mean(loads)), grads


if __name__ == "__main__":
    t0 = time.time()
    m_ret, m_win, m_load = run_maddpg()
    c_ret, c_win, c_load, c_adv = run_coma()
    q_ret, q_win, q_load, q_grads = run_qmix()
    print(f"[MADDPG - Continuous 6-DOF] Eval Return: {m_ret:6.2f} | Success: {m_win:5.1f}% | Mean Peak STS3215 Load: {m_load:5.1f}/1000")
    print(f"[COMA   - Counterfactual  ] Eval Return: {c_ret:6.2f} | Success: {c_win:5.1f}% | Mean Peak STS3215 Load: {c_load:5.1f}/1000 | Mean |A^i|: {c_adv:.3f}")
    print(f"[QMIX   - Monotonic Mixer ] Eval Return: {q_ret:6.2f} | Success: {q_win:5.1f}% | Mean Peak STS3215 Load: {q_load:5.1f}/1000 | dQ_tot/dQ: [{q_grads[0]:.3f}, {q_grads[1]:.3f}]")
    print(f"Elapsed: {time.time() - t0:.2f}s")
```

Observed output from running this exact script (`torch 2.15.0+cpu`):
```text
[MADDPG - Continuous 6-DOF] Eval Return:   8.75 | Success: 100.0% | Mean Peak STS3215 Load: 788.8/1000
[COMA   - Counterfactual  ] Eval Return:   8.79 | Success: 100.0% | Mean Peak STS3215 Load: 732.3/1000 | Mean |A^i|: 0.047
[QMIX   - Monotonic Mixer ] Eval Return:   8.90 | Success: 100.0% | Mean Peak STS3215 Load: 736.0/1000 | dQ_tot/dQ: [0.229, 0.236]
Elapsed: 23.63s
```

---

## 4. SO-101 Hardware Safety & Practical Tips

- **Inter-arm collision envelopes & Z-floor:** Non-stationary exploration during early MARL updates can drive both `so101_follower` arms into the same tabletop volume simultaneously. Enforce a deterministic collision filter outside all learned actors that clamps $z \ge 0.015\text{ m}$ and maintains minimum wrist-link clearance unless both grippers are in the aligned handover corridor.
- **Avoid dual-stall tug-of-war on STS3215 servos:** During cooperative grasp transfer, if Arm 2 closes `gripper` before Arm 1 releases while either arm drifts in `shoulder_pan` or `shoulder_lift`, opposing torques spike Feetech STS3215 load ($\tau_{\text{load}} > 800$). Monitor both buses at $20\text{ Hz}$ and trigger immediate torque-release if differential load spikes or $T_{\text{servo}} > 60^\circ\text{C}$.
- **Clamp deltas & use 12V dual-rail E-stop:** Limit all continuous MARL policy outputs to $|\Delta q_i| \le 0.05\text{ rad}$ per step and wire both 12V follower power supplies through a single physical kill switch—decentralized actors can fail asymmetrically when one USB-serial link lags.
- **Pre-train in simulation, never raw autocurricula on hardware:** OpenAI Hide & Seek required $10^{11}$ environment steps; even 2-arm QMIX/MADDPG needs thousands of episodes. Always pre-train in `SO101SimEnv` or `gym_hil` before executing on physical PLA/PETG linkages.

---

## 5. Hands-On Exercises

1. **Multi-Agent Non-Stationarity & Importance Sampling Variance:** Consider $N=3$ independent SO-101 sorting arms whose exploration policies change from $\pi_j^{t_c}(a_j) = 0.25$ at storage time to $\pi_j^{t_r}(a_j) = 0.75$ at replay time for each co-agent $j \neq i$. Compute the multi-agent importance ratio $\rho_{t_c \to t_r}$ for agent 1, and explain why Fingerprints replace this ratio in practice.
   <details><summary>Solution</summary>
   There are $N - 1 = 2$ co-agents ($j \in \{2, 3\}$), so:
   $$\rho_{t_c \to t_r} = \frac{0.75}{0.25} \times \frac{0.75}{0.25} = 3 \times 3 = 9.0$$
   Across longer trajectories or larger $N$, multiplying ratios across agents causes $\rho$ to explode exponentially, creating extreme TD gradient variance. Conditioning $Q_i(\tau_i, a_i, \epsilon, e)$ on the compact fingerprint $(\epsilon, e)$ lets the network distinguish old vs. current co-agent regimes without multiplying probability ratios.
   </details>

2. **COMA Counterfactual Baseline Calculation:** Using Example 2's table, assume Arm 1 switches to $\pi_1(\text{Hold}) = 0.2$, $\pi_1(\text{Release}) = 0.8$, while Arm 2 executes $a_2 = \text{Close}$. Compute the new counterfactual baseline $b^1(s, \text{Close})$ and both advantages $A^1(s, \text{Hold}, \text{Close})$ and $A^1(s, \text{Release}, \text{Close})$. Verify that $\mathbb{E}_{a_1 \sim \pi_1}[A^1(s, a_1, \text{Close})] = 0$.
   <details><summary>Solution</summary>
   Baseline: $b^1(s, \text{Close}) = 0.2(4.0) + 0.8(10.0) = 0.8 + 8.0 = 8.8$.
   <ul>
     <li>$A^1(s, \text{Hold}, \text{Close}) = 4.0 - 8.8 = -4.8$</li>
     <li>$A^1(s, \text{Release}, \text{Close}) = 10.0 - 8.8 = +1.2$</li>
   </ul>
   Expected advantage: $0.2(-4.8) + 0.8(1.2) = -0.96 + 0.96 = 0$, confirming the baseline adds zero expectation bias.
   </details>

3. **QMIX vs. VDN Expressivity in Example 3:** In `so101_qmix_handover.py`, replace `MonotonicMixer` with a VDN sum $Q_{\text{tot}} = Q_1 + Q_2$ (no hypernetwork state conditioning) and run 400 episodes. Why does state-conditioned hypernetwork mixing outperform or adapt differently from pure VDN during the transition from approach to handover?
   <details><summary>Solution</summary>
   In VDN, $Q_{\text{tot}} = Q_1 + Q_2$ forces fixed unit weights ($\partial Q_{\text{tot}}/\partial Q_i = 1$) regardless of global state $s$. When the two SO-101 grippers are far apart, Arm 1's `gripper` utility should be weighted lightly relative to approach; once `p0 - p1` enters the $< 0.08\text{ m}$ handover envelope, QMIX's state-conditioned hypernetwork weights $W_1(s), W_2(s)$ can dynamically re-weight each arm's contribution to $Q_{\text{tot}}$ while preserving IGM monotonicity.
   </details>

4. **Scaling Bimanual Cells with EPC & Malthusian RL:** Suppose you scale from $N_0 = 2$ SO-101 arms on one bench to $N^* = 8$ arms sharing a multi-station assembly table. Contrast how **EPC** and **Malthusian RL** structure training, and identify which Hide & Seek finding warns against training in a single fixed deterministic layout.
   <details><summary>Solution</summary>
   <strong>EPC</strong> trains a population of $2$-arm groups with MADDPG, uses mix-and-match crossover to form $4$-arm then $8$-arm groups, mutates via MADDPG training, and keeps only the top-$K$ transferring groups—pruning policies that fail when workspace crowding doubles. <strong>Malthusian RL</strong> places species $\pi_l$ onto islands (different assembly cell layouts) via entropy-regularized $\mu_l(i)$ so successful species expand across diverse tasks without collapsing onto one island. Finally, <strong>Hide &amp; Seek</strong> showed deterministic environments plateaued early (4 stages vs. 6 with domain randomization), warning that a fixed table layout breeds brittle policies that overfit to static geometry.
   </details>

---

## 6. Key Takeaways

- **POMGs & Non-Stationarity:** Multi-robot coordination introduces partial observability, non-stationary co-agent dynamics (breaking Experience Replay), and team credit-assignment variance.
- **CTDE Is the Practical Sweet Spot:** Training with global state $s$ while executing on local observations $\tau_i$ avoids exponential $O(|\mathcal{A}|^N)$ deployment costs; **Fingerprints** $(\epsilon, e)$ stabilize IQL replay without high-variance multi-agent IS ratios.
- **MADDPG, COMA, VDN, and QMIX:** **MADDPG** solves continuous control with centralized critics; **COMA** solves credit assignment via counterfactual baselines; **VDN** and **QMIX** achieve $O(N)$ decentralized execution via additive and state-conditioned monotonic ($\partial Q_{\text{tot}}/\partial Q_i \ge 0$) utility factorization, though QMIX cannot express non-monotonic simultaneous games.
- **Opponent Shaping, Populations & Autocurricula:** **LOLA** differentiates through opponent learning updates to foster cooperation; **EPC** and **Malthusian RL** scale across growing populations and environments; and **autocurricula** turn co-adaptation into emergent skill discovery—at extreme sample cost ($10^{11}$ steps), making `gym_hil` simulation and strict STS3215 safety guards essential for physical SO-101 deployment.

---

[← Previous: Module 16](16-imitation-irl.md) · [Course Home](../index.md) · [Next: Prompts & Offloading →](../prompts-and-offloading.md)
