# SO-101 Reinforcement Learning 50-Question Self-Assessment

[← Back to Course Home](index.md) · [SO-101 Guide](so101-guide.md) · [Proofs Companion](proofs-companion.md) · [Extra Numerical Problems](extra-numerical-problems.md)

Test your mastery across all **17 modules** (`Q1`–`Q50`, mixing conceptual multiple-choice and quick SO-101 numerical calculations). Click **Answer & Explanation** below each question to check your work and jump directly to the relevant module.

---

## Unit 1 — Exploration & Bandits (Modules 01–02)

**Q1.** On the SO-101 `gripper`, why does the naive **Greedy** bandit (try each preset once, then commit) often fail permanently?
- A) It requires knowing the horizon $T$ in advance
- B) A single noisy reward sample can misrank the best preset forever
- C) It cannot handle discrete actions
- D) Its regret grows as $O(\sqrt{KT\ln T})$
<details><summary>Answer & Explanation</summary><b>B.</b> A single unlucky `0` on the optimal preset or lucky `1` on a suboptimal preset locks greedy into linear $O(T)$ regret. Review: [Module 01](modules/01-bandits-regret.md).</details>

**Q2.** *(Calculation)* At $t = 10$ ($\ln 10 \approx 2.303$), Preset A has $\hat{\mu}_A = 0.60, N_A = 4$ and Preset B has $\hat{\mu}_B = 0.75, N_B = 8$. Using UCB1 ($\hat{\mu}_k + \sqrt{\frac{2\ln t}{N_k}}$), which preset is chosen?
- A) Preset A ($\approx 1.673$)
- B) Preset B ($\approx 1.509$)
- C) Tie
- D) Cannot be determined without $\gamma$
<details><summary>Answer & Explanation</summary><b>A.</b> $\mathrm{UCB}_A = 0.60 + \sqrt{4.606/4} \approx 1.673 > \mathrm{UCB}_B = 0.75 + \sqrt{4.606/8} \approx 1.509$. Review: [Module 01](modules/01-bandits-regret.md).</details>

**Q3.** What is the asymptotic expected regret scaling of UCB1 over $K$ arms and horizon $T$?
- A) $O(T)$
- B) $O(T^{2/3})$
- C) $O(\sqrt{KT\ln T})$
- D) $O(K^2 \ln T)$
<details><summary>Answer & Explanation</summary><b>C.</b> Hoeffding confidence intervals + optimism + Cauchy–Schwarz yield $O(\sqrt{KT\ln T})$ problem-independent regret. Review: [Module 01](modules/01-bandits-regret.md).</details>

**Q4.** How does a **Contextual Bandit** differ from a full MDP when choosing `wrist_roll` from a camera image?
- A) Contextual bandits have no reward function
- B) Actions in contextual bandits do not affect the next context $x_{t+1}$
- C) Contextual bandits require continuous actions
- D) Contextual bandits always use $\gamma = 1$
<details><summary>Answer & Explanation</summary><b>B.</b> Contexts $x_t$ are drawn independently of prior actions; there are no state transitions $P(s'\mid s,a)$. Review: [Module 02](modules/02-contextual-bayesian-bandits.md).</details>

**Q5.** *(Calculation)* A Gaussian arm has prior $\mathcal{N}(0.0, 1.0)$ ($\tau_0 = 1$) and observation noise $\sigma^2 = 0.25$ ($\tau = 4$). After observing $r_1 = 0.5$, what is the posterior mean $\mu_1$?
- A) $0.10$
- B) $0.25$
- C) $0.40$
- D) $0.50$
<details><summary>Answer & Explanation</summary><b>C.</b> $\mu_1 = \frac{1(0) + 4(0.5)}{1 + 4} = \frac{2.0}{5} = 0.40$. Review: [Module 02](modules/02-contextual-bayesian-bandits.md).</details>

**Q6.** Which mechanism defines **Thompson Sampling**?
- A) Pick $\arg\max_k (\hat{\mu}_k + c\sigma_k)$
- B) Sample $\tilde{\mu}_k$ from each arm's posterior and pick $\arg\max_k \tilde{\mu}_k$
- C) Sample a random arm with probability $\epsilon$
- D) Pull every arm $N$ times then commit
<details><summary>Answer & Explanation</summary><b>B.</b> Thompson Sampling performs probability matching by sampling from each posterior and acting greedily on the sample. Review: [Module 02](modules/02-contextual-bayesian-bandits.md).</details>

---

## Unit 2 — MDPs, Dynamic Programming & Control (Modules 03–06)

**Q7.** Which statement formalizes the **Markov Assumption** for SO-101 state $s_t = (q_t, \dot{q}_t)$?
- A) $P(s_{t+1} \mid s_t, a_t) = P(s_{t+1} \mid s_0, a_0, \dots, s_t, a_t)$
- B) $r(s_t, a_t)$ is always deterministic
- C) $\pi(a_t \mid s_t)$ must be deterministic
- D) $\gamma$ must equal $0.99$
<details><summary>Answer & Explanation</summary><b>A.</b> The future state depends only on the current state and action, not the earlier history. Review: [Module 03](modules/03-mdps.md).</details>

**Q8.** *(Calculation)* If rewards are bounded in $[0, 1]$ and $\gamma = 0.95$, what is the maximum possible value $V^\pi(s)$?
- A) $10$
- B) $20$
- C) $50$
- D) $100$
<details><summary>Answer & Explanation</summary><b>B.</b> $\sum_{t=0}^\infty 0.95^t = \frac{1}{1 - 0.95} = 20$. Review: [Module 03](modules/03-mdps.md).</details>

**Q9.** Which equation defines the **Bellman Optimality** equation for $Q^\star(s,a)$?
- A) $Q^\star(s,a) = r(s,a) + \gamma \mathbb{E}_{s'}[\sum_{a'} \pi(a'|s') Q^\star(s',a')]$
- B) $Q^\star(s,a) = r(s,a) + \gamma \mathbb{E}_{s'}[\max_{a'} Q^\star(s',a')]$
- C) $Q^\star(s,a) = \max_s V^\star(s)$
- D) $Q^\star(s,a) = r(s,a) - V^\star(s)$
<details><summary>Answer & Explanation</summary><b>B.</b> Optimality replaces policy expectation at $s'$ with $\max_{a'}$. Review: [Module 03](modules/03-mdps.md).</details>

**Q10.** Why is the Bellman Optimality operator $\mathcal{B}$ guaranteed to converge to a unique fixed point $V^\star$?
- A) It is a linear operator
- B) It is a $\gamma$-contraction in $\|\cdot\|_\infty$ on a complete metric space
- C) It uses gradient descent
- D) It only works for deterministic MDPs
<details><summary>Answer & Explanation</summary><b>B.</b> By Banach's Fixed-Point Theorem, any $\gamma$-contraction ($0 \le \gamma < 1$) on complete $(\mathbb{R}^{|\mathcal{S}|}, \|\cdot\|_\infty)$ has a unique fixed point. Review: [Module 04](modules/04-value-iteration.md).</details>

**Q11.** What is the per-sweep time complexity of tabular Value Iteration?
- A) $O(|\mathcal{S}|)$
- B) $O(|\mathcal{S}||\mathcal{A}|)$
- C) $O(|\mathcal{S}|^2 |\mathcal{A}|)$
- D) $O(|\mathcal{S}|^3)$
<details><summary>Answer & Explanation</summary><b>C.</b> Evaluating the sum over $s' \in \mathcal{S}$ for all $(s,a)$ pairs takes $O(|\mathcal{S}|^2 |\mathcal{A}|)$ per sweep. Review: [Module 04](modules/04-value-iteration.md).</details>

**Q12.** *(Calculation)* In Value Iteration with $\gamma = 0.8$, if $\|V_1 - V_0\|_\infty = 5.0$, what is the tightest upper bound on $\|V_2 - V_1\|_\infty$?
- A) $5.0$
- B) $4.0$
- C) $3.2$
- D) $1.0$
<details><summary>Answer & Explanation</summary><b>B.</b> $\|V_2 - V_1\|_\infty = \|\mathcal{B}V_1 - \mathcal{B}V_0\|_\infty \le \gamma \|V_1 - V_0\|_\infty = 0.8 \times 5.0 = 4.0$. Review: [Module 04](modules/04-value-iteration.md).</details>

**Q13.** According to the **Performance Difference Lemma**, $V^{\pi'}(s_0) - V^\pi(s_0)$ equals:
- A) $\mathbb{E}_{s \sim d^\pi}[A^{\pi'}(s,a)]$
- B) $\frac{1}{1-\gamma} \mathbb{E}_{s \sim d^{\pi'}_{s_0}, a \sim \pi'}[A^\pi(s,a)]$
- C) $\max_s |V^{\pi'}(s) - V^\pi(s)|$
- D) $Q^\pi(s_0, a_0) - V^\pi(s_0)$
<details><summary>Answer & Explanation</summary><b>B.</b> It averages the *old* policy's advantage $A^\pi$ under the *new* policy's state occupancy $d^{\pi'}$. Review: [Module 05](modules/05-policy-iteration.md).</details>

**Q14.** Why does Policy Iteration converge in a finite number of steps on finite MDPs?
- A) Each greedy improvement strictly improves $V^\pi$ until optimality, and there are finitely many deterministic policies ($|\mathcal{A}|^{|\mathcal{S}|}$)
- B) $\gamma$ shrinks to zero
- C) It solves a single quadratic program
- D) It uses eligibility traces
<details><summary>Answer & Explanation</summary><b>A.</b> Monotonic improvement prevents cycling among the finite set of deterministic policies. Review: [Module 05](modules/05-policy-iteration.md).</details>

**Q15.** In the **Dual Linear Program** for an MDP, the decision variables $d(s,a) \ge 0$ represent:
- A) State-value estimates $V(s)$
- B) Discounted state-action occupancy measures
- C) LQR feedback gains $K_h$
- D) Advantage baselines
<details><summary>Answer & Explanation</summary><b>B.</b> The dual maximizes $\sum_{s,a} d(s,a) r(s,a)$ subject to Bellman flow conservation constraints. Review: [Module 05](modules/05-policy-iteration.md).</details>

**Q16.** Why do we use **LQR / iLQR** instead of tabular Value Iteration for 6-DOF continuous SO-101 control?
- A) Value Iteration cannot use discount factors
- B) Discretizing 12-D $(q, \dot{q})$ into 20 bins/dim requires $20^{12}$ states (Bellman's Curse of Dimensionality)
- C) LQR requires no dynamics model
- D) iLQR guarantees global optimality for any non-convex obstacle
<details><summary>Answer & Explanation</summary><b>B.</b> Grid size grows exponentially with state dimension; LQR/iLQR exploits smooth local linearizations instead. Review: [Module 06](modules/06-lqr-ilqr-mpc.md).</details>

**Q17.** *(Calculation)* In 1-D LQR with $F_x = 1, F_u = 0.1, C_u = 0.01, P_{h+1} = 1.0$, what is the feedback gain $K_h = -(C_u + F_u^2 P_{h+1})^{-1} F_u P_{h+1} F_x$?
- A) $-0.5$
- B) $-2.0$
- C) $-5.0$
- D) $+5.0$
<details><summary>Answer & Explanation</summary><b>C.</b> $M = 0.01 + 0.01(1.0) = 0.02$, so $K_h = -(0.1 \times 1.0)/0.02 = -5.0$. Review: [Module 06](modules/06-lqr-ilqr-mpc.md).</details>

**Q18.** How does **Model Predictive Control (MPC)** handle modeling errors or unexpected tabletop disturbances?
- A) It solves a finite-horizon problem at every step $t$, executes only $u_0$, and re-plans from the newly observed state $x_{t+1}$
- B) It executes the entire open-loop trajectory $u_{0:H-1}$ blindly
- C) It disables feedback gains $K_h$
- D) It converts continuous states into a 2-state bandit
<details><summary>Answer & Explanation</summary><b>A.</b> Receding-horizon re-planning turns an open-loop trajectory optimizer into a closed-loop feedback controller. Review: [Module 06](modules/06-lqr-ilqr-mpc.md).</details>

---

## Unit 3 — Model-Free Value Learning & Deep RL (Modules 07–11)

**Q19.** What causes **policy oscillation (chattering)** in Approximate Policy Iteration (API)?
- A) Too many CPU cores
- B) Covariate shift: $\hat{Q}^{\pi_k}$ fitted under $d^{\pi_k}$ extrapolates poorly on new states visited by $\pi_{k+1}$
- C) $\gamma = 0$
- D) Exact Bellman backups
<details><summary>Answer & Explanation</summary><b>B.</b> Distribution mismatch between $d^{\pi_k}$ and $d^{\pi_{k+1}}$ breaks monotonic improvement unless mitigated with mixture sampling. Review: [Module 07](modules/07-approximate-policy-iteration.md).</details>

**Q20.** How does **mixture sampling** $\nu_{\text{mix}} = (1-\alpha)d^{\pi_k} + \alpha \nu_{\text{exp}}$ help API?
- A) It forces $\pi_k$ to be deterministic
- B) It maintains data coverage over exploratory joint poses before $\pi_{k+1}$ visits them
- C) It eliminates the need for function approximation
- D) It sets $\gamma = 1$
<details><summary>Answer & Explanation</summary><b>B.</b> Broadening roll-in support reduces out-of-distribution extrapolation errors. Review: [Module 07](modules/07-approximate-policy-iteration.md).</details>

**Q21.** *(Calculation)* Under $\nu_{\text{mix}}$ with $\alpha = 0.2$, $d^{\pi_k}(s) = 0.05$, and $\nu_{\text{exp}}(s) = 0.30$, what is $\nu_{\text{mix}}(s)$?
- A) $0.06$
- B) $0.10$
- C) $0.15$
- D) $0.25$
<details><summary>Answer & Explanation</summary><b>B.</b> $0.8(0.05) + 0.2(0.30) = 0.04 + 0.06 = 0.10$. Review: [Module 07](modules/07-approximate-policy-iteration.md).</details>

**Q22.** On the SO-101 `SO101MugCliffEnv` under ongoing $\epsilon$-greedy exploration, why does **SARSA** achieve higher return than **Q-Learning**?
- A) SARSA is off-policy and ignores exploration risk
- B) SARSA is on-policy and accounts for $\epsilon$-random slips into the mug, learning a safer detour
- C) Q-Learning cannot converge on grids
- D) SARSA uses a replay buffer
<details><summary>Answer & Explanation</summary><b>B.</b> Q-Learning learns the optimal *greedy* path hugging the mug edge, so $\epsilon$-greedy exploration keeps knocking the mug over. Review: [Module 08](modules/08-q-learning-sarsa.md).</details>

**Q23.** *(Calculation)* Given $Q(s,a)=2.0$, $r=1.0$, $\gamma=0.9$, $\alpha=0.5$, and $Q(s', \cdot) = [3.0, 5.0]$ where the next action actually taken is $a' = 0$, what is the **SARSA** update for $Q(s,a)$?
- A) $2.85$
- B) $3.75$
- C) $3.25$
- D) $2.00$
<details><summary>Answer & Explanation</summary><b>A.</b> Target $= 1.0 + 0.9(3.0) = 3.70$; $Q \leftarrow 2.0 + 0.5(3.70 - 2.0) = 2.85$. Review: [Module 08](modules/08-q-learning-sarsa.md).</details>

**Q24.** Compared to Monte Carlo (MC), TD(0) updates typically have:
- A) Higher variance, zero bias
- B) Lower variance, some initial bias from bootstrapping, and online updates
- C) No need for rewards
- D) Only episodic applicability
<details><summary>Answer & Explanation</summary><b>B.</b> Bootstrapping on $V(s')$ trades a small initial bias for much lower variance and step-by-step online learning. Review: [Module 08](modules/08-q-learning-sarsa.md).</details>

**Q25.** In $\text{TD}(\lambda)$, what do the extreme values $\lambda = 0$ and $\lambda = 1$ correspond to?
- A) $\lambda=0$ is MC; $\lambda=1$ is TD(0)
- B) $\lambda=0$ is TD(0); $\lambda=1$ is Monte Carlo (offline equivalence)
- C) Both equal Value Iteration
- D) $\lambda=1$ ignores all future rewards
<details><summary>Answer & Explanation</summary><b>B.</b> At $\lambda=0$ only the current state trace is nonzero (TD(0)); at $\lambda=1$ TD errors telescope to the full MC return. Review: [Module 09](modules/09-n-step-bootstrapping.md).</details>

**Q26.** *(Calculation)* With $\gamma = 0.9$ and $\lambda = 0.5$, an accumulating eligibility trace for a state visited once at $t=0$ equals what value at $t=2$ (not revisited)?
- A) $0.81$
- B) $0.45$
- C) $0.2025$
- D) $0.25$
<details><summary>Answer & Explanation</summary><b>C.</b> $e_0 = 1$, $e_1 = \gamma\lambda = 0.45$, $e_2 = (\gamma\lambda)^2 = 0.2025$. Review: [Module 09](modules/09-n-step-bootstrapping.md).</details>

**Q27.** What does the parameter $\sigma_t \in [0, 1]$ control in **$Q(\sigma)$**?
- A) The learning rate schedule
- B) The degree of sampling ($\sigma_t=1$, SARSA) vs. full policy expectation ($\sigma_t=0$, Tree Backup)
- C) The replay buffer capacity
- D) The PPO clipping threshold
<details><summary>Answer & Explanation</summary><b>B.</b> $Q(\sigma)$ smoothly unifies $n$-step SARSA ($\sigma=1$) and $n$-step Tree Backup / Expected SARSA ($\sigma=0$). Review: [Module 09](modules/09-n-step-bootstrapping.md).</details>

**Q28.** Why is **Tile Coding** effective for continuous SO-101 joint angles $(q, \dot{q})$?
- A) Overlapping offset grids give fast sparse binary features with both local generalization and fine resolution
- B) It requires inverting a $|\mathcal{S}| \times |\mathcal{S}|$ matrix
- C) It only works on 1-D problems
- D) It is a deep convolutional network
<details><summary>Answer & Explanation</summary><b>A.</b> Each query activates exactly one tile per tiling, enabling $O(\text{num\_tilings})$ dot products and controlled generalization. Review: [Module 10](modules/10-linear-vfa.md).</details>

**Q29.** Why is the linear TD(0) update $w \leftarrow w + \alpha \delta_t \nabla_w \hat{V}(s_t, w)$ called **semi-gradient**?
- A) It uses only half the batch size
- B) It ignores the dependence of the bootstrap target $r + \gamma \hat{V}(s', w)$ on $w$
- C) It drops the learning rate $\alpha$
- D) It only updates half of the weights
<details><summary>Answer & Explanation</summary><b>B.</b> Only $\hat{V}(s_t, w)$ is differentiated, not the target $\hat{V}(s', w)$. Review: [Module 10](modules/10-linear-vfa.md).</details>

**Q30.** What closed-form linear system does **LSTD** solve?
- A) $(\Phi^\top \Phi) w = \Phi^\top R$
- B) $\Phi^\top (\Phi - \gamma \Phi') w = \Phi^\top R$
- C) $(I - \gamma P) w = R$
- D) $\nabla_w \pi = 0$
<details><summary>Answer & Explanation</summary><b>B.</b> LSTD directly finds the projected Bellman fixed point $A w = b$ with $A = \Phi^\top(\Phi - \gamma\Phi')$. Review: [Module 10](modules/10-linear-vfa.md).</details>

**Q31.** Which two mechanisms stabilize **DQN** compared to naive online neural Q-learning?
- A) Experience Replay Buffer (decorrelates samples) and a periodically updated Target Network (stabilizes TD targets)
- B) Importance sampling and eligibility traces
- C) Finite differences and Riccati backups
- D) Only using $\gamma = 0$
<details><summary>Answer & Explanation</summary><b>A.</b> Replay breaks temporal correlation in $20\text{ Hz}$ streams, and the frozen target network prevents chasing a moving target. Review: [Module 11](modules/11-off-policy-dqn.md).</details>

**Q32.** How does **Double DQN (DDQN)** fix Q-learning's **maximization bias**?
- A) It removes the $\max$ operator and uses SARSA
- B) It selects the greedy next action using the online network $Q_\theta$ and evaluates its value using the target network $Q_{\theta^-}$
- C) It doubles the learning rate
- D) It uses a larger replay buffer
<details><summary>Answer & Explanation</summary><b>B.</b> Decoupling action selection ($\arg\max_a Q_\theta$) from value evaluation ($Q_{\theta^-}$) eliminates positive overestimation bias. Review: [Module 11](modules/11-off-policy-dqn.md).</details>

**Q33.** In **Random Network Distillation (RND)**, what serves as the intrinsic curiosity reward for exploring sparse SO-101 tasks?
- A) The TD error of the critic
- B) The prediction error $\|\hat{f}_\theta(s') - f_{\text{fixed}}(s')\|_2^2$ against a fixed random target network
- C) The entropy of the replay buffer
- D) The servo temperature in Celsius
<details><summary>Answer & Explanation</summary><b>B.</b> Novel joint/visual states have high distillation error, which decays as the predictor network sees them repeatedly. Review: [Module 11](modules/11-off-policy-dqn.md).</details>

---

## Unit 4 — World Models & Policy Gradients (Modules 12–15)

**Q34.** *(Calculation)* By the **Simulation Lemma**, if a world model has $\ell_1$ transition error $\varepsilon = 0.01$ and $\gamma = 0.9$, what is the worst-case value bound $\frac{\gamma \varepsilon}{(1-\gamma)^2}$?
- A) $0.09$
- B) $0.90$
- C) $9.00$
- D) $0.01$
<details><summary>Answer & Explanation</summary><b>B.</b> $\frac{0.9 \times 0.01}{(0.1)^2} = \frac{0.009}{0.01} = 0.90$. Review: [Module 12](modules/12-model-based-rl.md).</details>

**Q35.** How does **MuZero** differ from **AlphaGo Zero**?
- A) MuZero does not use MCTS
- B) MuZero learns a latent dynamics/reward/value model from experience without needing the true game rules/simulator
- C) MuZero only works on 1-D bandits
- D) MuZero uses linear tile coding
<details><summary>Answer & Explanation</summary><b>B.</b> MuZero plans with MCTS inside a learned abstract latent model (representation, dynamics, prediction). Review: [Module 12](modules/12-model-based-rl.md).</details>

**Q36.** Why does **Dynamics Randomization** (randomizing link mass, friction, and latency in MuJoCo) improve Sim-to-Real transfer on the SO-101?
- A) It makes the simulator run faster
- B) It forces the policy to be robust across a distribution of dynamics that covers the real physical arm
- C) It eliminates the need for joint limits
- D) It converts continuous actions into discrete ones
<details><summary>Answer & Explanation</summary><b>B.</b> Training over randomized physics domains prevents overfitting to a single idealized simulator. Review: [Module 12](modules/12-model-based-rl.md).</details>

**Q37.** Why is **Likelihood Ratio (Score Function)** policy gradient preferred over **Finite Differences** for a neural policy with $10^5$ weights?
- A) Finite differences requires $O(d)$ separate rollouts per gradient step for $d$ parameters, whereas score-function PG estimates all $d$ partials from one batch
- B) Finite differences cannot handle continuous actions
- C) Score-function PG has zero variance
- D) Finite differences requires knowing the transition matrix $P$
<details><summary>Answer & Explanation</summary><b>A.</b> Perturbing $10^5$ parameters individually is infeasible; $\nabla_\theta \log \pi_\theta$ scales independently of parameter count. Review: [Module 13](modules/13-policy-search.md).</details>

**Q38.** What makes the **Policy Gradient Theorem** work without differentiating the environment transition dynamics $P(s'\mid s,a)$?
- A) $P$ is assumed linear
- B) The log-probability of a trajectory separates $\log \pi_\theta$ from $\log P$, so $\nabla_\theta \log P = 0$
- C) $P$ is replaced by a target network
- D) Rewards are always zero
<details><summary>Answer & Explanation</summary><b>B.</b> Only the policy $\pi_\theta(a_t \mid s_t)$ depends on $\theta$; initial state and transition probabilities vanish under $\nabla_\theta$. Review: [Module 13](modules/13-policy-search.md).</details>

**Q39.** *(Calculation)* For a 1-D Gaussian policy $\mathcal{N}(\mu=0.5, \sigma^2=0.25)$ that samples $a = 0.7$, what is $\frac{\partial}{\partial \mu} \log \pi_\theta(a\mid s)$?
- A) $+0.2$
- B) $+0.4$
- C) $+0.8$
- D) $-0.8$
<details><summary>Answer & Explanation</summary><b>C.</b> $\frac{a - \mu}{\sigma^2} = \frac{0.7 - 0.5}{0.25} = \frac{0.2}{0.25} = +0.8$. Review: [Module 13](modules/13-policy-search.md).</details>

**Q40.** Why does subtracting a state-only baseline $b(s)$ from $G_t$ in **REINFORCE** keep the gradient unbiased?
- A) Because $b(s)$ is always zero
- B) Because $\mathbb{E}_{a \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(a\mid s)\, b(s)] = b(s) \nabla_\theta \sum_a \pi_\theta(a\mid s) = 0$
- C) Because $\gamma < 1$
- D) Because the critic uses a target network
<details><summary>Answer & Explanation</summary><b>B.</b> The expected score function under $\pi_\theta$ is identically zero. Review: [Module 14](modules/14-reinforce-actor-critic.md).</details>

**Q41.** How does **Advantage Actor-Critic (A2C)** differ from **REINFORCE with Baseline**?
- A) A2C replaces the full Monte Carlo return $G_t$ with a 1-step (or $n$-step) TD bootstrap target $r_t + \gamma V(s_{t+1})$, trading small bias for lower variance and online updates
- B) A2C has no actor network
- C) REINFORCE cannot use neural networks
- D) A2C does not use advantages
<details><summary>Answer & Explanation</summary><b>A.</b> Using the TD error $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ as an advantage estimate avoids waiting until episode end. Review: [Module 14](modules/14-reinforce-actor-critic.md).</details>

**Q42.** In **REINFORCE with Baseline**, if a trajectory returns $G_t = 4.0$ while the critic predicts $V(s_t) = 6.0$, how should the policy change?
- A) Increase probability of the chosen action $a_t$
- B) Decrease probability of the chosen action $a_t$ (since $\hat{A}_t = -2.0 < 0$)
- C) Make no update
- D) Reset $\theta$ to zero
<details><summary>Answer & Explanation</summary><b>B.</b> Even though $G_t > 0$, it performed worse than the state's baseline $6.0$, so $\hat{A}_t = -2.0$ pushes $\pi_\theta$ away from $a_t$. Review: [Module 14](modules/14-reinforce-actor-critic.md).</details>

**Q43.** *(Calculation)* In **PPO** with $\epsilon_{\text{clip}} = 0.2$, if $\hat{A}_t = +2.0$ and the probability ratio $r_t(\theta) = 1.5$, what is the clipped surrogate contribution?
- A) $3.0$
- B) $2.4$
- C) $2.0$
- D) $1.6$
<details><summary>Answer & Explanation</summary><b>B.</b> $\min(1.5 \times 2.0,\; \operatorname{clip}(1.5, 0.8, 1.2) \times 2.0) = \min(3.0, 2.4) = 2.4$. Review: [Module 15](modules/15-trust-region-ppo.md).</details>

**Q44.** What are the three fixes **TD3** adds to DDPG?
- A) Clipped Double-Q ($\min(Q_1, Q_2)$), Delayed Policy Updates, and Target Policy Smoothing
- B) Replay buffer, $\epsilon$-greedy, and Eligibility Traces
- C) KL-divergence, Line Search, and MCTS
- D) Tile coding, LSTD, and UCB
<details><summary>Answer & Explanation</summary><b>A.</b> These three tricks curb Q-overestimation and brittle deterministic actor peaks. Review: [Module 15](modules/15-trust-region-ppo.md).</details>

**Q45.** Why is **Soft Actor-Critic (SAC)** chosen as the RL backbone for Hugging Face **HIL-SERL** on the physical SO-101?
- A) It is on-policy and discards old demos
- B) It is off-policy (reuses `so101_leader` demos + human interventions) and maximizes reward + entropy for smooth, sample-efficient exploration
- C) It only supports discrete actions
- D) It requires no critic network
<details><summary>Answer & Explanation</summary><b>B.</b> Off-policy twin critics + entropy regularization make SAC ideal for low-sample real-robot learning. Review: [Module 15](modules/15-trust-region-ppo.md).</details>

---

## Unit 5 — Imitation Learning, Alignment & MARL (Modules 16–17)

**Q46.** Why does **DAgger** reduce compounding error from $O(T^2 \epsilon)$ to $O(T \epsilon)$?
- A) It trains a reward model via Bradley–Terry
- B) It queries the expert on states visited by the *learner's own* policy and aggregates those labels into $\mathcal{D}$
- C) It doubles the episode length $T$
- D) It removes the reference policy
<details><summary>Answer & Explanation</summary><b>B.</b> Training on the learner's state distribution closes the covariate shift gap that causes BC to drift. Review: [Module 16](modules/16-imitation-irl.md).</details>

**Q47.** How does **DPO (Direct Preference Optimization)** eliminate the explicit reward model and PPO loop of RLHF?
- A) By using UCB1 on human comparisons
- B) By expressing the optimal reward $r(x,y)$ in closed form via $\beta \log \frac{\pi^\star(y|x)}{\pi_{\text{ref}}(y|x)} + \beta \log Z(x)$, where $\log Z(x)$ cancels in Bradley–Terry pairwise differences
- C) By setting $\beta = 0$
- D) By running Value Iteration over human pixels
<details><summary>Answer & Explanation</summary><b>B.</b> Substituting the Gibbs tilted optimum into Bradley–Terry turns RLHF into a supervised classification loss over $(\pi_\theta, \pi_{\text{ref}})$. Review: [Module 16](modules/16-imitation-irl.md).</details>

**Q48.** What is the difference between **TAMER** and **COACH** in human-in-the-loop RL?
- A) TAMER interprets human feedback as a reward-shaping signal $H(s,a)$; COACH interprets it as policy-dependent advantage feedback
- B) TAMER is offline; COACH is MCTS
- C) Both require pairwise comparisons
- D) Neither uses human input
<details><summary>Answer & Explanation</summary><b>A.</b> TAMER learns a human reward model $\hat{H}$, whereas COACH scales updates like an advantage signal that adapts as the policy improves. Review: [Module 16](modules/16-imitation-irl.md).</details>

**Q49.** In **QMIX**, how does the mixing network guarantee that centralized $\arg\max_{\mathbf{u}} Q_{\text{tot}}(s, \mathbf{u})$ matches decentralized per-arm $\arg\max_{u_i} Q_i(\tau_i, u_i)$?
- A) By forcing $Q_{\text{tot}} = Q_1 + Q_2$ (VDN)
- B) By constraining all mixing-network weights to be non-negative ($\left|W\right|$ via hypernetworks), enforcing $\frac{\partial Q_{\text{tot}}}{\partial Q_i} \ge 0$
- C) By sharing the exact same policy weights across all agents
- D) By running independent Q-learning with no critic
<details><summary>Answer & Explanation</summary><b>B.</b> Monotonicity ensures IGM (Individual-Global-Max) without restricting $Q_{\text{tot}}$ to simple linear sums. Review: [Module 17](modules/17-marl.md).</details>

**Q50.** *(Calculation)* In **COMA**, Arm 1 has 2 actions `{reach, wait}` with probabilities `[0.8, 0.2]` and centralized critic values $Q(s, \text{reach}, a_2) = 5.0$, $Q(s, \text{wait}, a_2) = 2.5$. What is Arm 1's counterfactual advantage for `reach`?
- A) $+0.50$
- B) $+2.50$
- C) $+4.50$
- D) $-0.50$
<details><summary>Answer & Explanation</summary><b>A.</b> Baseline $b_1 = 0.8(5.0) + 0.2(2.5) = 4.50$, so $A_1(s, \text{reach}, a_2) = 5.0 - 4.50 = +0.50$. Review: [Module 17](modules/17-marl.md).</details>

---

[← Back to Course Home](index.md) · [Capstone Project →](capstone-bimanual.md)
