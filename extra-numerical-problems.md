# Extra Worked Numerical Problems Workbook (Modules 01–17)

[← Back to Course Home](index.md) · [SO-101 Guide](so101-guide.md) · [Proofs Companion](proofs-companion.md)

This workbook contains **34 worked numerical problems** (2 per module across all 17 modules) grounded in the **Hugging Face LeRobot SO-101** 6-DOF arm (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`), using radians ($\text{rad}$), **12V Feetech STS3215** servo loads ($0\text{–}1000$ units, $30\text{ kg}\cdot\text{cm}$ stall), and **20 Hz** control steps ($\Delta t = 0.05\text{ s}$).

---

## Module 01: Exploration, Bandits & Regret

### Problem 1.1 — UCB1 Selection Over `gripper` Closing Loads
At $t = 20$ grasp attempts ($20\text{ Hz}$ control, 12V follower bus), an SO-101 arm tests $K = 3$ `gripper` closing-load presets:

| Preset $k$ | Servo Load Limit | Pulls $N_{20}(k)$ | Successes $S_{20}(k)$ | Empirical Mean $\hat{\mu}_{20}(k)$ |
| :---: | :---: | :---: | :---: | :---: |
| $1$ | $250 / 1000$ | $4$ | $2$ | $0.500$ |
| $2$ | $450 / 1000$ | $10$ | $8$ | $0.800$ |
| $3$ | $650 / 1000$ | $6$ | $4$ | $0.667$ |

Compute the UCB1 index $\mathrm{UCB}_{20}(k) = \hat{\mu}_{20}(k) + \sqrt{\frac{2 \ln t}{N_{20}(k)}}$ for each preset at $t = 20$ ($\ln 20 \approx 2.9957$) and determine which preset the arm selects next.

**Solution:**
1. Compute $2 \ln 20 = 2 \times 2.9957 = 5.9915$.
2. Preset 1: $0.500 + \sqrt{5.9915 / 4} = 0.500 + \sqrt{1.4979} = 0.500 + 1.2239 = \mathbf{1.7239}$.
3. Preset 2: $0.800 + \sqrt{5.9915 / 10} = 0.800 + \sqrt{0.5991} = 0.800 + 0.7740 = 1.5740$.
4. Preset 3: $0.667 + \sqrt{5.9915 / 6} = 0.667 + \sqrt{0.9986} = 0.667 + 0.9993 = 1.6663$.
5. **Decision:** $\arg\max_k \mathrm{UCB}_{20}(k) = \mathbf{1}$ (even though Preset 2 has the highest empirical mean, Preset 1's low pull count gives it the largest confidence bonus).

**Common Mistake:** Using $N_t(k)$ in the denominator without the square root, or forgetting the factor of $2$ inside $\sqrt{2\ln t / N_t(k)}$ in standard UCB1.

### Problem 1.2 — Hoeffding Confidence Radius & Explore-and-Commit (ETC)
Suppose the true grasp success probabilities are $\mu = [0.55, 0.85, 0.70]$ and we run ETC for $T = 300$ attempts, pulling each of the $K=3$ presets $N = 20$ times during exploration.
1. Compute the Hoeffding $95\%$ confidence radius $\varepsilon$ ($\delta = 0.05$) for each arm after $N = 20$ pulls.
2. If exploration picks Preset 2 ($\mu_2 = 0.85$) with probability $0.90$ and Preset 3 ($\mu_3 = 0.70$) with probability $0.10$, compute the expected cumulative regret $\mathbb{E}[R_{300}]$.

**Solution:**
1. $\varepsilon = \sqrt{\frac{\ln(2/\delta)}{2N}} = \sqrt{\frac{\ln(40)}{40}} = \sqrt{\frac{3.6889}{40}} = \sqrt{0.09222} \approx \mathbf{0.3037}$.
2. Exploration phase ($KN = 60$ pulls): regret is $20 \times [(0.85 - 0.55) + (0.85 - 0.85) + (0.85 - 0.70)] = 20 \times (0.30 + 0 + 0.15) = 9.0$.
3. Exploitation phase ($T - KN = 240$ pulls): expected regret per pull is $0.90(0) + 0.10(0.85 - 0.70) = 0.015$, so exploitation regret is $240 \times 0.015 = 3.6$.
4. Total expected regret: $\mathbb{E}[R_{300}] = 9.0 + 3.6 = \mathbf{12.6}$.

**Common Mistake:** Forgetting that the optimal arm $\mu^\star = 0.85$ incurs $0$ regret during exploration, or multiplying exploitation regret by $T = 300$ instead of $T - KN = 240$.

---

## Module 02: Contextual & Bayesian Bandits

### Problem 2.1 — Gaussian Bayesian Posterior Update for `wrist_roll`
For a `cylinder` context, the reward of `wrist_roll = 1.57 rad` ($90^\circ$) has prior $\mathcal{N}(\mu_0 = 0.40, \sigma_0^2 = 0.25)$ and observation noise variance $\sigma^2 = 0.04$ ($\tau = 1/\sigma^2 = 25$). The SO-101 executes two grasps at $20\text{ Hz}$ and observes rewards $r_1 = 0.88$, $r_2 = 0.92$. Compute the posterior mean $\mu_2$ and posterior variance $\sigma_2^2$.

**Solution:**
1. Prior precision: $\tau_0 = 1 / 0.25 = 4$.
2. Posterior precision after $n=2$ observations: $\tau_2 = \tau_0 + n\tau = 4 + 2(25) = 54$, so $\sigma_2^2 = \frac{1}{54} \approx \mathbf{0.01852}$.
3. Posterior mean:
   $$\mu_2 = \frac{\tau_0 \mu_0 + \tau (r_1 + r_2)}{\tau_2} = \frac{4(0.40) + 25(0.88 + 0.92)}{54} = \frac{1.60 + 45.00}{54} = \frac{46.60}{54} \approx \mathbf{0.8630}.$$

**Common Mistake:** Averaging the raw rewards $(0.88 + 0.92)/2 = 0.90$ without weighting by the prior precision $\tau_0 = 4$.

### Problem 2.2 — Bayesian UCB vs. Thompson Sampling Selection
Given two `wrist_roll` actions under context `cable`:
- Action A (`0.00 rad`): posterior $\mathcal{N}(0.72, 0.04^2)$ ($\sigma_A = 0.04$)
- Action B (`0.79 rad`): posterior $\mathcal{N}(0.65, 0.12^2)$ ($\sigma_B = 0.12$)
1. Which action does Bayesian UCB ($\beta = 2.0$) pick?
2. What is the probability that Thompson Sampling picks Action B?

**Solution:**
1. $\mathrm{UCB}_A = 0.72 + 2.0(0.04) = 0.80$; $\mathrm{UCB}_B = 0.65 + 2.0(0.12) = \mathbf{0.89}$. Bayesian UCB picks **Action B**.
2. For independent samples $X_A \sim \mathcal{N}(0.72, 0.04^2)$ and $X_B \sim \mathcal{N}(0.65, 0.12^2)$, $D = X_B - X_A \sim \mathcal{N}(-0.07,\; 0.04^2 + 0.12^2) = \mathcal{N}(-0.07,\; 0.016)$, so $\sigma_D = \sqrt{0.016} \approx 0.1265$.
3. $\Pr(X_B > X_A) = \Phi\!\left(\frac{-0.07}{0.1265}\right) = \Phi(-0.5534) \approx \mathbf{0.290}$.

**Common Mistake:** Adding standard deviations ($\sigma_A + \sigma_B = 0.16$) instead of variances ($\sigma_A^2 + \sigma_B^2 = 0.016$) when computing $\Pr(X_B > X_A)$.

---

## Module 03: Markov Decision Processes (MDPs)

### Problem 3.1 — Exact Policy Evaluation of a 2-State SO-101 Reach MDP
Consider a 2-state MDP ($\gamma = 0.9$) where $s_0$ is `approach` (`shoulder_lift = 0.35 rad`) and $s_1$ is `hover` (`shoulder_lift = 0.65 rad`). Under fixed policy $\pi$, the transition matrix and expected rewards are:
$$P^\pi = \begin{bmatrix} 0.2 & 0.8 \\ 0.1 & 0.9 \end{bmatrix}, \qquad R^\pi = \begin{bmatrix} -0.20 \\ +1.00 \end{bmatrix}.$$
Compute $V^\pi = (I - \gamma P^\pi)^{-1} R^\pi$ exactly.

**Solution:**
1. $I - 0.9 P^\pi = \begin{bmatrix} 1 - 0.18 & -0.72 \\ -0.09 & 1 - 0.81 \end{bmatrix} = \begin{bmatrix} 0.82 & -0.72 \\ -0.09 & 0.19 \end{bmatrix}$.
2. Determinant: $\det = (0.82)(0.19) - (-0.72)(-0.09) = 0.1558 - 0.0648 = 0.0910$.
3. Inverse: $(I - \gamma P^\pi)^{-1} = \frac{1}{0.0910}\begin{bmatrix} 0.19 & 0.72 \\ 0.09 & 0.82 \end{bmatrix}$.
4. Multiply by $R^\pi$:
   $$V^\pi(s_0) = \frac{0.19(-0.20) + 0.72(1.00)}{0.0910} = \frac{0.682}{0.0910} \approx \mathbf{7.4945},$$
   $$V^\pi(s_1) = \frac{0.09(-0.20) + 0.82(1.00)}{0.0910} = \frac{0.802}{0.0910} \approx \mathbf{8.8132}.$$

**Common Mistake:** Computing $(I - \gamma P^\pi)$ without transposing or forgetting the minus sign on the off-diagonal entries $-0.72$ and $-0.09$.

### Problem 3.2 — Discounted State Occupancy Distribution $d^\pi_{\mu_0}$
Using $P^\pi$ and $\gamma = 0.9$ from Problem 3.1, with initial distribution $\mu_0 = [1, 0]^\top$ (arm always starts at `approach`), compute the normalized discounted occupancy $d^\pi = (1 - \gamma)(I - \gamma (P^\pi)^\top)^{-1} \mu_0$.

**Solution:**
1. $(I - 0.9(P^\pi)^\top) = \begin{bmatrix} 0.82 & -0.09 \\ -0.72 & 0.19 \end{bmatrix}$, determinant $= 0.0910$.
2. Inverse: $\frac{1}{0.0910}\begin{bmatrix} 0.19 & 0.09 \\ 0.72 & 0.82 \end{bmatrix}$.
3. Multiply by $(1 - 0.9)\mu_0 = [0.1, 0]^\top$:
   $$d^\pi(s_0) = \frac{0.1 \times 0.19}{0.0910} \approx \mathbf{0.2088}, \qquad d^\pi(s_1) = \frac{0.1 \times 0.72}{0.0910} \approx \mathbf{0.7912}.$$
   Check: $0.2088 + 0.7912 = 1.0000$.

**Common Mistake:** Forgetting to transpose $P^\pi$ or omitting the $(1-\gamma)$ normalization factor, which would leave the vector summing to $10$ instead of $1$.

---

## Module 04: Value Iteration & Contraction Operators

### Problem 4.1 — Two Sweeps of Value Iteration & Contraction Check
In a 2-state SO-101 joint-grid ($\gamma = 0.8$), $V_0 = [0, 0]^\top$. State $s_0$ has actions `stay` ($r=0, s'=s_0$) and `move` ($r=-0.1, s'=s_1$ with prob $0.9$, $s'=s_0$ with prob $0.1$). State $s_1$ has `grasp` ($r=2.0, s'=s_1$ with prob $1.0$). Compute $V_1, V_2$ and verify $\|V_2 - V_1\|_\infty \le \gamma \|V_1 - V_0\|_\infty$.

**Solution:**
1. **Sweep 1:**
   - $V_1(s_0) = \max(0 + 0.8(0),\; -0.1 + 0.8(0)) = \mathbf{0.00}$.
   - $V_1(s_1) = 2.0 + 0.8(0) = \mathbf{2.00}$.
   - $\|V_1 - V_0\|_\infty = 2.00$.
2. **Sweep 2:**
   - $V_2(s_0) = \max(0 + 0.8(0),\; -0.1 + 0.8[0.1(0) + 0.9(2.0)]) = \max(0,\; 1.34) = \mathbf{1.34}$.
   - $V_2(s_1) = 2.0 + 0.8(2.0) = \mathbf{3.60}$.
   - $\|V_2 - V_1\|_\infty = \max(|1.34 - 0|, |3.60 - 2.00|) = \mathbf{1.60}$.
3. **Contraction check:** $1.60 \le 0.8 \times 2.00 = 1.60$ (tight!).

**Common Mistake:** Using $V_2(s_0)$ in the same sweep when computing $V_2(s_1)$ (Gauss–Seidel) instead of synchronous Bellman backups, or forgetting the $0.1 \times V_1(s_0)$ self-loop term.

### Problem 4.2 — $\epsilon$-Optimality Iteration Bound
With rewards in $[0, 1]$ and $\gamma = 0.95$, how many Value Iteration sweeps $K$ guarantee $\|V^\star - V^{\pi_K}\|_\infty \le 0.01$ starting from $V_0 = 0$? (Use $\|V_0 - V^\star\|_\infty \le \frac{1}{1-\gamma}$ and $\|V^\star - V^{\pi_K}\|_\infty \le \frac{2\gamma^K}{(1-\gamma)^2}$.)

**Solution:**
1. We need $\frac{2(0.95)^K}{(0.05)^2} \le 0.01 \implies 800 \cdot (0.95)^K \le 0.01 \implies (0.95)^K \le 1.25 \times 10^{-5}$.
2. Take natural logs: $K \ge \frac{\ln(1.25 \times 10^{-5})}{\ln(0.95)} = \frac{-11.2898}{-0.051293} \approx 220.1 \implies K = \mathbf{221}$ sweeps.

**Common Mistake:** Bounding only $\|V_K - V^\star\|_\infty \le 0.01$ instead of the extracted greedy policy error $\frac{2\gamma}{1-\gamma}\|V_K - V^\star\|_\infty$.

---

## Module 05: Policy Iteration & Linear Programming

### Problem 5.1 — Advantage & Performance Difference Lemma (PDL)
Suppose $\gamma = 0.9$ and for a 2-state SO-101 bin-sorting task, old policy $\pi$ has $V^\pi = [4.0, 5.0]^\top$ and $Q^\pi(s_0, a_{\text{new}}) = 4.6$, $Q^\pi(s_1, a_{\text{new}}) = 5.4$. New policy $\pi'$ takes $a_{\text{new}}$ deterministically and induces discounted occupancy $d^{\pi'}_{s_0} = [0.35, 0.65]^\top$. Compute $V^{\pi'}(s_0)$ via the PDL.

**Solution:**
1. Advantages of $\pi'$ relative to $\pi$:
   - $A^\pi(s_0, a_{\text{new}}) = 4.6 - 4.0 = +0.6$.
   - $A^\pi(s_1, a_{\text{new}}) = 5.4 - 5.0 = +0.4$.
2. Expected advantage under $d^{\pi'}_{s_0}$: $0.35(0.6) + 0.65(0.4) = 0.21 + 0.26 = 0.47$.
3. Apply PDL:
   $$V^{\pi'}(s_0) = V^\pi(s_0) + \frac{1}{1 - \gamma} \mathbb{E}_{s\sim d^{\pi'}_{s_0}}[A^\pi(s, \pi'(s))] = 4.0 + \frac{0.47}{0.1} = 4.0 + 4.7 = \mathbf{8.70}.$$

**Common Mistake:** Forgetting to divide by $1 - \gamma = 0.1$, or using the old policy's occupancy $d^\pi$ instead of the new policy's occupancy $d^{\pi'}$.

### Problem 5.2 — Primal Linear Program Constraints
Write the explicit Primal LP inequality constraints $V(s) \ge r(s,a) + \gamma \sum_{s'} P(s'|s,a)V(s')$ for a 2-state, 2-action SO-101 MDP ($\gamma = 0.8$) where at $s_0$: $a_0$ gives $r=0.5$ to $s_0$ ($1.0$), $a_1$ gives $r=0.2$ to $s_1$ ($1.0$); and at $s_1$: $a_0$ gives $r=1.0$ to $s_1$ ($1.0$), $a_1$ gives $r=0$ to $s_0$ ($1.0$). Solve for $V^\star(s_0), V^\star(s_1)$ minimizing $V(s_0) + V(s_1)$.

**Solution:**
1. Constraints:
   - $(s_0, a_0)$: $V(s_0) \ge 0.5 + 0.8 V(s_0) \implies V(s_0) \ge 2.5$.
   - $(s_0, a_1)$: $V(s_0) \ge 0.2 + 0.8 V(s_1)$.
   - $(s_1, a_0)$: $V(s_1) \ge 1.0 + 0.8 V(s_1) \implies V(s_1) \ge 5.0$.
   - $(s_1, a_1)$: $V(s_1) \ge 0.8 V(s_0)$.
2. To minimize $V(s_0) + V(s_1)$, set $V^\star(s_1) = \mathbf{5.0}$. Then $(s_0, a_1)$ requires $V(s_0) \ge 0.2 + 0.8(5.0) = \mathbf{4.2}$ (which also satisfies $V(s_0) \ge 2.5$ and $5.0 \ge 0.8(4.2) = 3.36$).

**Common Mistake:** Maximizing $\sum_s \mu_0(s) V(s)$ instead of minimizing it in the Primal LP (maximizing would push $V \to +\infty$).

---

## Module 06: LQR, iLQR & Model Predictive Control

### Problem 6.1 — One Backward Riccati Step on a 1-DOF `shoulder_pan` Joint
Model `shoulder_pan` error $x_h = q_h - q_{\text{ref}}$ with 20 Hz integrator dynamics $x_{h+1} = x_h + 0.05 u_h$ ($F_x = 1, F_u = 0.05$). Costs: $C_x = 2.0$, $C_u = 0.01$, and $P_{h+1} = 4.0$. Compute the optimal feedback gain $K_h$ and cost-to-go matrix $P_h$.

**Solution:**
1. $M_h = C_u + F_u^\top P_{h+1} F_u = 0.01 + (0.05)^2 (4.0) = 0.01 + 0.01 = 0.02$.
2. Optimal gain:
   $$K_h = -M_h^{-1} F_u^\top P_{h+1} F_x = -\frac{0.05 \times 4.0 \times 1}{0.02} = \mathbf{-10.0}.$$
3. Riccati update:
   $$P_h = C_x + F_x^\top P_{h+1} F_x - \frac{(F_u^\top P_{h+1} F_x)^2}{M_h} = 2.0 + 4.0 - \frac{(0.20)^2}{0.02} = 6.0 - 2.0 = \mathbf{4.0}.$$
   (Notice $P_h = P_{h+1} = 4.0$ is already the infinite-horizon DARE fixed point!)

**Common Mistake:** Dropping the negative sign in $K_h = -(C_u + F_u^\top P F_u)^{-1} F_u^\top P F_x$, which turns stabilizing feedback into positive-feedback divergence.

### Problem 6.2 — Stochastic LQR Constant Offset $\operatorname{tr}(P_{h+1}\Sigma)$
In Problem 6.1, suppose servo backlash adds Gaussian noise $w_h \sim \mathcal{N}(0, 0.002)$ ($x_{h+1} = x_h + 0.05 u_h + w_h$) over $H = 10$ remaining steps, with $P_t = 4.0$ for all $t$. Compute the extra expected cost $c_0$ due to noise when $x_0 = 0.1\text{ rad}$.

**Solution:**
1. By certainty equivalence, $K_h = -10.0$ is unchanged, and $V_0(x_0) = x_0^\top P_0 x_0 + \sum_{t=1}^{10} \operatorname{tr}(P_t \Sigma)$.
2. Deterministic quadratic term: $(0.1)^2 (4.0) = 0.04$.
3. Noise offset: $10 \times (4.0 \times 0.002) = 10 \times 0.008 = \mathbf{0.08}$.
4. Total expected cost-to-go: $0.04 + 0.08 = \mathbf{0.12}$.

**Common Mistake:** Trying to recompute $K_h$ because of additive zero-mean Gaussian process noise—certainty equivalence leaves $K_h$ identical.

---

## Module 07: Approximate Policy Iteration (API)

### Problem 7.1 — Least-Squares Extrapolation Error Under Distribution Shift
Under policy $\pi_0$, an SO-101 `shoulder_pan` error $x = q_{\text{goal}} - q$ is sampled only at $x \in \{0.2, 0.4\}\text{ rad}$ with returns $(y_1, y_2) = (2.0, 1.2)$. We fit linear $\hat{Q}(x) = w_0 + w_1 x$. Policy $\pi_1$ overshoots to $x_{\text{new}} = -0.3\text{ rad}$, where the true return is $Q^{\pi_0}(-0.3) = 1.6$. Compute the extrapolation error $|\hat{Q}(-0.3) - Q^{\pi_0}(-0.3)|$.

**Solution:**
1. Fit line through $(0.2, 2.0)$ and $(0.4, 1.2)$: slope $w_1 = \frac{1.2 - 2.0}{0.4 - 0.2} = -4.0$; intercept $w_0 = 2.0 - (-4.0)(0.2) = 2.8$.
2. Extrapolate to $x_{\text{new}} = -0.3$: $\hat{Q}(-0.3) = 2.8 - 4.0(-0.3) = \mathbf{4.0}$.
3. Extrapolation error: $|4.0 - 1.6| = \mathbf{2.4}$ (squared error $5.76$).

**Common Mistake:** Assuming low training MSE on $d^{\pi_0}$ guarantees low error on $d^{\pi_1}$ without mixture coverage.

### Problem 7.2 — Mixture Sampling Probability
To prevent oscillation, we sample roll-in states from $\nu_{\text{mix}} = (1 - \alpha) d^{\pi_k} + \alpha \nu_{\text{exp}}$ with $\alpha = 0.35$. If $d^{\pi_k}$ assigns probability $0.02$ to a near-collision pose $s_{\text{edge}}$ and $\nu_{\text{exp}}$ assigns $0.20$, what is $\nu_{\text{mix}}(s_{\text{edge}})$?

**Solution:**
$$\nu_{\text{mix}}(s_{\text{edge}}) = (1 - 0.35)(0.02) + 0.35(0.20) = 0.013 + 0.070 = \mathbf{0.083}.$$

**Common Mistake:** Multiplying $d^{\pi_k}$ and $\nu_{\text{exp}}$ instead of taking their convex combination.

---

## Module 08: Q-Learning & SARSA

### Problem 8.1 — One-Step SARSA vs. Q-Learning Update Near a Fragile Mug
At $20\text{ Hz}$, the SO-101 is at pose $s$ with $Q(s, a) = -4.0$. It moves to $s'$ near the coffee mug with reward $r = -1.0$ ($\gamma = 0.9$, $\alpha = 0.2$). At $s'$, $Q(s', \cdot) = [-2.0,\; -15.0]$ for `[safe_detour, risky_shortcut]`. Under $\epsilon$-greedy, the arm next chooses `risky_shortcut` ($a' = 1$). Compute the updated $Q(s, a)$ under SARSA vs. Q-Learning.

**Solution:**
1. **SARSA** (uses actual next action $a' = 1$):
   $$\delta_{\text{SARSA}} = -1.0 + 0.9(-15.0) - (-4.0) = -14.5 + 4.0 = -10.5,$$
   $$Q_{\text{SARSA}}(s, a) \leftarrow -4.0 + 0.2(-10.5) = \mathbf{-6.10}.$$
2. **Q-Learning** (uses $\max_{a'} Q(s', a') = -2.0$):
   $$\delta_{\text{QL}} = -1.0 + 0.9(-2.0) - (-4.0) = -2.8 + 4.0 = +1.2,$$
   $$Q_{\text{QL}}(s, a) \leftarrow -4.0 + 0.2(1.2) = \mathbf{-3.76}.$$

**Common Mistake:** Using $\max_{a'} Q(s', a')$ inside SARSA, or updating $Q(s', a')$ instead of $Q(s, a)$.

### Problem 8.2 — MC vs. TD(0) Update on a 3-Step Reach Episode
An episode visits $s_0 \xrightarrow{r_0=-0.5} s_1 \xrightarrow{r_1=-0.5} s_2 \xrightarrow{r_2=+5.0} \text{terminal}$, with $\gamma = 0.9$, $\alpha = 0.1$, and initial $V(s_0)=1.0, V(s_1)=2.0, V(s_2)=4.0$. Compute the updated $V(s_0)$ after this episode under (a) Every-Visit Monte Carlo and (b) online TD(0).

**Solution:**
1. **Monte Carlo:** Return $G_0 = -0.5 + 0.9(-0.5) + 0.81(5.0) = -0.5 - 0.45 + 4.05 = 3.10$.
   $$V_{\text{MC}}(s_0) \leftarrow 1.0 + 0.1(3.10 - 1.0) = \mathbf{1.210}.$$
2. **TD(0):** Only uses $r_0$ and $V(s_1)$:
   $$V_{\text{TD}}(s_0) \leftarrow 1.0 + 0.1\big(-0.5 + 0.9(2.0) - 1.0\big) = 1.0 + 0.1(0.30) = \mathbf{1.030}.$$

**Common Mistake:** Forgetting to discount $r_1$ and $r_2$ in $G_0$, or using $G_0$ inside TD(0).

---

## Module 09: $n$-Step Bootstrapping & Eligibility Traces

### Problem 9.1 — 2-Step Return & $\lambda$-Return ($\lambda = 0.5$)
Using the 3-step trajectory from Problem 8.2 ($r_0=-0.5, r_1=-0.5, r_2=+5.0$, $\gamma=0.9$, $V(s_1)=2.0, V(s_2)=4.0, V(\text{term})=0$), compute $G_0^{(1)}, G_0^{(2)}, G_0^{(3)}$ and $G_0^\lambda$ for $\lambda = 0.5$.

**Solution:**
1. $G_0^{(1)} = -0.5 + 0.9(2.0) = \mathbf{1.30}$.
2. $G_0^{(2)} = -0.5 + 0.9(-0.5) + 0.81(4.0) = -0.95 + 3.24 = \mathbf{2.29}$.
3. $G_0^{(3)} = G_0 = \mathbf{3.10}$ (and $G_0^{(n)} = 3.10$ for all $n \ge 3$).
4. For $\lambda = 0.5$, weights are $(1-\lambda)=0.5$ on $G_0^{(1)}$, $(1-\lambda)\lambda=0.25$ on $G_0^{(2)}$, and remaining tail weight $\lambda^2 = 0.25$ on $G_0^{(3)}$:
   $$G_0^\lambda = 0.5(1.30) + 0.25(2.29) + 0.25(3.10) = 0.65 + 0.5725 + 0.775 = \mathbf{1.9975}.$$

**Common Mistake:** Stopping the $\lambda$-return sum at $n=3$ with weight $(1-\lambda)\lambda^2 = 0.125$ instead of giving the full remaining tail weight $\lambda^2 = 0.25$ to $G_0$.

### Problem 9.2 — Backward-View Eligibility Trace Update
With $\gamma = 0.9$, $\lambda = 0.8$, $\alpha = 0.2$, the arm visits distinct states $s_0 \to s_1 \to s_2$ with TD errors $\delta_0 = 0.5$, $\delta_1 = -0.2$, $\delta_2 = 1.0$. Using accumulating traces ($e_{-1}=0$, $e_t(s) = \gamma\lambda e_{t-1}(s) + \mathbb{I}[s_t=s]$), compute the total update $\Delta V(s_0)$.

**Solution:**
1. At $t=0$: $e_0(s_0) = 1.0$.
2. At $t=1$: $e_1(s_0) = (0.9)(0.8)(1.0) = 0.72$.
3. At $t=2$: $e_2(s_0) = (0.72)^2 = 0.5184$.
4. Total update:
   $$\Delta V(s_0) = 0.2 \big[ 0.5(1.0) + (-0.2)(0.72) + 1.0(0.5184) \big] = 0.2 [0.5 - 0.144 + 0.5184] = 0.2(0.8744) = \mathbf{0.17488}.$$

**Common Mistake:** Decay-multiplying by $\lambda$ alone instead of $\gamma\lambda = 0.72$.

---

## Module 10: Linear Value Function Approximation

### Problem 10.1 — Radial Basis Function (RBF) Semi-Gradient TD(0) Step
Represent `shoulder_lift` ($q_1 = 0.50\text{ rad}$) and `elbow_flex` ($q_2 = 0.90\text{ rad}$) with two 2D RBFs centered at $c_1 = [0.50, 0.90]^\top$ and $c_2 = [0.00, 0.40]^\top$ with width $\sigma^2 = 0.50$: $\phi_i(q) = \exp\!\left(-\frac{\|q - c_i\|_2^2}{2\sigma^2}\right)$. Currently $w = [2.0, 1.0]^\top$, $\alpha = 0.1$, $\gamma = 0.9$. After stepping, $r = 0.5$ and $\hat{V}(q', w) = 3.0$. Compute $\hat{V}(q, w)$ and the updated weight vector $w'$.

**Solution:**
1. Feature vector at $q = [0.50, 0.90]^\top$:
   - $\|q - c_1\|^2 = 0 \implies \phi_1(q) = e^0 = 1.0$.
   - $\|q - c_2\|^2 = 0.50^2 + 0.50^2 = 0.50 \implies \phi_2(q) = e^{-0.50 / (2 \cdot 0.50)} = e^{-0.5} \approx 0.6065$.
2. Current value: $\hat{V}(q, w) = 2.0(1.0) + 1.0(0.6065) = \mathbf{2.6065}$.
3. TD error: $\delta = r + \gamma \hat{V}(q', w) - \hat{V}(q, w) = 0.5 + 0.9(3.0) - 2.6065 = 3.2 - 2.6065 = 0.5935$.
4. Semi-gradient update $w' = w + \alpha \delta \phi(q)$:
   $$w' = \begin{bmatrix} 2.0 \\ 1.0 \end{bmatrix} + 0.1(0.5935)\begin{bmatrix} 1.0 \\ 0.6065 \end{bmatrix} = \begin{bmatrix} \mathbf{2.0594} \\ \mathbf{1.0360} \end{bmatrix}.$$

**Common Mistake:** Differentiating through the target $\gamma \hat{V}(q', w)$ (which yields the residual gradient, not semi-gradient TD).

### Problem 10.2 — Closed-Form LSTD Solution
Given two transitions with 2-D features $\Phi = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$, $\Phi' = \begin{bmatrix} 0.5 & 0.5 \\ 0 & 1 \end{bmatrix}$, rewards $R = [1, 2]^\top$, and $\gamma = 0.5$ (no regularization), solve $A w = b$ where $A = \Phi^\top(\Phi - \gamma \Phi')$ and $b = \Phi^\top R$.

**Solution:**
1. $\Phi - 0.5 \Phi' = \begin{bmatrix} 0.75 & -0.25 \\ 0 & 0.50 \end{bmatrix}$. Since $\Phi = I_2$, $A = \begin{bmatrix} 0.75 & -0.25 \\ 0 & 0.50 \end{bmatrix}$ and $b = \begin{bmatrix} 1 \\ 2 \end{bmatrix}$.
2. Back-substitution: $0.50 w_2 = 2 \implies w_2 = \mathbf{4.0}$.
3. $0.75 w_1 - 0.25(4.0) = 1 \implies 0.75 w_1 = 2 \implies w_1 = \mathbf{2.6667}$.

**Common Mistake:** Using $\Phi^\top \Phi$ instead of $\Phi^\top (\Phi - \gamma \Phi')$, which solves Monte Carlo regression instead of the TD fixed point.

---

## Module 11: Off-Policy Learning & Deep Q-Networks (DQN)

### Problem 11.1 — Double DQN (DDQN) vs. Vanilla DQN Target
For a next state $s'$ of the SO-101 drawer task ($\gamma = 0.9$, $r = 0$, non-terminal), the online network outputs $Q_\theta(s', \cdot) = [3.1, 3.8, 2.5]$ while the target network outputs $Q_{\theta^-}(s', \cdot) = [3.6, 2.9, 2.4]$. Compute the Bellman target under (a) Vanilla DQN and (b) Double DQN.

**Solution:**
1. **Vanilla DQN:** $y_{\text{DQN}} = 0 + 0.9 \max_a Q_{\theta^-}(s', a) = 0.9(3.6) = \mathbf{3.24}$.
2. **Double DQN:** Online net selects $a^\star = \arg\max_a Q_\theta(s', a) = 1$ (since $3.8$ is max). Target net evaluates $Q_{\theta^-}(s', 1) = 2.9$:
   $$y_{\text{DDQN}} = 0 + 0.9(2.9) = \mathbf{2.61}.$$

**Common Mistake:** Evaluating $Q_\theta(s', a^\star)$ instead of $Q_{\theta^-}(s', a^\star)$ in DDQN, which defeats the decoupling of selection and evaluation.

### Problem 11.2 — Prioritized Experience Replay (PER) Sampling & IS Weight
A buffer of size $N = 3$ has absolute TD errors $|\delta| = [0.2, 1.0, 0.6]$ (plus $\epsilon_p = 0.0$ for simplicity), $\alpha = 1.0$, and importance-sampling exponent $\beta = 0.5$. Compute the sampling probabilities $P(i)$ and normalized IS weights $\tilde{w}_i = w_i / \max_j w_j$.

**Solution:**
1. Sum of priorities: $0.2 + 1.0 + 0.6 = 1.8$.
2. Sampling probabilities: $P = [0.2/1.8,\; 1.0/1.8,\; 0.6/1.8] = [\mathbf{0.1111},\; \mathbf{0.5556},\; \mathbf{0.3333}]$.
3. Unnormalized IS weights $w_i = (N \cdot P(i))^{-\beta}$:
   - $w_1 = (3 \times 0.1111)^{-0.5} = (0.3333)^{-0.5} = \sqrt{3} \approx 1.7321$.
   - $w_2 = (3 \times 0.5556)^{-0.5} = (1.6667)^{-0.5} \approx 0.7746$.
   - $w_3 = (3 \times 0.3333)^{-0.5} = 1.0^{-0.5} = 1.0000$.
4. Normalize by $\max_j w_j = 1.7321$: $\tilde{w} = [\mathbf{1.0000},\; \mathbf{0.4472},\; \mathbf{0.5774}]$.

**Common Mistake:** Forgetting to normalize by $\max_j w_j$, or applying high IS weight to the *most* frequently sampled item (the highest-priority item must get the *smallest* weight to cancel oversampling bias).

---

## Module 12: Model-Based RL, World Models & Sim-to-Real

### Problem 12.1 — Simulation Lemma Worst-Case Value Gap
A MuJoCo model of the SO-101 has per-step total variation / $\ell_1$ transition error $\|\hat{P}(\cdot|s,a) - P(\cdot|s,a)\|_1 \le 0.02$ everywhere, rewards in $[0, 1]$, and $\gamma = 0.90$. What is the Simulation Lemma upper bound on $|\hat{V}^\pi(s_0) - V^\pi(s_0)|$? How does it change if $\gamma = 0.99$?

**Solution:**
1. Bound: $|\hat{V}^\pi - V^\pi| \le \frac{\gamma \varepsilon}{(1-\gamma)^2}$.
2. For $\gamma = 0.90$: $\frac{0.90 \times 0.02}{(0.10)^2} = \frac{0.018}{0.01} = \mathbf{1.80}$.
3. For $\gamma = 0.99$: $\frac{0.99 \times 0.02}{(0.01)^2} = \frac{0.0198}{0.0001} = \mathbf{198.0}$ (over $100\times$ larger!).

**Common Mistake:** Using $(1-\gamma)$ instead of $(1-\gamma)^2$ in the denominator, which misses the quadratic horizon compounding of model errors.

### Problem 12.2 — MCTS Upper Confidence Bound (UCT) Selection
At the root node ($N = 25$ visits) of an SO-101 grasp planner, two child primitives have stats:
- Child A: $Q_A = 0.70$, $N_A = 16$
- Child B: $Q_B = 0.45$, $N_B = 4$
Using UCT score $Q_i + c\sqrt{\frac{\ln N}{N_i}}$ with $c = 1.0$ ($\ln 25 \approx 3.2189$), which child is selected?

**Solution:**
1. Child A: $0.70 + 1.0\sqrt{3.2189 / 16} = 0.70 + \sqrt{0.2012} = 0.70 + 0.4485 = 1.1485$.
2. Child B: $0.45 + 1.0\sqrt{3.2189 / 4} = 0.45 + \sqrt{0.8047} = 0.45 + 0.8971 = \mathbf{1.3471}$.
3. MCTS selects **Child B** to explore.

**Common Mistake:** Using $N_A + N_B$ instead of the parent's visit count $N$ inside $\ln N$, or forgetting to normalize $Q_i$ into $[0,1]$.

---

## Module 13: Policy Search & Policy Gradient Theorem

### Problem 13.1 — Finite-Difference Policy Gradient Estimate
A 2-parameter linear policy $\theta = [0.50, -0.20]^\top$ achieves $J(\theta) = 12.0$ on `SO101SimEnv`. Perturbing each coordinate by $\Delta \theta = 0.01$ yields $J(\theta + [0.01, 0]^\top) = 12.06$ and $J(\theta + [0, 0.01]^\top) = 11.97$. Estimate $\nabla_\theta J(\theta)$ and perform one gradient-ascent step with $\alpha = 0.2$.

**Solution:**
1. Forward finite-difference gradient:
   $$\hat{g}_1 = \frac{12.06 - 12.0}{0.01} = 6.0, \qquad \hat{g}_2 = \frac{11.97 - 12.0}{0.01} = -3.0 \implies \hat{\nabla}_\theta J = \begin{bmatrix} 6.0 \\ -3.0 \end{bmatrix}.$$
2. Gradient ascent update:
   $$\theta' = \begin{bmatrix} 0.50 \\ -0.20 \end{bmatrix} + 0.2 \begin{bmatrix} 6.0 \\ -3.0 \end{bmatrix} = \begin{bmatrix} \mathbf{1.70} \\ \mathbf{-0.80} \end{bmatrix}.$$

**Common Mistake:** Subtracting $\alpha \hat{\nabla} J$ (gradient descent) when maximizing return $J(\theta)$.

### Problem 13.2 — Gaussian Policy Score Function $\nabla_\mu \log \pi_\theta(a \mid s)$
For a 1-D `shoulder_pan` Gaussian policy $\pi_\theta(a \mid s) = \mathcal{N}(\mu_\theta(s) = 0.20,\; \sigma^2 = 0.04)$ ($\sigma = 0.20$), the arm executes action $a = 0.36\text{ rad/step}$. Compute the score $\frac{\partial}{\partial \mu}\log \pi_\theta(a \mid s)$.

**Solution:**
$$\frac{\partial}{\partial \mu} \left[-\frac{(a - \mu)^2}{2\sigma^2} - \ln(\sigma\sqrt{2\pi})\right] = \frac{a - \mu}{\sigma^2} = \frac{0.36 - 0.20}{0.04} = \frac{0.16}{0.04} = \mathbf{+4.0}.$$

**Common Mistake:** Dividing by $\sigma = 0.20$ instead of $\sigma^2 = 0.04$, which under-scales the score by $5\times$.

---

## Module 14: REINFORCE, Baselines & Actor-Critic

### Problem 14.1 — REINFORCE With vs. Without Baseline Update
Continuing Problem 13.2 ($\frac{\partial}{\partial \mu}\log\pi = +4.0$, $\alpha = 0.05$), suppose the return-to-go is $G_t = 10.0$ and the learned critic baseline is $V(s_t) = 11.5$. Compute the parameter step $\Delta \mu$ (a) without a baseline and (b) with baseline $V(s_t)$.

**Solution:**
1. **Without baseline:** $\Delta \mu = 0.05 \times 10.0 \times 4.0 = \mathbf{+2.00}$ (pushes $\mu$ toward $a$, even though $a$ performed worse than average!).
2. **With baseline:** Advantage $\hat{A}_t = G_t - V(s_t) = 10.0 - 11.5 = -1.5$.
   $$\Delta \mu = 0.05 \times (-1.5) \times 4.0 = \mathbf{-0.30}$$
   (correctly pushes $\mu$ *away* from the below-average action $a$).

**Common Mistake:** Thinking subtracting a positive baseline biases the expected gradient—it only reduces variance while keeping $\mathbb{E}[\nabla\log\pi \cdot b(s)] = 0$.

### Problem 14.2 — TD Advantage Actor-Critic (A2C) Step
At $20\text{ Hz}$, the SO-101 transitions $s_t \xrightarrow{r_t = -0.2} s_{t+1}$ ($\gamma = 0.95$) with critic values $V(s_t) = 3.00$, $V(s_{t+1}) = 3.60$. Critic step size $\alpha_v = 0.2$, actor step size $\alpha_\theta = 0.05$, and $\nabla_\theta \log \pi_\theta(a_t \mid s_t) = [-1.0, 2.0]^\top$. Compute the TD error $\delta_t$, updated critic value $V'(s_t)$, and actor update $\Delta \theta$.

**Solution:**
1. TD error: $\delta_t = -0.2 + 0.95(3.60) - 3.00 = -0.2 + 3.42 - 3.00 = \mathbf{+0.22}$.
2. Critic update: $V'(s_t) = 3.00 + 0.2(0.22) = \mathbf{3.044}$.
3. Actor update: $\Delta \theta = 0.05 (0.22) [-1.0, 2.0]^\top = \mathbf{[-0.011,\; +0.022]^\top}$.

**Common Mistake:** Using $V'(s_t)$ inside $\delta_t$ for the actor update instead of computing $\delta_t$ once for both actor and critic.

---

## Module 15: Trust Regions, PPO, TD3 & Soft Actor-Critic

### Problem 15.1 — PPO Clipped Surrogate & GAE Calculation
For two consecutive steps ($r_t$ included in $\delta_t$): $\delta_0 = 1.0$, $\delta_1 = 2.0$, $\gamma = 0.9$, $\lambda = 0.5$ ($\hat{A}_2 = 0$).
1. Compute GAE advantages $\hat{A}_1$ and $\hat{A}_0$.
2. For step $0$, if $\frac{\pi_\theta(a_0|s_0)}{\pi_{\theta_{\text{old}}}(a_0|s_0)} = 1.45$ and $\epsilon_{\text{clip}} = 0.2$, compute PPO's clipped surrogate term $L_0^{\text{CLIP}}$.

**Solution:**
1. GAE backward recursion $\hat{A}_t = \delta_t + \gamma\lambda \hat{A}_{t+1}$ ($\gamma\lambda = 0.45$):
   - $\hat{A}_1 = 2.0 + 0.45(0) = \mathbf{2.00}$.
   - $\hat{A}_0 = 1.0 + 0.45(2.00) = \mathbf{1.90}$.
2. PPO clip ($\hat{A}_0 = 1.90 > 0$, ratio $= 1.45$, $\operatorname{clip}(1.45, 0.8, 1.2) = 1.2$):
   $$L_0^{\text{CLIP}} = \min\big(1.45 \times 1.90,\; 1.20 \times 1.90\big) = \min(2.755,\; 2.280) = \mathbf{2.280}.$$

**Common Mistake:** Clipping the ratio when $\hat{A}_t < 0$ and ratio $< 1 - \epsilon$ in the wrong direction—always take $\min(r_t \hat{A}_t, \operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat{A}_t)$.

### Problem 15.2 — Soft Actor-Critic (SAC) Soft Bellman Backup
In SAC ($\gamma = 0.99$, temperature $\alpha = 0.2$), after $s \xrightarrow{r = 1.5} s'$, the two target critics give $Q_1(s', a') = 8.4$ and $Q_2(s', a') = 8.0$ for a sampled next action $a' \sim \pi(\cdot|s')$ with log-probability $\log \pi(a'|s') = -2.5$. Compute the SAC soft target $y$.

**Solution:**
1. Clipped double-Q minimum: $\min(8.4, 8.0) = 8.0$.
2. Entropy bonus term: $-\alpha \log \pi(a'|s') = -0.2(-2.5) = +0.50$.
3. Soft Bellman target:
   $$y = 1.5 + 0.99 (8.0 + 0.50) = 1.5 + 0.99(8.50) = 1.5 + 8.415 = \mathbf{9.915}.$$

**Common Mistake:** Adding $+\alpha \log \pi$ instead of subtracting $-\alpha \log \pi$ (remember entropy is $-\mathbb{E}[\log \pi] \ge 0$).

---

## Module 16: Imitation Learning, IRL, RLHF & DPO

### Problem 16.1 — Behavior Cloning Compounding Error Bound
An SO-101 Behavior Cloning policy trained on `so101_leader` demos has single-step mistake probability $\epsilon = 0.02$ at $20\text{ Hz}$ over a $T = 50$-step ($2.5\text{ s}$) pick-and-place episode, with maximum step cost $1.0$. Compute the worst-case BC expected total error $O(T^2 \epsilon)$ vs. DAgger's $O(T\epsilon)$ scaling.

**Solution:**
1. **Behavior Cloning:** $J(\pi_{\text{BC}}) - J(\pi^\star) \le T^2 \epsilon = (50)^2 (0.02) = 2500 \times 0.02 = \mathbf{50.0}$.
2. **DAgger:** $J(\pi_{\text{DAgger}}) - J(\pi^\star) \le T \epsilon = 50 \times 0.02 = \mathbf{1.0}$.

**Common Mistake:** Assuming BC error grows linearly as $T\epsilon$—distribution shift makes each early mistake push the arm into unseen states where errors compound quadratically.

### Problem 16.2 — DPO Bradley–Terry Loss & Gradient Weight
For a camera context $x$, the operator prefers trajectory $y_w$ over $y_l$. With $\beta = 0.2$:
- Policy log-probs: $\log \pi_\theta(y_w|x) = -2.0$, $\log \pi_\theta(y_l|x) = -1.5$
- Reference BC log-probs: $\log \pi_{\text{ref}}(y_w|x) = -2.5$, $\log \pi_{\text{ref}}(y_l|x) = -1.0$
Compute the implicit reward margin $z = \beta \big(\log\frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \log\frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)}\big)$, the DPO loss $-\log\sigma(z)$, and the gradient weight $\sigma(-z)$.

**Solution:**
1. Implicit rewards: $\hat{r}_w = 0.2(-2.0 - (-2.5)) = +0.10$; $\hat{r}_l = 0.2(-1.5 - (-1.0)) = -0.10$.
2. Margin: $z = 0.10 - (-0.10) = \mathbf{+0.20}$.
3. Sigmoid: $\sigma(0.20) = \frac{1}{1 + e^{-0.20}} \approx 0.5498$.
4. DPO loss: $-\ln(0.5498) \approx \mathbf{0.5982}$.
5. Gradient weight: $\sigma(-0.20) = 1 - 0.5498 = \mathbf{0.4502}$.

**Common Mistake:** Forgetting to subtract $\log \pi_{\text{ref}}$ inside the DPO margin, which removes the KL anchor to the `so101_leader` reference policy.

---

## Module 17: Multi-Agent Reinforcement Learning (MARL)

### Problem 17.1 — VDN vs. QMIX Monotonic Mixing
Two cooperating SO-101 arms have individual utilities $Q_1 = 2.0$ and $Q_2 = 1.5$.
1. Under **VDN**, what is $Q_{\text{tot}}$?
2. Under **QMIX**, suppose the hypernetwork produces $W_1 = \begin{bmatrix} 0.5 & 0.8 \\ 0.2 & 0.4 \end{bmatrix}$ (after `abs()`), $b_1 = [-0.5, 0.0]$, $W_2 = [1.0, 0.5]^\top$, $b_2 = 0.2$, and hidden activation is $\operatorname{ReLU}$ (for hand calculation). Compute $Q_{\text{tot}}$.

**Solution:**
1. **VDN:** $Q_{\text{tot}} = Q_1 + Q_2 = 2.0 + 1.5 = \mathbf{3.50}$.
2. **QMIX:**
   - First layer $h = \operatorname{ReLU}([2.0, 1.5] W_1 + b_1)$:
     - $h_1 = \operatorname{ReLU}(2.0(0.5) + 1.5(0.2) - 0.5) = \operatorname{ReLU}(1.0 + 0.3 - 0.5) = 0.80$.
     - $h_2 = \operatorname{ReLU}(2.0(0.8) + 1.5(0.4) + 0.0) = \operatorname{ReLU}(1.6 + 0.6) = 2.20$.
   - Output layer: $Q_{\text{tot}} = 0.80(1.0) + 2.20(0.5) + 0.2 = 0.80 + 1.10 + 0.2 = \mathbf{2.10}$.

**Common Mistake:** Allowing negative weights in $W_1$ or $W_2$ (forgetting `abs()`), which breaks $\frac{\partial Q_{\text{tot}}}{\partial Q_i} \ge 0$ and invalidates decentralized $\arg\max$.

### Problem 17.2 — COMA Counterfactual Advantage
In a dual-arm handover, the centralized critic evaluates the joint action $(a_1 = \text{reach}, a_2 = \text{hold})$ as $Q(s, a_1, a_2) = 6.2$. Arm 1 has 2 actions `{reach, wait}` with policy probabilities $\pi_1(\text{reach} \mid \tau_1) = 0.7$, $\pi_1(\text{wait} \mid \tau_1) = 0.3$, and $Q(s, \text{wait}, a_2) = 4.0$. Compute Arm 1's counterfactual advantage $A_1(s, a_1, a_2)$.

**Solution:**
1. Counterfactual baseline (marginalizing only Arm 1's action while holding $a_2$ fixed):
   $$b_1(s, a_2) = 0.7(6.2) + 0.3(4.0) = 4.34 + 1.20 = 5.54.$$
2. Counterfactual advantage:
   $$A_1(s, \text{reach}, a_2) = Q(s, \text{reach}, a_2) - b_1(s, a_2) = 6.20 - 5.54 = \mathbf{+0.66}.$$

**Common Mistake:** Marginalizing over *both* arms' actions instead of holding the other agent's action $a_2$ fixed—holding $a_2$ fixed is what isolates Arm 1's individual credit!

---

[← Back to Course Home](index.md) · [SO-101 Guide](so101-guide.md) · [Proofs Companion](proofs-companion.md)
