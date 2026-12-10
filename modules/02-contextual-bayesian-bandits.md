[Course Home](../index.md) · [SO-101 Guide](../so101-guide.md) · [← Previous: Module 01](01-bandits-regret.md) · [Next: Module 03 →](03-mdps.md)

> **Interactive Lab:** [Launch Notebook (02_contextual_bayesian_bandits.ipynb)](../notebooks/02_contextual_bayesian_bandits.ipynb ':ignore')

# Module 02: Contextual & Bayesian Bandits

> **Source Lecture**: `L02_contextual_bayesian_bandits.pdf` · **Signature SO-101 Task**: **Choosing `wrist_roll` orientation & grasp primitive conditioned on object context from camera**

## Learning Objectives

By the end of this module, you will be able to:
- Explain why single-state Multi-Armed Bandits fail when tabletop observations change and formalize **Contextual Bandits** as a bridge between bandits and full MDPs.
- Define policies $\pi: \mathcal{X} \to \mathcal{A}$ and **contextual regret** against the best policy $\pi^* \in \Pi$, and derive unbiased **importance-weighted** reward estimators.
- Contrast **Contextual Explore & Commit (ETC)** and **$\epsilon$-Greedy** (constant vs. decaying schedules) in terms of exploration efficiency and policy-class dependence.
- Apply **Bayes' Theorem** and **conjugate Gaussian prior–posterior updates** to track reward uncertainty in closed form.
- Implement and compare **Bayesian UCB** and **Thompson Sampling** (probability matching) for camera-conditioned `wrist_roll` and `gripper` grasp selection on the SO-101 arm.

---

## 1. Why This Matters on the Hugging Face SO-101 Arm

In Module 01, we treated grasping as a single-state Multi-Armed Bandit: pick one `gripper` closing preset that works best *on average*. On a real robotics bench, however, the Hugging Face **SO-101 (`so101_follower`)** rarely grasps the same object at the same angle every time. An overhead or wrist-mounted RGB camera observes a **context** $x_t$—for example, a wooden cube aligned with the table, a cylinder rotated at $+45^\circ$, or a thin USB cable lying perpendicular to the jaws.

While the base and pitch joints (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, and `wrist_flex`) move the wrist above the target via inverse kinematics, grasp success hinges on selecting the right **`wrist_roll`** angle ($q_4 \in [-2.74, +2.74]\text{ rad}$) and **`gripper`** closure ($q_5 \in [0.00, +1.75]\text{ rad}$) *conditioned on $x_t$*. A $0.00\text{ rad}$ roll that cleanly pinches an aligned cube will collide end-on with a rotated cylinder, spiking **Feetech STS3215** stall current and knocking the part out of the workspace.

In LeRobot workflows, **Bayesian Bandits** are especially valuable because you rarely start from zero: a handful of human teleoperation demos from **`so101_leader`** or pre-training runs in **`gym_hil`** give an informative prior over which grasp primitives work for each visual context, cutting wasted physical trial-and-error and servo heating on the $12\text{ V}$ follower bus.

---

## 2. Core Theory & Mathematics

### 2.1 Recap: From Multi-Armed Bandits to Contextual Bandits

In a standard **Multi-Armed Bandit (MAB)** (Module 01), there is **one single state** and $K$ arms $a_1, \dots, a_K$ with unknown reward distributions $\nu_i$ and means $\mu_i = \mathbb{E}_{r \sim \nu_i}[r]$. Over $T$ rounds, an agent pulls arm $I_t \in \{1, \dots, K\}$, observes an i.i.d. reward $r_t \sim \nu_{I_t}$ (never observing rewards of untried arms), and aims to minimize regret against the single best arm $\mu^* = \max_i \mu_i$:
- **Greedy** (try each arm once, then commit) can permanently lock onto a suboptimal arm due to lucky initial noise: if arm $a_1$ pays $1$ with probability $0.6$ and $a_2$ pays $1$ with probability $0.4$, observing $(r_1, r_2) = (0, 1)$ occurs with probability $(1 - 0.6) \times 0.4 = 16\%$, causing linear $\Omega(T)$ regret.
- **Explore & Commit (ETC)** explores each arm $N$ times ($N \ll T/K$, or $N = T/K$ as a naive upper cap) and commits to $\hat{i} = \arg\max_i \hat{\mu}_i$. By **Hoeffding's inequality** for bounded rewards $r \in [0, 1]$:
  - *During exploration* (for a fixed arm $i$ with $N$ i.i.d. samples), $|\hat{\mu}_i - \mu_i| \le \sqrt{\frac{\ln(2/\delta)}{2N}}$ holds with probability at least $1 - \delta$ (e.g., $\delta = 0.01 \implies 99\%$ confidence).
  - *During exploitation* (simultaneously across **all** $K$ arms via a union bound), replacing $\delta$ with $\delta/K$ gives $\max_{i \in \{1,\dots,K\}} |\hat{\mu}_i - \mu_i| \le \sqrt{\frac{\ln(2K/\delta)}{2N}}$ with probability $1 - \delta$.
  Writing total regret $\text{Regret}_T \le NK + (T - NK)\cdot 2\sqrt{\frac{\ln(2K/\delta)}{2N}}$, differentiating with respect to $N$, and setting the gradient to zero yields the optimal exploration budget $N^* \propto T^{2/3}$, giving $O(T^{2/3})$ regret (whose per-round average $\text{Regret}_T / T \to 0$ as $T \to \infty$, though slowly).
- **Optimism in the Face of Uncertainty (OFU) / UCB** maintains pull counts $N_t(i)$ and empirical means $\hat{\mu}_t(i)$ at every round, selects the arm with the highest upper confidence bound $\hat{\mu}_t(i) + \sqrt{\frac{\ln(2KT/\delta)}{2N_t(i)}}$ (see also [Wen Sun's CS4789 UCB Note](https://wensun.github.io/CS4789_data/UCB_note_new.pdf)), and achieves $O(\sqrt{KT\ln(KT/\delta)})$ regret—matching the information-theoretic minimax lower bound $\Omega(\sqrt{KT})$ up to logarithmic factors (no MAB algorithm can beat $\Omega(\sqrt{T})$ scaling in the worst case; Lai & Robbins, 1985; Auer et al., 2002).

MABs break down as soon as the *best action depends on the current observation*. **Contextual Bandits (CB)** add a context (state) $x_t \in \mathcal{X}$ before each decision, while keeping rounds independent—actions do not influence future contexts.

### 2.2 Contextual Bandit Interaction Protocol, Policies, and Regret

At each round $t = 0, \dots, T-1$:
1. A new i.i.d. context $x_t \sim \mu$ appears from context space $\mathcal{X}$ (e.g., camera object crop + pose, or in personalized recommendation systems, user profile features such as age, height, weight, and occupation).
2. The agent selects an action $a_t \in \mathcal{A}$ (with $|\mathcal{A}| = K$, e.g., `wrist_roll` primitives or recommended news/movie items) using historical data and $x_t$.
3. The agent observes the context- and action-dependent reward $r_t = r(x_t, a_t)$ (such as grasp success or $0/1$ click-through rate). For theoretical analysis we often begin with **deterministic rewards** $r(x, a)$ because generalizing across the context space $\mathcal{X}$ is already the core challenge; Bayesian formulations in Sections 2.5–2.7 handle stochastic reward noise directly.

Crucially, $x_{t+1} \sim \mu$ **does not depend on $a_t$**—after receiving $r_t$, the next context is drawn freshly i.i.d. from $\mu$. This lack of action-driven state transitions separates contextual bandits from full Markov Decision Processes (Module 03).

```mermaid
flowchart LR
    C["Camera Context x_t ~ mu"] --> P["Policy pi_t(a | x_t)"]
    P -->|"Select a_t in A"| R["SO-101 Grasp: (wrist_roll, gripper)"]
    R -->|"Observe r_t = r(x_t, a_t)"| U["Update Estimator / Posterior"]
    U -->|"Refine pi_{t+1}"| P
```

A **policy** $\pi: \mathcal{X} \to \mathcal{A}$ (or $\Delta(\mathcal{A})$) maps every context/state to an action:
- **Deterministic policy**: $a = \pi(x)$.
- **Stochastic policy**: $a \sim \pi(\cdot \mid x)$, specified by probabilities $\pi(a \mid x) = p(a \mid x)$.

Given a policy class $\Pi$ (finite or parameterized), the **optimal policy** maximizes expected reward under the context distribution $\mu$:
$$\pi^* \in \arg\max_{\pi \in \Pi} \mathbb{E}_{x \sim \mu}\big[r(x, \pi(x))\big]$$

At each iteration $t$, the agent deploys an updated policy $\pi_t$ (note that $\pi_t$ varies with $t$ as data accumulates) and chooses $a_t = \pi_t(x_t)$. The **Contextual Bandit Regret** over $T$ rounds compares always deploying $\pi^*$ against our sequence of learned policies $\{\pi_t\}_{t=0}^{T-1}$:
$$\text{Regret}_T = \sum_{t=0}^{T-1} \mathbb{E}\big[ r(x_t, \pi^*(x_t)) - r(x_t, a_t) \big]$$

### 2.3 Contextual Explore & Commit (ETC) and Importance Weighting

How do we evaluate every policy $\pi \in \Pi$ using data collected from only *one* chosen action $a_t$ per context $x_t$? We use **importance weighting (inverse propensity scoring, IPS)** to build an unbiased reward vector for $x_t$.

**Algorithm (Contextual ETC):**
1. **Explore** for $t = 0, \dots, N-1$:
   - Observe $x_t \sim \mu$, sample $a_t \sim \text{Unif}(\mathcal{A})$ so $p(a_t) = 1/K$, and observe $r_t = r(x_t, a_t)$.
   - Construct the unbiased reward estimator $\hat{r}_t(x_t, \cdot) \in \mathbb{R}^K$ for every action $a \in \mathcal{A}$:
     $$\hat{r}_t(x_t, a) = \frac{r_t \cdot \mathbb{I}[a_t = a]}{p(a_t)} = K \cdot r_t \cdot \mathbb{I}[a_t = a]$$
2. **Policy Optimization (Empirical Risk Minimization)**: Compute the empirical best policy
   $$\hat{\pi} \in \arg\max_{\pi \in \Pi} \frac{1}{N} \sum_{t=0}^{N-1} \hat{r}_t\big(x_t, \pi(x_t)\big)$$
3. **Commit** for $t = N, \dots, T-1$: observe $x_t$ and execute $a_t = \hat{\pi}(x_t)$.

**Why is $\hat{r}_t$ unbiased?** An estimator $\hat{\theta}$ is unbiased if $\text{bias}(\hat{\theta}) \triangleq \mathbb{E}[\hat{\theta}] - \theta = 0$ (centered at the true parameter). Taking expectation over $a_t \sim p$:
$$\mathbb{E}_{a_t \sim p}\!\left[\frac{r(x_t, a_t) \cdot \mathbb{I}[a_t = a]}{p(a_t)}\right] = p(a) \cdot \frac{r(x_t, a)}{p(a)} + \sum_{a' \neq a} p(a') \cdot 0 = r(x_t, a)$$
Dividing by $p(a_t)$ cancels the sampling asymmetry—even when $p(\cdot \mid x_t)$ is non-uniform—so $\hat{r}_t(x_t, a)$ is centered on the true reward $r(x_t, a)$ for every candidate action $a$.

**Regret Theorem & Policy-Class Complexity ($\Pi$):**
Unlike stateless MABs, contextual regret depends explicitly on the complexity (size $|\Pi|$) of the policy class $\Pi$. Assume $r(x, a) \in [0, 1]$ and uniform exploration $p(a) = 1/K$. For any fixed $\pi \in \Pi$, the IPS score $\hat{r}_t(x_t, \pi(x_t))$ lies in $[0, K]$ and has second moment $\mathbb{E}[\hat{r}_t(x_t, \pi(x_t))^2] \le K$. Applying Hoeffding's inequality and a union bound over all $|\Pi|$ policies, with probability at least $1 - \delta$:
$$\forall \pi \in \Pi, \qquad \left|\frac{1}{N}\sum_{t=0}^{N-1} \hat{r}_t\big(x_t, \pi(x_t)\big) - \mathbb{E}_{x \sim \mu}\big[r(x, \pi(x))\big]\right| \le K \sqrt{\frac{\ln(2|\Pi|/\delta)}{2N}}$$
(Using Bernstein's inequality instead of Hoeffding sharpens the leading range factor $K$ to $\sqrt{2K \ln(2|\Pi|/\delta)/N} + \frac{2K\ln(2|\Pi|/\delta)}{3N}$, because the variance is $O(K)$ rather than $O(K^2)$.) Bounding commit-phase suboptimality by twice the uniform estimation error gives:
$$\text{Regret}_T \le N + (T - N) \cdot 2\,\varepsilon_{\text{est}}(N)$$
Balancing $N$ against $T\,\varepsilon_{\text{est}}(N)$ via the Bernstein bound yields $N^* \asymp \big(K \ln(|\Pi|/\delta)\big)^{1/3} T^{2/3}$ and total regret:
$$\text{Regret}_T = \tilde{O}\!\Big(\big(K \ln |\Pi|\big)^{1/3} T^{2/3}\Big)$$
(or $O\!\big(K^{2/3}(\ln|\Pi|)^{1/3}T^{2/3}\big)$ under the coarser Hoeffding bound). Larger policy classes $\Pi$ (e.g., $|\Pi| = K^{|\mathcal{X}|}$ for tabular policies or covering numbers for continuous neural policies) increase $\ln |\Pi|$, requiring more exploration rounds to avoid overfitting noisy rewards. Note also that achieving the optimal $\tilde{O}(\sqrt{K T \ln |\Pi|})$ minimax rate requires adaptive exploration rather than a single explore-then-commit split (Langford & Zhang, 2007; Agarwal et al., 2014).

> [!WARNING]
> **Importance-Weighting Edge Cases (Overlap & Variance):** Unbiasedness strictly requires **positivity (overlap)**: $p(a \mid x) > 0$ for every action $a$ that $\pi^*(x)$ might select; if an arm is given zero probability, IPS can never recover its reward. Conversely, if $p(a \mid x)$ is tiny, $\hat{r}_t$ suffers variance $\propto 1/p(a \mid x)$, motivating **self-normalized IPS (SNIPS)**, weight clipping, or **doubly robust (DR)** estimators that subtract a learned reward baseline.

### 2.4 Contextual $\epsilon$-Greedy (Constant vs. Decaying $\epsilon$)

Instead of committing permanently after $N$ rounds, **Contextual $\epsilon$-Greedy** interleaves exploration and exploitation at every step $t = 0, \dots, T-1$:
1. Observe context $x_t \sim \mu$.
2. Sample action $a_t$ from the mixture distribution:
   $$p_t(\cdot \mid x_t) = (1 - \epsilon_t)\,\delta\big(\pi_t(x_t)\big) + \epsilon_t\,\text{Unif}(\mathcal{A})$$
   where $\delta(\cdot)$ is the **Dirac delta** point mass placing probability $1$ on the current greedy action $\pi_t(x_t)$ (and $0$ elsewhere). Equivalently, $p_t(a \mid x_t) = (1 - \epsilon_t)\mathbb{I}[a = \pi_t(x_t)] + \frac{\epsilon_t}{K}$.
   - $\epsilon_t = 0 \implies$ pure exploitation.
   - $\epsilon_t = 1 \implies$ uniform exploration across $\mathcal{A}$.
3. Observe $r_t = r(x_t, a_t)$, build the unbiased importance-weighted estimate $\hat{r}_t(x_t, a) = \frac{r_t \cdot \mathbb{I}[a_t = a]}{p_t(a_t \mid x_t)}$, and update $\pi_{t+1} \in \arg\max_{\pi \in \Pi} \sum_{s=0}^{t} \hat{r}_s(x_s, \pi(x_s))$.

**Constant vs. Decaying $\epsilon$ (and Variance Trade-off):**
- A **constant** $\epsilon > 0$ keeps pulling uniformly random arms with probability $\epsilon$ forever, suffering **linear regret** $\Omega(\epsilon T)$.
- **Gradually decaying** $\epsilon_t$ (specifically $\epsilon_t \propto t^{-1/3}$) balances the per-round exploration penalty $\epsilon_t$ against the IPS estimation error $\tilde{O}\!\big(\sqrt{K \ln |\Pi| / (t \epsilon_t)}\big)$, achieving sublinear $\tilde{O}\!\big((K \ln |\Pi|)^{1/3} T^{2/3}\big)$ regret (Langford & Zhang, 2007, *Epoch-Greedy*) while adapting continuously as new contexts arrive.
- **Two practical limitations**: (i) as $\epsilon_t \to 0$, non-greedy propensities $p_t(a \mid x_t) = \epsilon_t / K$ shrink, amplifying IPS variance by $K / \epsilon_t$; (ii) $\epsilon$-greedy explores **blindly** with uniform probability $\epsilon_t / K$, wasting physical attempts on arms already known to fail.

In industry, contextual bandit algorithms with randomized exploration and IPS/doubly-robust updates powered production personalization engines such as Microsoft's [Azure Cognitive Services Personalizer](https://azure.microsoft.com/en-us/products/cognitive-services/personalizer/) (scheduled for retirement in October 2026) and large-scale news/ad ranking systems (Li et al., 2010).

### 2.5 Bayes' Theorem and Bayesian Bandits

Frequentist algorithms (ETC, Hoeffding UCB) make minimal assumptions on the reward distributions $\nu_i$ and rely on worst-case concentration bounds. **Bayesian Bandits** instead take a probabilistic modeling approach:
1. Encode prior domain knowledge about unknown reward parameters $\theta$ as a **prior distribution** $p(\theta)$.
2. Observe data $\mathcal{D} = h_t$ (history of contexts, actions, and rewards) under a **likelihood** model $p(\mathcal{D} \mid \theta)$.
3. Update beliefs using **Bayes' Theorem**:
   $$p(\theta \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \theta)\, p(\theta)}{p(\mathcal{D})} \propto p(\mathcal{D} \mid \theta)\, p(\theta)$$
   where $p(\mathcal{D}) = \int p(\mathcal{D} \mid \theta')\,p(\theta')\,d\theta'$ is the marginal likelihood (evidence), and $p(\theta \mid \mathcal{D})$ is the **posterior distribution**.

Under this prior $p(\theta)$, we evaluate algorithms via **Bayesian regret** (expected regret averaged over parameter draws $\theta \sim p(\theta)$):
$$\text{BayesRegret}_T = \mathbb{E}_{\theta \sim p(\cdot)}\!\left[\sum_{t=0}^{T-1} \big(r_\theta(x_t, \pi_\theta^*(x_t)) - r_\theta(x_t, a_t)\big)\right]$$
We use the posterior directly to balance exploration and exploitation via **Bayesian UCB** or **Thompson Sampling**.

### 2.6 Gaussian Bayesian Bandits (Conjugate Prior–Posterior Update)

Suppose each arm $i \in \{1, \dots, K\}$ (or each context–arm pair $(x, i)$) generates rewards from a Gaussian likelihood with unknown mean $\mu(i)$ and known observation variance $\sigma_{\text{obs}}^2$:
$$r \mid \mu(i) \sim \mathcal{N}\big(\mu(i),\, \sigma_{\text{obs}}^2\big)$$
Because the Gaussian distribution is **conjugate** to itself, placing a Gaussian prior $\mu(i) \sim \mathcal{N}\big(\mu_0(i),\, \sigma_0^2(i)\big)$—often $\mathcal{N}(0, 1)$ when uninformative—guarantees that the posterior after any history $h_t$ remains an exact Gaussian $\mathcal{N}\big(\mu_t(i),\, \sigma_t^2(i)\big)$. Multiplying the prior by the product over all timesteps $s \le t$ that selected action $i$:
$$p(\mu(i) \mid h_t) \propto p(\mu(i)) \prod_{s \le t:\, a_s = i} \mathcal{N}\big(r_s \mid \mu(i), \sigma_{\text{obs}}^2\big) \propto \exp\!\left(-\frac{(\mu(i) - \mu_0(i))^2}{2\sigma_0^2(i)} - \sum_{s \le t:\, a_s = i} \frac{(r_s - \mu(i))^2}{2\sigma_{\text{obs}}^2}\right)$$

Let $n_t(i) = \sum_{s \le t} \mathbb{I}[a_s = i]$ be the pull count for arm $i$. Expanding the quadratic in $\mu(i)$ and **completing the square** collects the $\mu(i)^2$ coefficient as the posterior precision and the linear $\mu(i)$ coefficient as precision times posterior mean—giving the closed-form **conjugate Gaussian update** (**precisions add!**):
$$\frac{1}{\sigma_t^2(i)} = \frac{1}{\sigma_0^2(i)} + \frac{n_t(i)}{\sigma_{\text{obs}}^2}, \qquad \mu_t(i) = \sigma_t^2(i) \left( \frac{\mu_0(i)}{\sigma_0^2(i)} + \frac{\sum_{s \le t:\, a_s = i} r_s}{\sigma_{\text{obs}}^2} \right)$$

For the standard unit-variance case $\mu_0(i) = 0,\, \sigma_0^2(i) = 1$ and $\sigma_{\text{obs}}^2 = 1$, this simplifies directly to:
$$\sigma_t^2(i) = \frac{1}{1 + n_t(i)}, \qquad \mu_t(i) = \frac{\sum_{s \le t:\, a_s = i} r_s}{1 + n_t(i)}$$
And sequentially on a single new observation $r_t$ for arm $a_t = i$ (by exchangeability, sequential updates in any order produce the exact same posterior as the batch update above):
$$\sigma_t^2(i) = \left(\frac{1}{\sigma_{t-1}^2(i)} + \frac{1}{\sigma_{\text{obs}}^2}\right)^{-1}, \qquad \mu_t(i) = \sigma_t^2(i)\left(\frac{\mu_{t-1}(i)}{\sigma_{t-1}^2(i)} + \frac{r_t}{\sigma_{\text{obs}}^2}\right)$$

> [!TIP]
> **Scaling to Continuous Contexts (Bayesian Linear Regression / LinTS):** For finite context bins (e.g., object classes), we maintain one $(\mu_t, \sigma_t^2)$ posterior per context–arm pair $(x, i)$. For continuous camera features $\phi(x) \in \mathbb{R}^d$, **contextual Bayesian linear regression** models $r(x, i) = w_i^\top \phi(x) + \varepsilon$ ($\varepsilon \sim \mathcal{N}(0, \sigma_{\text{obs}}^2)$) with multivariate Gaussian prior $w_i \sim \mathcal{N}(\hat{w}_{0,i}, \Lambda_{0,i}^{-1})$. After observing $(x_s, r_s)$ on arm $i$, the exact posterior is $w_i \mid h_t \sim \mathcal{N}(\hat{w}_{t,i}, \Lambda_{t,i}^{-1})$ with:
> $$\Lambda_{t,i} = \Lambda_{0,i} + \frac{1}{\sigma_{\text{obs}}^2}\sum_{s \le t:\, a_s = i} \phi(x_s)\phi(x_s)^\top, \qquad b_{t,i} = \Lambda_{0,i}\hat{w}_{0,i} + \frac{1}{\sigma_{\text{obs}}^2}\sum_{s \le t:\, a_s = i} r_s \phi(x_s), \qquad \hat{w}_{t,i} = \Lambda_{t,i}^{-1} b_{t,i}$$
> For a new context $x_t$, the predictive reward distribution for arm $i$ is $\mathcal{N}\big(\hat{w}_{t,i}^\top \phi(x_t),\, \phi(x_t)^\top \Lambda_{t,i}^{-1}\phi(x_t)\big)$.

**Model-Misspecification Edge Cases:**
- **Overconfident wrong prior ($\sigma_0^2 \ll \sigma_{\text{obs}}^2$)**: A tiny $\sigma_0^2$ acts like $n_{\text{pseudo}} = \sigma_{\text{obs}}^2 / \sigma_0^2$ fake initial pulls, starving an optimal arm initialized low or forcing repeated failures before a bad arm's high mean is pulled down.
- **Misspecified observation variance $\sigma_{\text{obs}}^2$**: Setting $\sigma_{\text{obs}}^2$ far smaller than true sensor/grasp noise collapses $\sigma_t^2$ prematurely; setting it too large slows adaptation.

### 2.7 Bayesian UCB and Thompson Sampling

With a Gaussian posterior $\mathcal{N}\big(\mu_{t-1}(i), \sigma_{t-1}^2(i)\big)$ for each arm given context $x_t$, **confidence is measured directly by the posterior standard deviation $\sigma_{t-1}(i)$**. Notice that picking *purely* by highest standard deviation ($\arg\max_i \sigma_{t-1}(i)$) would only explore and never exploit high-mean arms; instead, we combine posterior mean and uncertainty via two principled rules:

1. **Bayesian UCB (Upper Confidence Bound)**:
   Pick the arm maximizing a high posterior quantile (mean plus $\beta_t$ standard deviations, e.g., $\beta_t = \sqrt{2\ln(t + 2)}$ or the Gaussian quantile $\Phi^{-1}(1 - 1/(t \ln^c T))$; Kaufmann et al., 2012):
   $$a_t = \arg\max_{i \in \{1,\dots,K\}} \Big( \mu_{t-1}(i) + \beta_t \, \sigma_{t-1}(i) \Big)$$
   Untried or noisy arms have larger $\sigma_{t-1}(i)$, creating an optimistic bonus that shrinks as $1/\sqrt{n_{t-1}(i)}$ and yields $O(\sqrt{KT\ln T})$ worst-case ($O(\ln T)$ gap-dependent) regret when priors are well-specified.

2. **Thompson Sampling (Probability Matching)** (Thompson, 1933):
   **Probability matching** selects each arm $i$ with probability equal to the posterior probability that $i$ is optimal given $h_{t-1}$:
   $$\pi_t(i \mid h_{t-1}) = \mathbb{P}\!\left( \mu(i) = \max_{j} \mu(j) \;\middle|\; h_{t-1} \right)$$
   Computing that multi-dimensional integral explicitly is intractable. **Thompson Sampling** achieves exact probability matching *without* computing any integral, in four steps for each round $t = 0, \dots, T-1$:
   1. **Sample** a plausible mean independently from each arm's posterior: $\tilde{\mu}_t(i) \sim \mathcal{N}\big(\mu_{t-1}(i),\, \sigma_{t-1}^2(i)\big)$ for $i = 1, \dots, K$ (or $\tilde{w}_i \sim \mathcal{N}(\hat{w}_{t-1,i}, \Lambda_{t-1,i}^{-1})$ in Linear TS).
   2. **Act** greedily with respect to the samples: $a_t = \arg\max_{i \in \{1,\dots,K\}} \tilde{\mu}_t(i)$.
   3. **Observe** reward $r_t$.
   4. **Update** the posterior $p(\mu_t(a_t), \sigma_t^2(a_t) \mid r_t)$ for the chosen arm via Bayes' rule (unpulled arms remain unchanged).

Thompson Sampling is naturally optimistic in the face of uncertainty: an uncertain arm with wide $\sigma_{t-1}(i)$ frequently generates high tail samples $\tilde{\mu}_t(i)$ and wins the $\arg\max$, while a clearly inferior arm with low $\mu_{t-1}(i)$ and tight $\sigma_{t-1}(i)$ almost never wins. Formally, Thompson Sampling attains $O(\sqrt{KT \ln K})$ Bayesian regret (Russo & Van Roy, 2014), $O(\sqrt{KT \ln T})$ frequentist worst-case regret (Agrawal & Goyal, 2012, 2013), and $\tilde{O}(d\sqrt{T})$ regret for $d$-dimensional **Linear Thompson Sampling (LinTS)** (Agrawal & Goyal, 2013).

**Beyond Gaussians & Beyond Bandits:**
- **Beta-Bernoulli Thompson Sampling (for $0/1$ grasp or CTR outcomes)**: When rewards are binary $r_t \in \{0, 1\}$ with unknown success probability $p_i \sim \text{Beta}(\alpha_0(i), \beta_0(i))$, sampling $\tilde{p}_i \sim \text{Beta}(\alpha_{t-1}(i), \beta_{t-1}(i))$ and updating $\alpha_t(a_t) = \alpha_{t-1}(a_t) + r_t$, $\beta_t(a_t) = \beta_{t-1}(a_t) + (1 - r_t)$ gives exact conjugate probability matching for non-Gaussian binary feedback.
- **From Reward Posteriors to $Q$-Function Posteriors in MDPs**: In sequential MDPs where states depend on previous actions, replacing the reward posterior with a posterior distribution over action-values $Q(s, a)$ turns Thompson Sampling into **Posterior Sampling for RL (PSRL)** and **Bootstrapped / Thompson DQN** (Module 11).

```mermaid
flowchart TD
    Post["Posterior N(mu_{t-1}(i), sigma^2_{t-1}(i)) given x_t"] --> BUCB["Bayesian UCB: a_t = argmax_i (mu + beta_t * sigma)"]
    Post --> TS["Thompson Sampling: sample mu_tilde(i) ~ N(mu, sigma^2), a_t = argmax_i mu_tilde(i)"]
    BUCB --> Exec["Execute (wrist_roll, gripper) on SO-101, observe r_t"]
    TS --> Exec
    Exec -->|"Conjugate Bayes Update"| Post
```

---

## 3. Worked SO-101 Examples

### Example 1 — SO-101 Problem Formulation: Camera-Conditioned `wrist_roll` Grasp Selection

Consider a tabletop bin-picking setup with a physical `so101_follower` (or `SO101SimEnv` with an overhead camera detector):
- **Context $x_t \in \mathcal{X}$**: Visual object descriptor extracted before the grasp attempt—object category and principal axis orientation `(class, theta_obj)`, discretized into 4 recurring contexts: `cube_0deg`, `cylinder_45deg`, `cable_90deg`, and `cube_neg45deg`. Contexts arrive i.i.d. as parts are dropped onto the mat.
- **Arm positioning (fixed IK sub-routine)**: Given detected object center $(x_{\text{obj}}, y_{\text{obj}}, z_{\text{obj}})$, an IK solver moves `shoulder_pan` ($q_0$), `shoulder_lift` ($q_1$), `elbow_flex` ($q_2$), and `wrist_flex` ($q_3$) to hover $25\text{ mm}$ above the object with the wrist pointing downward.
- **Bandit Actions $a_t \in \mathcal{A}$ ($K = 5$)**: Discrete `(wrist_roll, gripper)` grasp primitives pairing roll angle $q_4 \in \{-1.57, -0.79, 0.00, +0.79, +1.57\}\text{ rad}$ with jaw closing angle $q_5 \in \{0.35, 0.55, 0.45, 0.55, 0.35\}\text{ rad}$.
- **Reward $r(x_t, a_t)$**: Lift-and-hold outcome minus Feetech STS3215 effort penalty:
  $$r_t = \mathbb{I}[\text{object lifted } > 4\text{ cm}] - 0.15\,\max\!\left(0, \frac{\tau_{\text{load}} - 550}{450}\right) + \varepsilon_t$$
  where $\tau_{\text{load}} \in [0, 1000]$ is normalized `gripper` servo load and $\varepsilon_t \sim \mathcal{N}(0, 0.15^2)$ captures sensor/friction noise.
- **Hardware Constraints**: $q_4 \in [-2.74, +2.74]\text{ rad}$, $q_5 \in [0.00, +1.75]\text{ rad}$, end-effector $z_{\text{ee}} \ge 0.015\text{ m}$ (tabletop safety floor), and radial reach $r \le 0.46\text{ m}$.

---

### Example 2 — Step-by-Step Numerical Walkthrough

Suppose the camera detects $x_t = \text{cylinder\_0deg}$, and we evaluate $K = 3$ candidate `wrist_roll` actions: $a_0$ ($q_4 = 0.00\text{ rad}$, jaw aligned across the cylinder), $a_1$ ($q_4 = +0.79\text{ rad}$, diagonal), and $a_2$ ($q_4 = +1.57\text{ rad}$, jaw along cylinder length).

#### Part A: Contextual $\epsilon$-Greedy Importance-Weighted Estimate
At round $t$, suppose the current policy predicts $\pi_t(x_t) = a_1$, and we use $\epsilon_t = 0.30$:
- Action probabilities under $p_t(\cdot \mid x_t) = (1 - \epsilon_t)\delta(a_1) + \epsilon_t\text{Unif}(\mathcal{A})$:
  $$p_t(a_1 \mid x_t) = 0.70 + \frac{0.30}{3} = 0.80, \qquad p_t(a_0 \mid x_t) = p_t(a_2 \mid x_t) = \frac{0.30}{3} = 0.10$$
- Suppose exploration fires and the SO-101 executes $a_0$ ($q_4 = 0.00\text{ rad}$, $q_5 = 0.45\text{ rad}$), lifting the cylinder cleanly for reward $r_t = 0.92$.
- The unbiased importance-weighted reward vector is:
  $$\hat{r}_t(x_t, a_0) = \frac{0.92}{0.10} = 9.20, \qquad \hat{r}_t(x_t, a_1) = 0, \qquad \hat{r}_t(x_t, a_2) = 0$$
  Notice why $1/p_t$ is required: because $a_0$ was chosen only $10\%$ of the time, scaling by $10\times$ keeps $\mathbb{E}[\hat{r}_t(x_t, a_0)] = 0.10 \times (r(x_t, a_0)/0.10) = r(x_t, a_0)$ unbiased.

#### Part B: Conjugate Gaussian Update, Bayesian UCB, and Thompson Sampling
Now model each arm's expected reward under $x_t$ with prior $\mathcal{N}(\mu_0, \sigma_0^2) = \mathcal{N}(0.50, 0.25)$ ($\sigma_0 = 0.50$) and observation variance $\sigma_{\text{obs}}^2 = 0.10$. Arm $a_0$ is pulled twice for this context and yields $r_1 = 0.90$, then $r_2 = 0.80$:

1. **After pull 1 ($r_1 = 0.90$)**:
   $$\frac{1}{\sigma_1^2(a_0)} = \frac{1}{0.25} + \frac{1}{0.10} = 4 + 10 = 14 \implies \sigma_1^2(a_0) = \frac{1}{14} \approx 0.0714,\quad \sigma_1(a_0) \approx 0.2673$$
   $$\mu_1(a_0) = \frac{1}{14}\left(4 \cdot 0.50 + 10 \cdot 0.90\right) = \frac{11}{14} \approx 0.7857$$

2. **After pull 2 ($r_2 = 0.80$)**:
   $$\frac{1}{\sigma_2^2(a_0)} = 14 + 10 = 24 \implies \sigma_2^2(a_0) = \frac{1}{24} \approx 0.0417,\quad \sigma_2(a_0) \approx 0.2041$$
   $$\mu_2(a_0) = \frac{1}{24}\left(11.0 + 10 \cdot 0.80\right) = \frac{19}{24} \approx 0.7917$$

3. **Bayesian UCB ($\beta = 2.0$) vs. untried arm $a_1$ ($\mu_0 = 0.50, \sigma_0 = 0.50$)**:
   $$\text{UCB}_{\text{Bayes}}(a_0) = 0.7917 + 2.0(0.2041) = 1.1999, \qquad \text{UCB}_{\text{Bayes}}(a_1) = 0.5000 + 2.0(0.5000) = 1.5000$$
   Bayesian UCB selects $a_1$ next because its large posterior standard deviation ($0.5000$) outweighs $a_0$'s higher mean.

4. **Thompson Sampling realization**:
   Draw $\tilde{\mu}(a_0) \sim \mathcal{N}(0.7917, 0.0417)$, $\tilde{\mu}(a_1) \sim \mathcal{N}(0.50, 0.25)$, $\tilde{\mu}(a_2) \sim \mathcal{N}(0.50, 0.25)$. If the draws are $(\tilde{\mu}_0, \tilde{\mu}_1, \tilde{\mu}_2) = (0.84, 0.91, 0.32)$, Thompson Sampling selects $a_1$—exploring $a_1$ naturally via its wider upper tail while ignoring $a_2$'s bad sample.

---

### Example 3 — Runnable Python Implementation on SO-101 Grasp Contexts

Save and run this standalone NumPy script to benchmark **Contextual ETC**, **Decaying $\epsilon$-Greedy**, **Bayesian UCB**, and **Gaussian Thompson Sampling** on the 6-DOF SO-101 grasp task using exact joint names and hardware bounds from the [SO-101 Guide](../so101-guide.md):

```python
import numpy as np

JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]
JOINT_LOW = np.array([-1.92, -1.75, -1.69, -1.66, -2.74, 0.00])
JOINT_HIGH = np.array([1.92, 1.75, 1.69, 1.66, 2.74, 1.75])

# Candidate (wrist_roll, gripper) grasp primitives in radians
PRIMITIVES = [
    (-1.57, 0.35),  # arm 0: -90 deg roll, tight pinch (cables)
    (-0.79, 0.55),  # arm 1: -45 deg roll, medium pinch
    ( 0.00, 0.45),  # arm 2:   0 deg roll, cube grasp
    ( 0.79, 0.55),  # arm 3: +45 deg roll, medium pinch
    ( 1.57, 0.35),  # arm 4: +90 deg roll, tight pinch
]
CONTEXTS = ["cube_0deg", "cylinder_45deg", "cable_90deg", "cube_neg45deg"]

# True expected grasp reward (lift success minus STS3215 load cost)
TRUE_REWARD = np.array([
    [0.25, 0.55, 0.92, 0.55, 0.25],  # cube_0deg      -> optimal: arm 2
    [0.20, 0.45, 0.60, 0.90, 0.40],  # cylinder_45deg -> optimal: arm 3
    [0.88, 0.50, 0.22, 0.50, 0.84],  # cable_90deg    -> optimal: arm 0
    [0.40, 0.91, 0.58, 0.42, 0.20],  # cube_neg45deg  -> optimal: arm 1
])


def so101_grasp_step(rng: np.random.Generator, ctx_idx: int, arm_idx: int, obs_std: float = 0.15):
    """Clamp joint command to SO-101 limits and return noisy grasp reward."""
    wrist_roll, gripper_cmd = PRIMITIVES[arm_idx]
    q_cmd = np.clip([0.12, 0.42, 0.72, 0.48, wrist_roll, gripper_cmd], JOINT_LOW, JOINT_HIGH)
    reward = float(np.clip(TRUE_REWARD[ctx_idx, arm_idx] + rng.normal(0.0, obs_std), 0.0, 1.2))
    return reward, q_cmd


def run_contextual_bandit(algo: str, T: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    n_ctx, n_arms = TRUE_REWARD.shape
    n_pulls = np.zeros((n_ctx, n_arms))
    sum_r = np.zeros((n_ctx, n_arms))
    iw_sum = np.zeros((n_ctx, n_arms))
    iw_cnt = np.zeros((n_ctx, n_arms))

    # Conjugate Gaussian prior N(0.5, 0.25) with known noise variance 0.15^2 = 0.0225
    mu0, var0, var_obs = 0.5, 0.25, 0.0225
    post_mu = np.full((n_ctx, n_arms), mu0)
    post_var = np.full((n_ctx, n_arms), var0)

    cum_regret = 0.0
    N_etc = 160

    for t in range(T):
        c = int(rng.integers(0, n_ctx))
        if algo == "etc":
            if t < N_etc:
                probs = np.ones(n_arms) / n_arms
                a = int(rng.choice(n_arms, p=probs))
            else:
                a = int(np.argmax(iw_sum[c] / np.maximum(1.0, iw_cnt[c])))
                probs = None
        elif algo == "eps_greedy":
            eps = min(1.0, 1.0 / ((t + 1) ** (1.0 / 3.0)))
            means = np.where(n_pulls[c] > 0, sum_r[c] / np.maximum(1.0, n_pulls[c]), mu0)
            greedy_a = int(np.argmax(means))
            probs = np.full(n_arms, eps / n_arms)
            probs[greedy_a] += 1.0 - eps
            a = int(rng.choice(n_arms, p=probs))
        elif algo == "bayes_ucb":
            beta = np.sqrt(2.0 * np.log(t + 2.0))
            a = int(np.argmax(post_mu[c] + beta * np.sqrt(post_var[c])))
            probs = None
        elif algo == "thompson":
            draws = rng.normal(post_mu[c], np.sqrt(post_var[c]))
            a = int(np.argmax(draws))
            probs = None
        else:
            raise ValueError(f"Unknown algorithm: {algo}")

        r, _ = so101_grasp_step(rng, c, a)
        cum_regret += float(np.max(TRUE_REWARD[c]) - TRUE_REWARD[c, a])

        n_pulls[c, a] += 1
        sum_r[c, a] += r
        if probs is not None:
            iw_sum[c, a] += r / probs[a]
            iw_cnt[c, a] += 1.0 / probs[a]
        post_var[c, a] = 1.0 / (1.0 / var0 + n_pulls[c, a] / var_obs)
        post_mu[c, a] = post_var[c, a] * (mu0 / var0 + sum_r[c, a] / var_obs)

    if algo == "etc":
        policy = [int(np.argmax(iw_sum[c] / np.maximum(1.0, iw_cnt[c]))) for c in range(n_ctx)]
    elif algo == "eps_greedy":
        policy = [int(np.argmax(sum_r[c] / np.maximum(1.0, n_pulls[c]))) for c in range(n_ctx)]
    else:
        policy = [int(np.argmax(post_mu[c])) for c in range(n_ctx)]
    return cum_regret, policy


if __name__ == "__main__":
    for name in ["etc", "eps_greedy", "bayes_ucb", "thompson"]:
        reg_42, learned = run_contextual_bandit(name, T=1000, seed=42)
        regs = [run_contextual_bandit(name, T=1000, seed=s)[0] for s in range(20)]
        print(
            f"{name:10s} | seed42={reg_42:6.2f} | "
            f"20-seed mean={np.mean(regs):5.2f} +/- {np.std(regs):4.2f} | policy={learned}"
        )
```

---

### Example 4 — Algorithm Comparison & Real-World LeRobot Deployment

Running the benchmark above over $T = 1000$ tabletop grasps across 20 random seeds produces:

| Algorithm | Seed 42 Regret | 20-Seed Mean Regret | Exploration Mechanism | SO-101 Hardware Impact |
| :--- | :---: | :---: | :--- | :--- |
| **Contextual ETC** (`N=160`) | `72.03` | `61.18 ± 5.10` | Uniform random for $N$ rounds, then fixed commit | High early drop rate; cannot recover if commit picks a near-tie arm |
| **Decaying $\epsilon$-Greedy** | `63.40` | `63.87 ± 6.38` | Undirected uniform jitter ($\epsilon_t = t^{-1/3}$) | Keeps attempting known bad rolls forever, stressing `gripper` |
| **Bayesian UCB** | `14.87` | `14.73 ± 1.74` | Deterministic posterior quantile ($\mu + \beta_t \sigma$) | Rapidly prunes bad rolls; deterministic given history |
| **Thompson Sampling** | `10.29` | `13.72 ± 3.05` | Stochastic posterior sampling (probability matching) | Lowest regret (~$4.5\times$ less loss); resilient to delayed updates |

**Bridging directly to LeRobot (`so101_leader`, `gym_hil`, & `so101_follower`):**
1. **Warm-start priors from teleoperation**: Collect 15–20 human grasps with `so101_leader` in LeRobot, record which `wrist_roll` angles succeeded per object type, and initialize $(\mu_0, \sigma_0^2)$ around those empirical means instead of a blind $\mathcal{N}(0, 1)$ prior.
2. **Sim-to-real in `gym_hil`**: Use a lightweight vision classifier (or YOLO/AprilTag angle detector) as context $x_t$ in `gym_hil`, letting Thompson Sampling filter out collision-prone `wrist_roll` orientations in MuJoCo before touching physical hardware.
3. **Online physical fine-tuning**: On `so101_follower`, Thompson Sampling updates the posterior after each grasp in microseconds—zero GPU backward passes required—and adapts immediately if gripper pad friction changes over time.

---

### Example 5 — Numerical Walkthrough: Contextual Bayesian Linear Posterior & LinUCB / LinTS on Continuous SO-101 Angles

Instead of discrete context buckets, suppose the overhead camera reports a continuous object angle $\theta_t \in [-\pi/2, \pi/2]\text{ rad}$ and the `so101_follower` executes each grasp over a $10$-step trajectory at $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$, total $0.50\text{ s}$). For `wrist_roll` primitive $a = 0$ ($q_4 = 0.00\text{ rad}$, `gripper` $q_5 = 0.45\text{ rad}$), model expected grasp reward with feature map $\phi(\theta_t) = [1,\, \cos(2\theta_t)]^\top \in \mathbb{R}^2$ and linear reward $r(\theta_t, 0) = w_0^\top \phi(\theta_t) + \varepsilon_t$.

Set prior precision $\Lambda_0 = 2 I_2$, prior mean $\hat{w}_0 = [0.40,\, 0.00]^\top$ (so $\Lambda_0 \hat{w}_0 = [0.80,\, 0.00]^\top$), and observation noise variance $\sigma_{\text{obs}}^2 = 0.05$ ($\sigma_{\text{obs}}^{-2} = 20$). Using the $12\text{ V}$ Feetech STS3215 reward $r_t = \mathbb{I}[\text{lifted}] - 0.15\,\max\big(0, (\tau_{\text{load}} - 550)/450\big)$:

1. **Trial $t = 0$ ($\theta_0 = 0.00\text{ rad}$):** $\phi_0 = [1,\, \cos(0)]^\top = [1,\, 1]^\top$. The arm lifts the aligned part cleanly with STS3215 load $\tau_{\text{load}} = 640$:
   $$r_0 = 1 - 0.15 \cdot \frac{640 - 550}{450} = 1 - 0.03 = 0.97$$
2. **Trial $t = 1$ ($\theta_1 = \pi/4 \approx 0.7854\text{ rad}$):** $\phi_1 = [1,\, \cos(\pi/2)]^\top = [1,\, 0]^\top$. The $0.00\text{ rad}$ jaw grazes the diagonal edge, fails to lift, and spikes load to $\tau_{\text{load}} = 850$:
   $$r_1 = 0 - 0.15 \cdot \frac{850 - 550}{450} = -0.10$$
3. **Exact Multivariate Conjugate Posterior Update:**
   $$\Lambda_2 = \Lambda_0 + 20\big(\phi_0 \phi_0^\top + \phi_1 \phi_1^\top\big) = \begin{bmatrix} 2 & 0 \\ 0 & 2 \end{bmatrix} + 20\left(\begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix} + \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}\right) = \begin{bmatrix} 42 & 20 \\ 20 & 22 \end{bmatrix}$$
   With $\det(\Lambda_2) = 42 \cdot 22 - 20^2 = 524$, the posterior covariance is:
   $$\Sigma_2 = \Lambda_2^{-1} = \frac{1}{524}\begin{bmatrix} 22 & -20 \\ -20 & 42 \end{bmatrix} \approx \begin{bmatrix} 0.04198 & -0.03817 \\ -0.03817 & 0.08015 \end{bmatrix}$$
   The canonical right-hand side vector and posterior mean are:
   $$b_2 = \begin{bmatrix} 0.80 \\ 0.00 \end{bmatrix} + 20\left(0.97\begin{bmatrix} 1 \\ 1 \end{bmatrix} - 0.10\begin{bmatrix} 1 \\ 0 \end{bmatrix}\right) = \begin{bmatrix} 18.20 \\ 19.40 \end{bmatrix}$$
   $$\hat{w}_2 = \Sigma_2 b_2 = \frac{1}{524}\begin{bmatrix} 22(18.20) - 20(19.40) \\ -20(18.20) + 42(19.40) \end{bmatrix} = \frac{1}{524}\begin{bmatrix} 12.40 \\ 450.80 \end{bmatrix} \approx \begin{bmatrix} 0.02366 \\ 0.86031 \end{bmatrix}$$
4. **Generalizing to an Unseen Angle $\theta_2 = 0.2618\text{ rad}$ ($15^\circ$):**
   Here $\phi_2 = [1,\, \cos(30^\circ)]^\top = [1,\, 0.8660]^\top$. Without ever testing $15^\circ$, the linear posterior predicts:
   $$\hat{\mu}(\theta_2, 0) = \phi_2^\top \hat{w}_2 = 0.02366 + 0.86031(0.8660) \approx 0.7687$$
   $$\sigma^2(\theta_2, 0) = \phi_2^\top \Sigma_2 \phi_2 \approx 0.03599 \implies \sigma(\theta_2, 0) \approx 0.1897$$
   For $\beta = 1.5$, **LinUCB** scores Arm 0 at $0.7687 + 1.5(0.1897) = 1.0533$, while **LinTS** draws $\tilde{w} \sim \mathcal{N}(\hat{w}_2, \Sigma_2)$ and evaluates $\tilde{w}^\top \phi_2$—automatically transferring alignment knowledge from $0^\circ$ and $45^\circ$ to $15^\circ$.

---

### Example 6 — Numerical Walkthrough: Contextual ETC Policy-Class Bound vs. Beta-Bernoulli Thompson Sampling at 20 Hz

Consider a $T = 1000$-grasp production shift on the `so101_follower` running at $20\text{ Hz}$ ($\Delta t = 0.05\text{ s}$/step), where each grasp attempt takes $40$ control steps ($2.0\text{ s}$, so $T = 1000$ grasps $= 2000\text{ s} \approx 33.3\text{ min}$). With $|\mathcal{X}| = 4$ object contexts and $K = 5$ `wrist_roll` actions, the tabular deterministic policy class has size:
$$|\Pi| = K^{|\mathcal{X}|} = 5^4 = 625$$

1. **Contextual ETC Uniform-Convergence Bound ($\delta = 0.05$, $N = 200$ exploration grasps $= 400\text{ s}$):**
   $$\ln\!\left(\frac{2|\Pi|}{\delta}\right) = \ln\!\left(\frac{1250}{0.05}\right) = \ln(25000) \approx 10.1266$$
   Under uniform exploration ($p(a) = 1/5$), the Hoeffding IPS estimation error bound across all $625$ policies is:
   $$\varepsilon_{\text{Hoeff}} = K\sqrt{\frac{\ln(2|\Pi|/\delta)}{2N}} = 5\sqrt{\frac{10.1266}{400}} \approx 0.7956$$
   Even after $400\text{ s}$ of blind random exploration ($N = 200$ grasps, many striking misaligned edges with $12\text{ V}$ STS3215 loads $\tau_{\text{load}} \ge 820$), the worst-case Hoeffding confidence width across $\Pi$ is still $\pm 0.7956$ (because uniform IPS inflates the reward range by $K = 5$).

2. **Beta-Bernoulli Thompson Sampling with Teleoperation Priors:**
   Instead, define a binary safe-grasp indicator $y_t = \mathbb{I}[\text{lifted} \land \tau_{\text{load}} \le 750] \in \{0, 1\}$. For context `cylinder_45deg`, $4$ quick `so101_leader` demonstrations initialize Arm 3 ($q_4 = +0.79\text{ rad}$, $2$ clean demos) at $\text{Beta}(\alpha_0 = 3, \beta_0 = 1)$ (prior mean $3/4 = 0.75$) and Arm 2 ($q_4 = 0.00\text{ rad}$, $2$ failed demos) at $\text{Beta}(1, 3)$ (prior mean $0.25$).
   - Suppose Thompson Sampling selects Arm 3 twice on the physical arm ($4.0\text{ s}$ total at $20\text{ Hz}$): Trial 1 lifts cleanly with $\tau_{\text{load}} = 610$ ($y_1 = 1$), and Trial 2 slips with $\tau_{\text{load}} = 790$ ($y_2 = 0$).
   - Exact conjugate Beta posterior for Arm 3:
     $$\text{Beta}(\alpha_2, \beta_2) = \text{Beta}(3 + 1,\, 1 + 1) = \text{Beta}(4, 2)$$
     $$\mathbb{E}[p_3 \mid h_2] = \frac{4}{4 + 2} = \frac{2}{3} \approx 0.6667, \qquad \text{Var}(p_3 \mid h_2) = \frac{4 \cdot 2}{6^2 \cdot (6 + 1)} = \frac{8}{252} \approx 0.03175 \quad (\sigma \approx 0.1782)$$
   In just two $2.0\text{ s}$ trials, Beta-Bernoulli Thompson Sampling updates its belief exactly without wasting $400\text{ s}$ on blind uniform exploration.

---

### Example 7 — Runnable PyTorch Implementation: Contextual Neural-Linear Thompson Sampling for SO-101 `wrist_roll`

When object orientation $\theta_t \in [-1.57, +1.57]\text{ rad}$ and object width $w_t \in [0.015, 0.060]\text{ m}$ combine nonlinearly, hand-crafted linear features are not enough. Below is a self-contained **PyTorch Neural-Linear Thompson Sampling** script (Riquelme et al., 2018) tailored to the 6-DOF SO-101 (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`) running $20\text{ Hz}$ grasp episodes: a small MLP learns a shared representation $\phi_\psi(x_t) \in \mathbb{R}^7$, while exact conjugate **Bayesian linear regression** on the last layer draws $\tilde{w}_k \sim \mathcal{N}(\hat{w}_k, \Lambda_k^{-1})$ via `torch.linalg.cholesky` to choose `(wrist_roll, gripper)`:

```python
import numpy as np
import torch
import torch.nn as nn

JOINT_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex",
    "wrist_flex", "wrist_roll", "gripper",
]
JOINT_LOW = torch.tensor([-1.92, -1.75, -1.69, -1.66, -2.74, 0.00])
JOINT_HIGH = torch.tensor([1.92, 1.75, 1.69, 1.66, 2.74, 1.75])
DT = 0.05  # 20 Hz SO-101 control step
N_STEPS_20HZ = 20  # 1.0 s smooth trajectory window

# 5 discrete (wrist_roll, gripper) primitives in radians
PRIMITIVES = torch.tensor([
    [-1.57, 0.30],  # arm 0: -90 deg roll, tight pinch
    [-0.79, 0.45],  # arm 1: -45 deg roll, medium pinch
    [ 0.00, 0.55],  # arm 2:   0 deg roll, wide cube grasp
    [ 0.79, 0.45],  # arm 3: +45 deg roll, medium pinch
    [ 1.57, 0.70],  # arm 4: +90 deg roll, wide block grasp
], dtype=torch.float32)
K = len(PRIMITIVES)


def sample_context(rng: np.random.Generator):
    theta = rng.uniform(-1.57, 1.57)      # object angle (rad)
    width = rng.uniform(0.015, 0.060)     # object width (m)
    ctx = np.array(
        [np.cos(theta), np.sin(theta), (width - 0.0375) / 0.0225, theta / 1.57],
        dtype=np.float32,
    )
    return ctx, theta, width


def true_rewards_and_loads(theta: float, width: float):
    rolls = PRIMITIVES[:, 0].numpy()
    grippers = PRIMITIVES[:, 1].numpy()
    ang_err = np.abs(rolls - theta) / np.pi
    ideal_grip = 0.22 + 8.0 * width
    grip_err = np.abs(grippers - ideal_grip)
    lift_score = np.clip(0.96 - 0.75 * ang_err - 0.90 * grip_err, 0.05, 0.98)
    sts_load = np.clip(
        500.0 + 360.0 * ang_err + 240.0 * np.maximum(0.0, ideal_grip - grippers),
        450.0, 980.0,
    )
    expected_r = lift_score - 0.15 * np.maximum(0.0, (sts_load - 550.0) / 450.0)
    return expected_r, sts_load


class FeatureBackbone(nn.Module):
    def __init__(self, in_dim: int = 4, feat_dim: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 24),
            nn.ReLU(),
            nn.Linear(24, feat_dim),
            nn.Tanh(),
        )
        self.head = nn.Linear(feat_dim, K)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)
        ones = torch.ones(*z.shape[:-1], 1, device=z.device, dtype=z.dtype)
        return torch.cat([z, ones], dim=-1)  # d = feat_dim + 1 = 7

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x))


def run_neural_bandit(mode: str = "neural_ts", T: int = 600, seed: int = 42):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = FeatureBackbone(in_dim=4, feat_dim=6)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)

    d, lam, inv_var_obs = 7, 1.0, 1.0 / 0.02
    Lambda = torch.eye(d).unsqueeze(0).repeat(K, 1, 1) * lam
    b_vec = torch.zeros(K, d)
    q_pre = torch.tensor([0.08, 0.44, 0.70, 0.50, 0.00, 1.20])

    buf_x, buf_a, buf_r = [], [], []
    cum_regret, total_load, opt_hits = 0.0, 0.0, 0

    for t in range(T):
        ctx, theta, width = sample_context(rng)
        exp_r, loads = true_rewards_and_loads(theta, width)
        x_t = torch.from_numpy(ctx).unsqueeze(0)

        with torch.no_grad():
            phi = model.features(x_t).squeeze(0)
            if mode == "neural_ts":
                scores = torch.empty(K)
                for k in range(K):
                    Sigma_k = torch.linalg.inv(Lambda[k])
                    mu_k = Sigma_k @ b_vec[k]
                    L_k = torch.linalg.cholesky(Sigma_k + 1e-6 * torch.eye(d))
                    w_tilde = mu_k + L_k @ torch.randn(d)
                    scores[k] = torch.dot(w_tilde, phi)
                arm = int(torch.argmax(scores))
            elif mode == "greedy_nn":
                arm = t if t < K else int(torch.argmax(model(x_t).squeeze(0)))
            else:
                raise ValueError(f"Unknown mode: {mode}")

        # Construct clamped 6-DOF SO-101 command over 20 Hz execution window
        roll_cmd, grip_cmd = PRIMITIVES[arm]
        q_cmd = torch.clamp(
            torch.tensor([0.08, 0.44, 0.70, 0.50, roll_cmd, grip_cmd]),
            JOINT_LOW, JOINT_HIGH,
        )
        _ = float(torch.max(torch.abs(q_cmd - q_pre) / (N_STEPS_20HZ * DT)))

        load_t = float(np.clip(loads[arm] + rng.normal(0.0, 12.0), 400.0, 1000.0))
        r_t = float(np.clip(exp_r[arm] + rng.normal(0.0, 0.05), -0.2, 1.1))

        cum_regret += float(np.max(exp_r) - exp_r[arm])
        total_load += load_t
        if arm == int(np.argmax(exp_r)):
            opt_hits += 1

        buf_x.append(ctx)
        buf_a.append(arm)
        buf_r.append(r_t)

        # Incremental Bayesian linear update on the last layer
        Lambda[arm] += inv_var_obs * torch.outer(phi, phi)
        b_vec[arm] += inv_var_obs * r_t * phi

        # Periodically refit shared MLP features and refresh last-layer posteriors
        if (t + 1) % 30 == 0:
            X_all = torch.from_numpy(np.asarray(buf_x))
            A_all = torch.tensor(buf_a, dtype=torch.long)
            R_all = torch.tensor(buf_r, dtype=torch.float32)
            for _ in range(50):
                preds = model(X_all).gather(1, A_all.unsqueeze(1)).squeeze(1)
                loss = nn.functional.mse_loss(preds, R_all)
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                Phi_all = model.features(X_all)
                Lambda = torch.eye(d).unsqueeze(0).repeat(K, 1, 1) * lam
                b_vec = torch.zeros(K, d)
                for k in range(K):
                    mask = A_all == k
                    if mask.any():
                        P_k = Phi_all[mask]
                        Lambda[k] += inv_var_obs * (P_k.T @ P_k)
                        b_vec[k] += inv_var_obs * (P_k.T @ R_all[mask])

    return cum_regret, total_load / T, 100.0 * opt_hits / T


if __name__ == "__main__":
    print(f"SO-101 joints ({len(JOINT_NAMES)}): {JOINT_NAMES}")
    for mode in ["greedy_nn", "neural_ts"]:
        r42, load42, acc42 = run_neural_bandit(mode, T=600, seed=42)
        regs, loads, accs = zip(*[run_neural_bandit(mode, T=600, seed=s) for s in range(5)])
        print(
            f"{mode:10s} | seed42 regret={r42:5.2f} | "
            f"5-seed regret={np.mean(regs):5.2f} +/- {np.std(regs):4.2f} | "
            f"mean_load={np.mean(loads):5.1f} | opt_arm={np.mean(accs):4.1f}%"
        )
```

Running this PyTorch script on CPU takes a few seconds and produces:
- `greedy_nn`: `seed42 regret=31.22`, 5-seed mean regret `27.78 +/- 14.84`, mean 12V STS3215 load `558.3`, optimal arm rate `67.2%` (high variance across seeds because greedy neural predictions prematurely stop exploring underrepresented angles).
- `neural_ts`: `seed42 regret=16.81`, 5-seed mean regret `15.74 +/- 1.75` (~$43\%$ lower regret and $8.5\times$ tighter variance across seeds), mean load `554.1`, optimal arm rate `79.7%`.

---

## 4. SO-101 Hardware Safety & Practical Tips

1. **Enforce `wrist_roll` limits and unwind between episodes**: Feetech STS3215 Motor ID 5 operates safely within $[-2.74, +2.74]\text{ rad}$ ($\pm 157^\circ$). Avoid choosing actions near $\pm 2.74\text{ rad}$ if the wrist camera ribbon cable wraps tightly; reset `wrist_roll` to $0.0\text{ rad}$ between grasp episodes.
2. **Why Bayesian exploration saves servos**: Undirected $\epsilon$-greedy and ETC frequently trigger misaligned grasps where `gripper` (Motor ID 6) stalls against a cube corner at high load ($\tau_{\text{load}} > 800$). Thompson Sampling eliminates clearly bad arms within a few pulls, keeping STS3215 temperatures safely below $60^\circ\text{C}$.
3. **Guard IK approach joints**: Before executing any contextual `wrist_roll` primitive, verify `shoulder_lift`, `elbow_flex`, and `wrist_flex` satisfy the tabletop floor $z_{\text{ee}} \ge 0.015\text{ m}$ and reach $r \le 0.46\text{ m}$.
4. **Gate noisy camera contexts**: If lighting glare or arm occlusion drops object detector confidence below a threshold, pause bandit updates (`post_mu`, `post_var`) so corrupted contexts $x_t$ do not poison the posterior.

---

## 5. Hands-On Exercises

1. **Importance-Weighting Variance**:
   In Example 3, if we used raw unnormalized importance weights $\hat{r}_t(x_t, a) = r_t \mathbb{I}[a_t = a] / p_t(a_t \mid x_t)$ inside decaying $\epsilon$-greedy ($\epsilon_t \to 0.05$ with $K = 5$), what happens to the variance of $\hat{r}_t$ when an exploration action is sampled? Why does unbiasedness alone not guarantee low finite-sample variance?
   <details><summary>Solution</summary>
   When $\epsilon_t = 0.05$ and $K = 5$, any non-greedy arm has selection probability $p_t(a \mid x_t) = 0.05 / 5 = 0.01$. Sampling that arm once multiplies its reward by $1 / 0.01 = 100$, creating a massive spike of variance $\propto 1/p_t(a \mid x_t)$ even though $\mathbb{E}[\hat{r}_t] = r_t$ remains unbiased. In practice, people use self-normalized importance sampling (SNIPS), doubly robust estimators (subtracting a predicted baseline), or reward clipping to control variance.
   </details>

2. **Hand-Calculated Gaussian Posterior Update**:
   For context `cable_90deg`, arm `0` starts with prior $\mathcal{N}(0.40, 0.20)$ and observation variance $\sigma_{\text{obs}}^2 = 0.05$. It receives two rewards: $r_1 = 0.90$ and $r_2 = 0.85$. Compute the exact posterior $(\mu_2, \sigma_2^2)$ and its Bayesian UCB score for $\beta = 1.5$.
   <details><summary>Solution</summary>
   Prior precision is $1 / 0.20 = 5$, and each observation adds precision $1 / 0.05 = 20$. After $n = 2$ pulls:
   $$\frac{1}{\sigma_2^2} = 5 + 2(20) = 45 \implies \sigma_2^2 = \frac{1}{45} \approx 0.0222, \qquad \sigma_2 \approx 0.1491$$
   $$\mu_2 = \frac{1}{45}\big(5(0.40) + 20(0.90 + 0.85)\big) = \frac{2.0 + 35.0}{45} = \frac{37}{45} \approx 0.8222$$
   Bayesian UCB score: $\mu_2 + 1.5\sigma_2 \approx 0.8222 + 1.5(0.1491) = 1.0458$.
   </details>

3. **Extending Example 3 to Continuous Angle Features (LinTS)**:
   Instead of 4 discrete context buckets, suppose the camera outputs a continuous 2-D orientation feature vector $\phi(x_t) = [\cos(2\theta_t), \sin(2\theta_t)]^\top$ for any arbitrary object angle $\theta_t \in [-\pi/2, \pi/2]$. How would you adapt the Gaussian Bayesian update in Example 3 so experience at $\theta = 0.10\text{ rad}$ generalizes to $\theta = 0.15\text{ rad}$?
   <details><summary>Solution</summary>
   Model each arm $i$'s expected reward as linear in the context features, $r(x_t, i) = w_i^\top \phi(x_t) + \varepsilon_t$, with prior $w_i \sim \mathcal{N}(0, \lambda^{-1} I_2)$. Maintaining precision matrix $\Lambda_i = \lambda I_2 + \sigma_{\text{obs}}^{-2} \sum \phi(x_s)\phi(x_s)^\top$ and vector $b_i = \sigma_{\text{obs}}^{-2} \sum r_s \phi(x_s)$ gives posterior $\mathcal{N}(\Lambda_i^{-1} b_i, \Lambda_i^{-1})$. At each step, Linear Thompson Sampling (LinTS) draws $\tilde{w}_i \sim \mathcal{N}(\Lambda_i^{-1} b_i, \Lambda_i^{-1})$ and picks $\arg\max_i \tilde{w}_i^\top \phi(x_t)$, sharing data smoothly across nearby object angles.
   </details>

4. **Prior Initialization Safety Check**:
   Why could setting an overly confident wrong prior—say $\mathcal{N}(1.0, 0.001)$ on a bad `wrist_roll` action or $\mathcal{N}(0.0, 0.001)$ on the true optimal action—harm Thompson Sampling on the physical SO-101 arm?
   <details><summary>Solution</summary>
   A tiny prior variance $\sigma_0^2 = 0.001$ corresponds to an initial precision of $1000$, equivalent to pretending we already observed dozens of trials. If a good arm is initialized at $\mathcal{N}(0.0, 0.001)$, its samples will almost never beat a mediocre arm initialized at $\mathcal{N}(0.5, 0.25)$, causing Thompson Sampling to starve the optimal arm. Conversely, an overconfident high prior on a bad arm forces repeated failed grasps before observations pull the posterior down.
   </details>

---

## 6. Key Takeaways

- **Contextual Bandits** extend Multi-Armed Bandits with i.i.d. observations $x_t \sim \mu$ and evaluate sequences of policies $\pi_t: \mathcal{X} \to \mathcal{A}$ via contextual regret against $\pi^* \in \Pi$.
- **Importance weighting** ($r_t \cdot \mathbb{I}[a_t = a] / p(a_t \mid x_t)$) yields unbiased reward estimates for off-policy evaluation in Contextual ETC and $\epsilon$-Greedy, though regret scales as $O(T^{2/3})$ and grows with policy class complexity.
- **Gaussian Bayesian Bandits** use conjugate precision-addition updates to track exact posterior mean $\mu_t(i)$ and uncertainty $\sigma_t(i)$.
- **Bayesian UCB** ($\mu + \beta_t \sigma$) and **Thompson Sampling** (posterior sampling for probability matching) cut wasted physical exploration dramatically—making them ideal for camera-conditioned `wrist_roll` and `gripper` tuning on the SO-101 arm.

[← Previous: Module 01](01-bandits-regret.md) · [Course Home](../index.md) · [Next: Module 03 →](03-mdps.md)
