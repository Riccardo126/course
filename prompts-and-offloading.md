# Claude / GPT Offloading & 5-Hour Limit Continuation Prompts

[← Back to Course Home](index.md) · [SO-101 Guide](so101-guide.md)

## Why This Page Exists (Token-Budget Transparency)

This Antigravity workspace does not have an external Claude or GPT API plugin connected, so the core 17-module course and website shell were built here using parallel lightweight worker agents to stay well within token limits.

To let you **maximize your total token budget across AI providers**—and seamlessly continue expanding this course after a **5-hour token limit reset**—this page provides:
1. **Section A**: Tasks tailored to **Claude (Sonnet / Opus)**
2. **Section B**: Tasks tailored to **GPT (o3 / GPT-5)**
3. **Section C**: Self-contained **5-Hour Limit Reset Continuation Prompts** to expand the course into Jupyter notebooks, MuJoCo XML scenes, real-hardware LeRobot configs, and interactive quizzes.

---

## Section A — Prompts to Offload to Claude

Claude excels at rich single-file interactive HTML/JS Artifacts, deep mathematical proof walkthroughs, clean code refactoring, and Socratic tutoring.

### Prompt A1: Interactive Browser Visualizations (Artifacts)
> Paste into **Claude** (with Artifacts enabled):

```text
You are building interactive educational widgets for an RL course centered on the Hugging Face LeRobot SO-101 6-DOF robotic arm (joints: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper).

Create a single self-contained HTML+JS+SVG interactive visualizer for [CHOOSE ONE:
  (a) Module 01: UCB1 vs Thompson Sampling grasp-force arm explorer
  (b) Module 04/05: 2D joint-space Value Iteration & Policy Iteration Bellman backup stepper
  (c) Module 06: 2-link SO-101 planar LQR / iLQR trajectory & MPC receding-horizon widget
  (d) Module 15: PPO clipped surrogate objective L^CLIP(theta) vs KL-divergence slider
].

Requirements:
- Zero external build step; use plain HTML5, CSS, and vanilla JS or inline SVG/Canvas.
- Include sliders for key hyperparameters (e.g., discount gamma, exploration c, learning rate alpha, clip epsilon) and live-updating plots/arm kinematics.
- Save-ready as a standalone .html file I can link from d:\RL\course\visuals\.
```

### Prompt A2: Line-by-Line Mathematical Proof Companion
> Paste into **Claude**:

```text
I have a 17-module Reinforcement Learning course in d:\RL\course\modules\ adapted from Roberto Capobianco's RL 2026-27 slides onto the Hugging Face SO-101 robotic arm.

Write a rigorous "Proofs & Derivations Companion" Markdown page (proofs-companion.md) covering step-by-step derivations for:
1. Hoeffding's inequality -> UCB1 O(sqrt(KT ln T)) regret bound (Module 01)
2. Contraction mapping & Banach fixed-point convergence of Bellman operator B (Module 04)
3. Performance Difference Lemma (Module 05)
4. Inductive Riccati equations for finite-horizon LQR (Module 06)
5. Forward-view / backward-view equivalence of TD(lambda) (Module 09)
6. Simulation Lemma for model-based RL (Module 12)
7. Policy Gradient Theorem & baseline unbiasedness (Modules 13-14)
8. TRPO monotonic improvement & DPO Bradley-Terry closed-form optimum (Modules 15-16)

For each proof: state assumptions, highlight the exact algebraic trick, and give a 2-line intuition in terms of SO-101 arm control.
```

### Prompt A3: Refactor All Course Code Snippets into a Clean Python Package
> Paste into **Claude** (or Claude Code):

```text
Inspect all Python code blocks across d:\RL\course\so101-guide.md and d:\RL\course\modules\01-*.md through 17-*.md.
Extract and unify them into a clean, installable Python package under d:\RL\so101_rl_lab\ with:
- pyproject.toml (numpy, gymnasium, torch optional)
- so101_rl_lab/envs/so101_sim.py (shared SO101SimEnv + SO101PickEnv)
- so101_rl_lab/algos/ (bandits.py, dp.py, lqr_mpc.py, tabular_td.py, vfa.py, dqn.py, mbrl.py, pg_ppo_sac.py, imitation.py, marl.py)
- examples/run_module_XX.py scripts matching each module.
Keep all SO-101 joint names identical: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper.
```

### Prompt A4: Socratic Oral-Exam & Debugging Tutor
> Paste into **Claude**:

```text
Act as my robotics RL oral examiner. Pick one module at a time from my SO-101 RL course (Modules 01-17) and quiz me with 5 escalating questions:
1. Intuition on the SO-101 robotic arm
2. Exact equation & notation check
3. Edge-case / failure-mode diagnosis (e.g., maximization bias, distribution shift, reward hacking, non-stationarity)
4. Hardware safety consequence on Feetech STS3215 servos
5. Live coding or numerical trace problem.
Wait for my answer after each question before revealing feedback and the next question. Start with Module [INSERT NUMBER].
```

---

## Section B — Prompts to Offload to GPT

GPT (o3 / GPT-5) is ideal for automated verification suites, structured dataset/flashcard generation, MuJoCo XML modeling, and extra numerical exam drills.

### Prompt B1: Automated `pytest` Suite for Every Algorithm in the Course
> Paste into **GPT** (or Codex):

```text
Write a comprehensive pytest suite in d:\RL\tests\test_course_algorithms.py that extracts or mirrors the core Python implementations from Modules 01 through 17 of my SO-101 RL course and tests:
- Convergence / sanity invariants (e.g., UCB beats greedy regret; Value Iteration residual ||V_{k+1} - V_k||_inf shrinks by gamma; LQR Riccati P_t stays symmetric PSD; SARSA learns safer path than Q-learning near collision zone; PPO clip bounds ratio within [1-eps, 1+eps]; QMIX mixing network enforces dQ_tot/dQ_i >= 0).
- Shape checks for 6-DOF SO-101 actions (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper).
- Fast execution (< 30 seconds total on CPU).
```

### Prompt B2: MuJoCo XML & Gymnasium Scene Generator for SO-101 Tasks
> Paste into **GPT**:

```text
Generate a set of 4 MuJoCo MJCF XML task scenes and matching Gymnasium wrapper classes for the Hugging Face SO-101 6-DOF arm (joints: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper; total reach ~0.50m):
1. SO101ReachCube-v0 (Modules 03-10, 13-15)
2. SO101FragileMugAvoid-v0 (Module 08 SARSA vs Q-Learning safe navigation)
3. SO101PickPlaceSparse-v0 (Modules 09, 11 PER/RND, 12 Dreamer, 16 BC/DAgger)
4. SO101BimanualHandover-v0 (Module 17 dual SO-101 MARL cooperative handover)

Include realistic joint damping, actuator ctrlrange matching Feetech STS3215 limits, and deterministic seed support.
```

### Prompt B3: Anki Flashcard Deck Covering All 17 Lectures
> Paste into **GPT**:

```text
Using the 17 module files in d:\RL\course\modules\, generate an importable Anki CSV file (d:\RL\course\so101_rl_flashcards.csv) with columns: Front, Back, Tags.
Requirements:
- At least 120 cards (7-10 cards per module) covering every key theorem, algorithm update rule, bound, and SO-101 robotics application.
- Format equations in MathJax ($...$ / $$...$$) compatible with Anki.
- Tag each card by module (e.g., unit1::m01_bandits, unit4::m15_ppo_sac).
```

### Prompt B4: Extra Worked Numerical Exam Problems
> Paste into **GPT**:

```text
Create a workbook file d:\RL\course\extra-numerical-problems.md with 2 new worked numerical problems per module (34 problems total), all grounded in the SO-101 robotic arm (using radians, 12V Feetech servo loads, and 20 Hz control steps).
For each problem provide:
- Problem statement with exact numerical tables/matrices
- Step-by-step arithmetic solution
- Common student mistake to avoid.
```

---

## Section C — 5-Hour Token Limit Reset Continuation Prompts

If you hit your 5-hour token cap or want to expand the course in future sessions, **start a fresh session after the limit resets** and paste one of the prompts below verbatim. Each prompt is 100% self-contained.

### Continuation Prompt 1: Build Runnable Jupyter / Colab Notebooks for All 17 Modules
```text
Continue developing my SO-101 RL course in d:\RL\course\.
Read d:\RL\course\index.md and d:\RL\course\so101-guide.md first to match all naming conventions (joints: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper).

Task:
Create 17 runnable Jupyter notebooks in d:\RL\course\notebooks\01_bandits_regret.ipynb through 17_marl.ipynb.
Each notebook must:
1. Import or embed SO101SimEnv so it runs standalone in Google Colab or local Jupyter with zero physical hardware.
2. Implement and execute the module's algorithms with matplotlib learning curves (regret, Bellman residual, episodic return, loss, or multi-agent cooperation reward).
3. Include 2 interactive "Try Changing This Hyperparameter" cells.
4. Execute every notebook headlessly via `jupyter nbconvert --to notebook --execute --inplace` to prove zero runtime errors.
5. Add a "Launch Notebook" link at the top of each corresponding file in d:\RL\course\modules\.
```

### Continuation Prompt 2: Real-Hardware LeRobot & `gym_hil` HIL-SERL Lab Guide
```text
Continue developing my SO-101 RL course in d:\RL\course\.
Read d:\RL\course\so101-guide.md, d:\RL\course\modules\15-trust-region-ppo.md, and d:\RL\course\modules\16-imitation-irl.md.

Task:
Create a practical lab manual d:\RL\course\hardware-labs.md (and link it from index.md and _sidebar.md) covering end-to-end physical execution with Hugging Face `lerobot`:
1. Calibrating `so101_leader` (7.4V) and `so101_follower` (12V) via USB serial.
2. Recording 20 tabletop pick-and-place demonstrations to Parquet + video datasets and training a Behavior Cloning / ACT baseline (Module 16).
3. Configuring `gym_hil` and HIL-SERL JSON configs (joint bounds, reward classifier, gamepad human interventions, SAC learner/actor loop) for real-world SO-101 RL (Module 15).
4. Thermal/load monitoring script for Feetech STS3215 servos and safe recovery procedures.
```

### Continuation Prompt 3: Interactive Course Quizzes & Capstone Project
```text
Continue developing my SO-101 RL course in d:\RL\course\.
Read d:\RL\course\index.md and scan d:\RL\course\modules\*.md.

Task:
1. Create d:\RL\course\quizzes.md containing a 50-question multiple-choice + calculation self-assessment spanning Modules 01-17 with collapsible answer keys and module links for review.
2. Create d:\RL\course\capstone-bimanual.md — an end-to-end capstone project where two SO-101 arms perform cooperative object handover, combining:
   - Module 06 (MPC/iLQR trajectory initialization),
   - Module 12 (Dynamics Randomization),
   - Module 15 (SAC / PPO continuous control),
   - Module 16 (Leader-Follower warm-start demos),
   - Module 17 (CTDE / QMIX or MADDPG bimanual coordination).
3. Update d:\RL\course\index.md, _sidebar.md, and mkdocs.yml to link both new pages, and run a link-integrity check.
```

### Continuation Prompt 4: Targeted Module Deep-Dive / Enhancement Template
```text
Read d:\RL\course\modules\[XX-module-slug].md and the original lecture PDF d:\RL\L[XX]_*.pdf.
Audit the module against every slide in the PDF:
1. Identify any theorem, edge case, or cited paper that could be expanded further.
2. Add 2 more worked numerical examples and 1 PyTorch implementation tailored to the Hugging Face SO-101 arm (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`, `gripper`).
3. Verify all KaTeX math renders cleanly (no unescaped $ currency signs) and all Mermaid labels with parentheses/brackets are quoted.
```

---

[← Back to Course Home](index.md) · [SO-101 Guide](so101-guide.md)
