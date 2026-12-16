# 🧠 The Curious CartPole: Deep Q-Learning & Computational Cognitive Modeling

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-CartPole--v1-00897B?style=for-the-badge)
![Status](https://img.shields.io/badge/Held--out%20test-500.0%20%C2%B1%200.0%20(100%20eps)-brightgreen?style=for-the-badge)
![Domain](https://img.shields.io/badge/Domain-Computational%20Cognitive%20Science-purple?style=for-the-badge)

> **A modular Deep Q-Network (DQN) implementation for CartPole-v1, built for the Computational Cognitive Science course project "The Curious CartPole". It relates value-based reinforcement learning to cognitive and neural models of learning, following the modeling perspective of *Farrell & Lewandowsky (2018)*.**

---

## 🎬 Trained Agent Demonstration

The deployed **Shallow DQN** (`2 × 128` MLP) reaches the 500-step limit on **all 100 held-out test episodes** (`500.0 ± 0.0`, greedy policy, ε = 0). The GIF below shows one greedy episode with the state variables and the network's Q-value estimates:

<p align="center">
  <img src="outputs/cartpole_trained_agent.gif" alt="Trained DQN agent balancing the pole" width="800"/>
</p>

---

## 🧬 1. Cognitive Science Connections (analogies, not equivalences)

Each DQN component is related below to a cognitive or neural process. These are **functional analogies** that help interpret the algorithm; they are not claims that the brain implements DQN.

| DQN Component | Mathematical Formulation | Cognitive & Neural Analogy |
| :--- | :--- | :--- |
| **Q-Network $Q(s, a; \theta)$** | MLP mapping $s \in \mathbb{R}^4 \to \mathbb{R}^2$ | **Value-based decision making:** neurons in orbitofrontal cortex and striatum carry expected-value signals (*Padoa-Schioppa & Assad, 2006*). A single feed-forward network is a very simplified stand-in. |
| **Temporal-Difference (TD) Error** | $\delta_t = r_t + \gamma (1-d_t) \max_{a'} Q_{\theta^-}(s_{t+1}, a') - Q_\theta(s_t, a_t)$ | **Dopamine reward prediction error:** phasic midbrain dopamine responses behave much like a TD error (*Schultz, Dayan & Montague, 1997*). This is the best-supported analogy here. |
| **Experience Replay Buffer** | Uniform mini-batch sampling $\mathcal{B} \sim \mathcal{D}$ | **Hippocampal replay:** reactivation of recent experience during rest and sleep (*Wilson & McNaughton, 1994*). Unlike the brain, the buffer samples uniformly and not in sequences. |
| **Frozen Target Network ($Q_{\theta^-}$)** | Copy of $\theta$ synchronised every $C = 10$ episodes | **Slow vs. fast learning (speculative):** loosely comparable to a slowly changing store that stabilises fast learning. This is an engineering device with no direct biological counterpart. |
| **$\epsilon$-Greedy Decay Policy** | $\epsilon_t = \epsilon_{\text{end}} + (\epsilon_{\text{start}} - \epsilon_{\text{end}})e^{-t/\tau}$ | **Exploration vs. exploitation:** people and animals trade off trying new options against repeating rewarded ones (*Daw et al., 2006*). ε-greedy explores at random, not out of curiosity or uncertainty. |
| **Model-free learning** | No model of the physics; values are cached from experience | **Habit vs. planning:** DQN corresponds to model-free, habit-like control associated with the basal ganglia, as opposed to model-based planning associated with prefrontal cortex (*Daw, Niv & Dayan, 2005*). |

---

## 📐 2. Mathematical Framework

`CartPole-v1` is a Markov Decision Process $(\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$:

* **Continuous state ($\mathcal{S} \subset \mathbb{R}^4$):** $s_t = [x_t, \dot{x}_t, \theta_t, \dot{\theta}_t]^\top$ — cart position (episode fails at $|x| > 2.4$ m), cart velocity, pole angle (fails at $|\theta| > 0.2095$ rad ≈ 12°), pole angular velocity.
* **Discrete actions ($\mathcal{A} = \{0, 1\}$):** push the cart left or right with a fixed 10 N force.
* **Reward:** $+1$ per step. An episode is *terminated* when the pole falls or the cart leaves the track, and *truncated* at the 500-step time limit.
* **Bellman target** (only true terminal states stop bootstrapping; time-limit truncation does not, following *Pardo et al., 2018*):
  $$y_j = r_j + \gamma\,(1 - d_j)\,\max_{a'} Q(s'_j, a'; \theta^-), \qquad d_j = \texttt{terminated}_j$$
* **Loss** (Adam, $\alpha = 10^{-3}$, gradient-norm clipping at 1.0):
  $$\mathcal{L}(\theta) = \mathbb{E}_{(s, a, r, s', d) \sim \mathcal{D}} \left[ \left( y - Q(s, a; \theta) \right)^2 \right]$$
* **Success thresholds:** Gymnasium registers **475** for CartPole-v1; the assignment brief uses **195** (the older CartPole-v0 threshold). Both are shown on the plots.

---

## 📂 3. Project Structure

```text
CartPole_DQN_Project/
├── notebooks/
│   └── CartPole_DQN_Main.ipynb          # Main notebook, Stages 1–5 (executed, outputs saved)
├── src/
│   ├── replay_buffer.py                 # Ring-buffer experience replay (list-based, seeded sampling)
│   ├── models.py                        # DQN (shallow), DeepDQN, WideDQN + factory
│   ├── trainer.py                       # Bellman update, target sync, train/val/test seeds, save/load
│   ├── experiments.py                   # Multi-seed sweeps and architecture comparison (Stage 5)
│   ├── visualizer.py                    # Learning curves, policy maps, GIF renderer, Stage 5 plots
│   ├── dashboard.py                     # Builds outputs/dashboard.html (Stage 6)
│   └── templates/dashboard.html         # Dashboard page template
├── tests/
│   ├── test_core.py                     # Fast checks of the DQN components (pytest)
│   └── test_dashboard.py                # Dashboard matches checkpoint and results
├── saved_models/
│   └── cartpole_dqn_best.pth            # Deployed checkpoint (best validation, 500.0 on held-out test)
├── outputs/
│   ├── stage1_random_baseline_hist.png  # Random-policy return histogram
│   ├── stage1_random_episode_dynamics.png # State variables over one random episode
│   ├── stage4_learning_curves.png       # Training returns, greedy validation, TD loss
│   ├── stage4_policy_heatmap.png        # Decision maps in (x, θ) and (θ, θ̇)
│   ├── stage4_exploration_exploitation.png # Return vs. forced ε; training return vs. ε
│   ├── cartpole_trained_agent.gif       # Rendered greedy episode
│   ├── stage5_hyperparam_heatmap.png    # Learning rate × hidden size (3 seeds)
│   ├── stage5_buffer_size.png           # Replay capacity sweep (3 seeds)
│   ├── stage5_architecture_comparison.png # Shallow vs. Deep vs. Wide (3 seeds)
│   ├── experiment_results.json          # All Stage 5 numbers, per seed, plus versions
│   └── dashboard.html                   # Interactive run dashboard (open in a browser)
├── report/
│   └── The_Curious_CartPole_Report.docx # Project report
├── AUDIT.md                             # Requirement checklist and record of fixes
├── requirements.txt                     # Dependencies (minimum versions; tested versions inside)
└── README.md
```

---

## 📊 4. Results

All numbers below come from the executed notebook and `outputs/experiment_results.json`. Environment start states come from three **disjoint seed ranges**: training episode *k* uses seed `42 + k`, validation uses the same 10 seeds `42 + 10,000 + i` at every check, and the final **test** uses 100 seeds `42 + 20,000 + i` that are never used for training or checkpoint selection.

### 4.1 Main agent (Stages 3–4)
* **Random policy baseline:** $25.2 \pm 14.1$ steps (100 seeded episodes; median 21).
* **Shallow DQN** (`2 × 128`, 500 episodes, $\alpha = 10^{-3}$, $\gamma = 0.99$, $\tau = 150$): **`500.0 ± 0.0`** on 100 held-out test episodes (min 500, max 500).
* **Training was unstable.** Greedy validation reached 500 only at the episode-275 check and then fell back to about 90–170 for the rest of training. The deployed weights are those from episode 275 (best validation), so **checkpoint selection, not convergence**, is what produced the final agent.

<p align="center">
  <img src="outputs/stage4_learning_curves.png" alt="DQN Learning Curves" width="900"/>
</p>

### 4.2 Learned policy
Each panel is a 2-D slice of the 4-D policy with the other two variables held at 0:

<p align="center">
  <img src="outputs/stage4_policy_heatmap.png" alt="Policy maps" width="950"/>
</p>

* In the angular phase plane (panel C), the preference for one action is strongest when θ and θ̇ have the same sign (the pole is falling away from vertical) and is close to zero near the upright state, so the decision depends on angular velocity as well as angle.
* In the (x, θ) slice the boundary is irregular. Parts of these maps lie in states the agent rarely or never visits (e.g., large |θ̇| with large |θ|), where the network's output is an extrapolation.

### 4.3 Exploration vs. exploitation
Forcing exploration at test time shows its cost: the deployed policy keeps 500 at ε ≤ 0.05, drops to about 400 at ε = 0.1 and to about 60 at ε = 0.5 (30 test episodes each; see `stage4_exploration_exploitation.png`).

### 4.4 Hyperparameters (Stage 5.1) — 3 seeds per configuration, 200 episodes, 20 test episodes per seed
Mean held-out test return across seeds (± SD across seeds):

| Learning Rate ($\alpha$) | Hidden = 64 | Hidden = 128 | Hidden = 256 |
| :--- | :---: | :---: | :---: |
| **`1e-2`** | 371.6 ± 111.3 | 232.3 ± 231.9 | 223.7 ± 152.6 |
| **`1e-3`** | 319.4 ± 152.4 | 262.0 ± 150.4 | 191.6 ± 38.1 |
| **`1e-4`** | 103.3 ± 63.9 | 257.3 ± 35.3 | 420.3 ± 134.5 |

<p align="center">
  <img src="outputs/stage5_hyperparam_heatmap.png" alt="Hyperparameter Sweep Heatmap" width="900"/>
</p>

**Replay capacity** (α = 1e-3, hidden = 128, one factor at a time): 1,000 → 386.5 ± 99.7; 10,000 → 262.0 ± 150.4; 50,000 → 306.0 ± 135.3. In 200 episodes the agent collects only about 18k–33k transitions, so the 50k buffer never fills.

**Interpretation:** the spread across seeds (SD 35–232) is as large as most differences between configurations, so these runs **do not support ranking** learning rates, widths or buffer sizes, or claiming interactions between them. More seeds and longer runs would be needed.

**Brief ambiguity:** the brief's sweep lists learning rates, hidden sizes and buffer sizes, but its loop only varies learning rate × hidden size. We ran that 3 × 3 grid plus a separate one-factor buffer sweep; the 27-configuration three-way factorial was **not** run.

### 4.5 Architectures (Stage 5.2) — 3 seeds, 350 episodes, $\alpha = 10^{-3}$

| Architecture | Topology | Parameters | Test return (mean ± SD across seeds) | Seeds at 500 |
| :--- | :--- | :---: | :---: | :---: |
| **Shallow DQN** | `4 → 128 → 128 → 2` | 17,410 | 333.3 ± 145.0 | 1 / 3 |
| **Deep DQN** | `4 → 256 → 128 → 64 → 2` | 42,562 | 431.1 ± 119.3 | 2 / 3 |
| **Wide DQN** | `4 → 512 → 2` | 3,586 | 341.7 ± 145.1 | 1 / 3 |

<p align="center">
  <img src="outputs/stage5_architecture_comparison.png" alt="Architecture Comparison" width="950"/>
</p>

Every architecture reached 500 with at least one seed, and the differences are within seed variation. The data **do not show that depth is necessary**. "Wide" has the fewest parameters, so depth and size are confounded; under a parsimony argument it would be the preferred model only if more seeds confirmed it performs as well.

---

## 🚀 5. Installation & Quickstart

### 5.1 Environment setup
```bash
cd CartPole_DQN_Project
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate
pip install -r requirements.txt
```
On a CPU-only machine you can install the smaller CPU build of PyTorch first: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.

### 5.2 Run the notebook
Open `notebooks/CartPole_DQN_Main.ipynb` and *Run All*. A full run retrains everything (about 25 minutes on a 2-core CPU; Stage 5 uses 2 worker processes). Set `RETRAIN = False` and `RUN_EXPERIMENTS = False` in the first code cell to reuse the saved checkpoint and `outputs/experiment_results.json`. A retrained agent only replaces the saved checkpoint if it scores at least as well on the held-out test seeds.

### 5.3 Load and evaluate the saved agent
Run from the project root (e.g. in `python` or a notebook started there):
```python
import torch
from src.trainer import load_model, evaluate_on_test_seeds

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
agent, history = load_model("saved_models/cartpole_dqn_best.pth", device=device)

scores = evaluate_on_test_seeds(agent, episodes=100, seed=42, device=device)  # held-out test seeds
print(f"Held-out test return: {scores.mean():.2f} ± {scores.std():.2f}")
```
Checkpoints contain only tensors and plain Python values, so `load_model` uses PyTorch's safe `weights_only=True` loading.

### 5.4 Interactive dashboard
```bash
python -m src.dashboard        # from the project root; writes outputs/dashboard.html
```
Open `outputs/dashboard.html` in any browser (it works offline). It shows the held-out result, the learning curves, a sandbox where the saved network balances the pole in a browser copy of the CartPole-v1 physics, and the Stage 5 results with every seed. The generator re-evaluates the checkpoint on the same test seeds and stops with an error if the results file no longer matches it, so rebuild it after retraining (the notebook's Stage 6 cell does this).

### 5.5 Tests
```bash
python -m pytest -q
```

---

## 🔬 6. Reproducibility & Future Extensions

* **Seeding:** `train_dqn(seed=...)` seeds Python, NumPy and PyTorch, the exploration generator, the replay buffer's sampler, and every environment reset, so each run gives the same result regardless of what ran before it. Stage 5 runs give identical results whether executed serially or in parallel. Exact numbers can still differ across PyTorch versions or hardware; tested versions are stored in `outputs/experiment_results.json`.
* **Future directions:**
  1. **Double DQN** to reduce max-operator overestimation, and a check of whether it reduces the late-training collapse seen in 4.1.
  2. **Prioritized Experience Replay**, weighting replay by $|\delta_t|$ (closer to the selectivity of biological replay).
  3. **More seeds and longer budgets** for Stage 5, so that configurations can actually be ranked.
  4. **A model-based comparison** (e.g. planning with the known CartPole dynamics) to make the habit vs. planning contrast concrete.

---

## 📚 7. References

1. Farrell, S., & Lewandowsky, S. (2018). *Computational Modeling of Cognition and Behavior*. Cambridge University Press.
2. Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518(7540), 529–533.
3. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
4. Schultz, W., Dayan, P., & Montague, P. R. (1997). A neural substrate of prediction and reward. *Science*, 275(5306), 1593–1599.
5. Pardo, F., Tavakoli, A., Levdik, V., & Kormushev, P. (2018). Time limits in reinforcement learning. *Proceedings of the 35th International Conference on Machine Learning*, PMLR 80, 4045–4054.
6. Daw, N. D., Niv, Y., & Dayan, P. (2005). Uncertainty-based competition between prefrontal and dorsolateral striatal systems for behavioral control. *Nature Neuroscience*, 8(12), 1704–1711.
7. Daw, N. D., O'Doherty, J. P., Dayan, P., Seymour, B., & Dolan, R. J. (2006). Cortical substrates for exploratory decisions in humans. *Nature*, 441(7095), 876–879.
8. Wilson, M. A., & McNaughton, B. L. (1994). Reactivation of hippocampal ensemble memories during sleep. *Science*, 265(5172), 676–679.
9. Padoa-Schioppa, C., & Assad, J. A. (2006). Neurons in the orbitofrontal cortex encode economic value. *Nature*, 441(7090), 223–226.
