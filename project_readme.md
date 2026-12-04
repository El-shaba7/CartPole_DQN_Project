# 🧠 The Curious CartPole: Deep Q-Learning & Computational Cognitive Modeling

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Gymnasium](https://img.shields.io/badge/Gymnasium-CartPole--v1-00897B?style=for-the-badge)
![Status](https://img.shields.io/badge/Evaluation-500.0%20%C2%B1%200.0%20(100%25)-brightgreen?style=for-the-badge)
![Domain](https://img.shields.io/badge/Domain-Computational%20Cognitive%20Science-purple?style=for-the-badge)

> **A modular, research-grade Deep Q-Network (DQN) implementation investigating value-based decision making, continuous sensorimotor control, and model parsimony—grounded in the computational modeling framework of *Farrell & Lewandowsky (2018)*.**

---

## 🎬 Live Telemetry Demonstration (500 / 500 Ceiling Mastery)

Our trained **Shallow DQN** agent (`2 × 128` MLP) achieves **100% ceiling mastery (`500.00 ± 0.00` steps across 50 independent greedy test episodes)**. The custom 2×-supersampled 2D physics renderer below displays live kinematics, rotating spoked wheels, active force thrusters, and real-time neural $Q$-value estimates:

<p align="center">
  <img src="outputs/cartpole_trained_agent.gif" alt="Trained DQN Agent Telemetry Demo" width="800"/>
</p>

---

## 🧬 1. Cognitive Science & Neurobiological Grounding

Rather than treating Deep Reinforcement Learning purely as a black-box engineering optimizer, this project explicitly maps each algorithmic mechanism in Deep Q-Learning to established **neurobiological and cognitive processes**:

| DQN Component | Mathematical Formulation | Cognitive & Neurobiological Analog |
| :--- | :--- | :--- |
| **Q-Network $Q(s, a; \theta)$** | Non-linear MLP mapping $s \in \mathbb{R}^4 \to \mathbb{R}^2$ | **Orbitofrontal Cortex (OFC) & Ventral Striatum:** Encodes expected subjective action-values across continuous sensorimotor states. |
| **Temporal-Difference (TD) Error** | $\delta_t = r_t + \gamma \max_{a'} Q_{\theta^-}(s_{t+1}, a') - Q_\theta(s_t, a_t)$ | **Midbrain Dopamine (VTA / SNc):** Phasic dopaminergic bursts mathematically mirror Reward Prediction Errors (RPEs) driving synaptic plasticity (*Schultz et al., 1997*). |
| **Experience Replay Buffer** | Uniform mini-batch sampling $\mathcal{B} \sim \mathcal{D}$ | **Hippocampal Sharp-Wave Ripples:** Offline memory consolidation and interleaved replay that breaks temporal autocorrelation and prevents catastrophic forgetting. |
| **Frozen Target Network ($Q_{\theta^-}$)** | Periodic weight synchronization every $C$ episodes | **Slow Cortical Consolidation:** Stabilizes long-term value representations against volatile, high-variance online updates. |
| **$\epsilon$-Greedy Decay Policy** | $\epsilon_t = \epsilon_{\text{end}} + (\epsilon_{\text{start}} - \epsilon_{\text{end}})e^{-t/\tau}$ | **Prefrontal–Basal Ganglia Arbitration:** Transitions behavior from early curiosity-driven exploration (PFC) to habitual, low-variance motor execution (Dorsal Striatum). |
| **Model Parsimony** | Shallow (`17.4k`) vs. Deep (`42.6k`) vs. Wide (`3.6k`) | **Occam's Razor (*Farrell & Lewandowsky, 2018*):** Selecting the simplest computational architecture that achieves optimal behavioral competence. |

---

## 📐 2. Mathematical Framework

The `CartPole-v1` inverted pendulum is formulated as a Markov Decision Process (MDP) defined by the tuple $(\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$:

* **Continuous State Space ($\mathcal{S} \subset \mathbb{R}^4$):**
  $$s_t = \begin{bmatrix} x_t & \dot{x}_t & \theta_t & \dot{\theta}_t \end{bmatrix}^\top$$
  representing Cart Position ($x \in [-2.4, 2.4]\text{ m}$), Cart Velocity ($\dot{x}$), Pole Angle ($\theta \in [-0.2095, 0.2095]\text{ rad}$), and Pole Angular Velocity ($\dot{\theta}$).
* **Discrete Action Space ($\mathcal{A} = \{0, 1\}$):** Apply a fixed horizontal force of $-10\text{ N}$ (**Push Left**) or $+10\text{ N}$ (**Push Right**).
* **Bellman Optimality Target:**
  $$y_j = \begin{cases} r_j & \text{if } s'_{j} \text{ is terminal} \\ r_j + \gamma \max_{a'} Q(s'_{j}, a'; \theta^-) & \text{otherwise} \end{cases}$$
* **Objective Function (with Gradient Clipping $\lVert \nabla_\theta \mathcal{L} \rVert_2 \le 1.0$):**
  $$\mathcal{L}(\theta) = \mathbb{E}_{(s, a, r, s', d) \sim \mathcal{D}} \left[ \left( y_j - Q(s, a; \theta) \right)^2 \right]$$

---

## 📂 3. Modular Project Architecture

The repository is structured for clean separation of concerns, strict reproducibility, and easy extensibility:

```text
CartPole_DQN_Project/
│
├── notebooks/
│   └── CartPole_DQN_Main.ipynb          # Master interactive notebook (Stages 1–5)
│
├── src/
│   ├── __init__.py
│   ├── replay_buffer.py                 # Circular FIFO Experience Replay Buffer (deque)
│   ├── models.py                        # DQN (Shallow), DeepDQN, WideDQN & factory helper
│   ├── trainer.py                       # Bellman update, target sync, validation & checkpointing
│   └── visualizer.py                    # Publication-grade GridSpec plots & HD Telemetry GIF renderer
│
├── saved_models/
│   └── cartpole_dqn_best.pth            # Best validation checkpoint (500.00 ± 0.00 test return)
│
├── outputs/
│   ├── stage4_learning_curves.png       # 3-Panel Training Dynamics, Validation & TD Error
│   ├── stage4_policy_heatmap.png        # 3-Panel Decision Boundary, Q-Advantage & Phase Portrait
│   ├── cartpole_trained_agent.gif       # Custom HD 2D Physics Renderer with Live Q-Value HUD
│   ├── stage5_hyperparam_heatmap.png    # 3×3 Learning Rate × Hidden Capacity Sensitivity Heatmap
│   └── stage5_architecture_comparison.png # 3-Panel Shallow vs. Deep vs. Wide Parsimony Analysis
│
├── report/
│   └── Project_Report.md                # Full academic report & analysis
│
├── requirements.txt                     # Pinned Python dependencies
└── README.md                            # Project documentation (this file)
```

---

## 📊 4. Experimental Results & Visual Diagnostics

### 4.1 Baseline Training & Mastery (Stage 3 & Stage 4)
* **Random Policy Baseline:** $\approx 22.4 \pm 11.8$ steps.
* **Trained Shallow DQN (`2 × 128`, 500 Episodes, $\alpha = 10^{-3}, \gamma = 0.99$):**
  * **Final Greedy Evaluation (50 Test Episodes, $\epsilon = 0.0$):** **`500.00 ± 0.00`**
  * **Min / Max Return:** **`500 / 500`**
  * **Success Rate:** **`100.0%`**

<p align="center">
  <img src="outputs/stage4_learning_curves.png" alt="DQN Learning Curves" width="900"/>
</p>

* **Key Observation:** Pure greedy validation first hits the theoretical ceiling (`500.0`) at **Episode 400**. Automatic validation checkpointing effectively insulates the final deployed policy from transient off-policy bootstrapping oscillations (visible at Episode 450).

---

### 4.2 Learned Policy Geometry & Angular Phase-Space Control
To verify that the network internalized Newtonian balancing physics rather than memorizing trajectories, we visualize its decision boundary $Q(s, \text{Right}) - Q(s, \text{Left}) = 0$ across both $(x, \theta)$ and the angular phase portrait $(\theta, \dot{\theta})$:

<p align="center">
  <img src="outputs/stage4_policy_heatmap.png" alt="Policy Geometry and Phase Portrait" width="950"/>
</p>

* **Boundary Avoidance (Panels A & B):** Near track edges ($x \to \pm 2.4\text{ m}$), the zero-advantage contour curves inward, showing proactive centering behavior.
* **Predictive Damping (Panel C):** The diagonal decision boundary in $(\theta, \dot{\theta})$ space confirms that the agent integrates both pole angle and angular velocity to brake momentum before crossing the vertical equilibrium.

---

### 4.3 Hyperparameter Sensitivity Sweep (Stage 5.1)
We systematically evaluated a $3 \times 3$ grid of **Learning Rates** ($\alpha \in \{10^{-2}, 10^{-3}, 10^{-4}\}$) and **Hidden Layer Dimensions** ($\{64, 128, 256\}$) over 200 episodes ($\tau = 70$):

| Learning Rate ($\alpha$) | Hidden = 64 (Mean ± SD) | Hidden = 128 (Mean ± SD) | Hidden = 256 (Mean ± SD) |
| :--- | :---: | :---: | :---: |
| **`1e-2` (Aggressive)** | $161.9 \pm 35.1$ *(No Conv.)* | $137.1 \pm 9.2$ *(No Conv.)* | **$500.0 \pm 0.0$** *(Ep 199)* |
| **`1e-3` (Balanced)** | $270.9 \pm 107.9$ *(Ep 75)* | $200.8 \pm 21.9$ *(Ep 125)* | $279.9 \pm 10.1$ *(Ep 199)* |
| **`1e-4` (Conservative)** | $317.7 \pm 116.1$ *(Ep 175)* | $288.7 \pm 78.2$ *(Ep 125)* | $281.4 \pm 80.2$ *(Ep 75)* |

<p align="center">
  <img src="outputs/stage5_hyperparam_heatmap.png" alt="Hyperparameter Sweep Heatmap" width="900"/>
</p>

* **Insight:** Aggressive step sizes ($\alpha = 10^{-2}$) destabilize low-capacity networks (`64`, `128`), whereas high-capacity networks (`256`) absorb large updates to reach `500.0 ± 0.0`. Moderate step sizes ($\alpha \in \{10^{-3}, 10^{-4}\}$) reliably surpass the `195` threshold across **100% of tested capacities**, converging as early as **Episode 75**.

---

### 4.4 Neural Architecture Comparison & Model Parsimony (Stage 5.2)
Comparing three distinct topologies under identical training conditions ($\alpha = 10^{-3}$, 350 episodes, $\tau = 110$):

| Architecture | Network Topology | Trainable Parameters | Greedy Test Return (20-ep) |
| :--- | :--- | :---: | :---: |
| **Shallow DQN (Optimal)** | `4 → 128 → 128 → 2` | `17,410` | **`500.0 ± 0.0`** |
| **Deep DQN** | `4 → 256 → 128 → 64 → 2` | `42,562` | **`500.0 ± 0.0`** |
| **Wide DQN** | `4 → 512 → 2` | `3,586` | $240.2 \pm 50.0$ |

<p align="center">
  <img src="outputs/stage5_architecture_comparison.png" alt="Architecture Comparison" width="950"/>
</p>

* **Parsimony Conclusion:** A single hidden layer (`Wide DQN`) lacks the hierarchical depth required to cleanly decouple non-linear interactions between linear and angular kinematics (`240.2 ± 50.0`). Both `Shallow DQN` and `Deep DQN` achieve flawless `500.0 ± 0.0` mastery, making **`Shallow DQN`** the optimal cognitive model under Occam's Razor—delivering maximal competence with **59% fewer parameters** than `Deep DQN`.

---

## 🚀 5. Installation & Quickstart

### 5.1 Environment Setup
```bash
# 1. Clone or navigate to the project directory
cd CartPole_DQN_Project

# 2. Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### 5.2 Running the Experiments
Launch Jupyter Notebook or VS Code and open `notebooks/CartPole_DQN_Main.ipynb` to execute the full pipeline interactively.

### 5.3 Loading the Pre-Trained Optimal Agent
You can evaluate the saved `500/500` checkpoint directly without retraining:
```python
import torch
import gymnasium as gym
from src.trainer import load_model, validate_agent

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
agent, history = load_model("saved_models/cartpole_dqn_best.pth", device=device)

env = gym.make("CartPole-v1")
scores = validate_agent(env, agent, episodes=20, device=device, return_all=True)
print(f"Loaded Agent Return: {scores.mean():.2f} ± {scores.std():.2f}")
env.close()
```

---

## 🔬 6. Reproducibility & Future Extensions

* **Deterministic Seeding:** All experiments fix `SEED = 42` across Python's `random`, `numpy`, `torch`, and `Gymnasium` environment resets.
* **Future Research Directions:**
  1. **Double DQN (DDQN):** Decoupling action selection from value evaluation to eliminate max-operator overestimation bias.
  2. **Prioritized Experience Replay (PER):** Weighting hippocampal replay probability by $|\delta_t|$ to prioritize surprising, high-prediction-error transitions.
  3. **Intrinsic Curiosity Module (ICM):** Adding forward-model prediction error as an intrinsic epistemic reward bonus.

---

## 📚 7. References

1. **Farrell, S., & Lewandowsky, S. (2018).** *Computational Modeling of Cognition and Behavior*. Cambridge University Press.
2. **Mnih, V., Kavukcuoglu, K., Silver, D., et al. (2015).** Human-level control through deep reinforcement learning. *Nature*, 518(7540), 529–533.
3. **Sutton, R. S., & Barto, A. G. (2018).** *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
4. **Schultz, W., Dayan, P., & Montague, P. R. (1997).** A neural substrate of prediction and reward. *Science*, 275(5306), 1593–1599.