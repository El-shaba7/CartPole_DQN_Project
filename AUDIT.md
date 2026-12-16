# Project Audit — The Curious CartPole (DQN)

Audit of the project against `DRL_Project_Fall2026.pdf` (stages, deliverables and grading rubric), with a record of every change made and how it was checked.

## 1. Requirement checklist

| Brief requirement | Where | Status |
| :--- | :--- | :--- |
| **Stage 1** CartPole-v1 setup, state/action spaces printed | Notebook §1.1 | ✅ |
| Random-agent baseline + reward histogram | Notebook §1.2, `outputs/stage1_random_baseline_hist.png` | ✅ now seeded (actions were unseeded) |
| Visualise environment dynamics | Notebook §1.2, `outputs/stage1_random_episode_dynamics.png` | ✅ added |
| Observations on state-variable ranges and meanings | Notebook §1.3 | ✅ corrected (v1 threshold is 475, not 195) |
| **Stage 2** Replay buffer, Q-network, ε-greedy | `src/replay_buffer.py`, `src/models.py`, notebook §2 | ✅ |
| **Stage 3** Bellman update, target network, ε decay | `src/trainer.py` | ✅ truncation bug fixed |
| Training / validation split, periodic validation | `src/trainer.py`, notebook §3 | ✅ disjoint train / validation / test seeds |
| Loss and reward tracking | `history` in checkpoint, notebook §4.1 | ✅ |
| **Stage 4** Learning curves | `outputs/stage4_learning_curves.png` | ✅ regenerated |
| Policy visualisation | `outputs/stage4_policy_heatmap.png` | ✅ regenerated |
| Video/GIF of trained agent | `outputs/cartpole_trained_agent.gif` | ✅ regenerated |
| Model save / load | `save_model` / `load_model`, notebook §4.2, tests | ✅ fixed for Deep/Wide; safe loading |
| Hyperparameter-effect analysis | Notebook §5, report §5 | ✅ multi-seed |
| **Stage 5** Systematic hyperparameter testing | `src/experiments.py`, notebook §5 | ✅ 3 × 3 grid + buffer sweep, 3 seeds each |
| Architecture comparison | `src/experiments.py`, notebook §5.2 | ✅ 3 seeds |
| Report: intro, method, results, analysis (incl. exploration vs. exploitation), discussion (challenges, biological parallels, limitations), conclusion & repository | `report/The_Curious_CartPole_Report.docx` | ✅ figures inserted, Discussion and §4.3 added |
| Clean, commented code | `src/` | ✅ |

## 2. Issues found and fixed

| # | Issue (verified before fixing) | Fix | Files |
| :--- | :--- | :--- | :--- |
| 1 | **Time-limit truncation stored as terminal.** `done = terminated or truncated` made the Bellman target drop future value at step 500, although the pole had not fallen. | Only `terminated` masks bootstrapping; old behaviour kept behind `terminal_on_truncation=True` for comparison. Test added. | `src/trainer.py`, `src/replay_buffer.py`, `tests/test_core.py` |
| 2 | **Training not reproducible.** Two identical calls with all global seeds set gave different histories (checked): validation envs were unseeded and greedy evaluation consumed the training RNG. | `train_dqn` seeds everything from `seed`; exploration uses its own generator; the buffer has its own seeded sampler; greedy `act()` draws no random numbers. | `src/trainer.py`, `src/models.py`, `src/replay_buffer.py` |
| 3 | **Validation / test not separated or seeded.** Validation and the "50 test episodes" used unseeded resets of fresh environments. | Disjoint seed ranges: training `seed+k`, validation `seed+10,000+i` (same set every check), test `seed+20,000+i`. Final score on 100 held-out test seeds. | `src/trainer.py`, notebook |
| 4 | **Save/load broken for Deep and Wide networks.** `save_model` read a non-existent `arch` attribute and always wrote `"shallow"`, so a Deep/Wide checkpoint could not be reloaded. | Each class records `arch`; round-trip tested for all three. | `src/models.py`, `tests/test_core.py` |
| 5 | **Checkpoint needed unsafe unpickling** (`weights_only=False`): NumPy scalars in the history. | History saved as plain Python types; `load_model` uses `weights_only=True` (opt-in `allow_unsafe_pickle` for old files). Original checkpoint was re-saved in safe format with identical weights before being compared. | `src/trainer.py` |
| 6 | **Random baseline not reproducible** (`env.action_space` unseeded): README said 22.4 ± 11.8, notebook printed 23.62 ± 13.21. | Action space seeded; baseline now 25.2 ± 14.1 every run. | notebook |
| 7 | **Default paths only worked from `notebooks/`** (`../saved_models/...`). | Defaults resolved from the project root; notebook finds the root itself. | `src/trainer.py`, `src/visualizer.py`, notebook |
| 8 | **Stale, out-of-order notebook outputs** (Stage 5 cells had execution counts 3–4 from a different kernel session; markdown said 300 episodes, code ran 200). | Notebook rebuilt and executed top to bottom; text matches code. | notebook |
| 9 | **Stage 5 based on one seed**, with conclusions (LR × width interaction, "depth is essential") drawn from single runs. | 3 seeds per configuration, held-out test scoring, results saved per seed to JSON. The earlier conclusions did not reproduce and were removed. | `src/experiments.py`, `src/visualizer.py`, notebook, README, report |
| 10 | **Convergence metric sentinel** tied to 200 episodes ("Ep 199" shown as converged only at the final check). | Explicit "never" / count of seeds reaching 195. | `src/visualizer.py`, `src/experiments.py` |
| 11 | **Report figures missing** ("INSERT FIGURE n HERE" placeholders). | All figures inserted; two new figures (exploration, buffer). | report |
| 12 | **Report/README claims not supported** — e.g. replay buffer "backed by collections.deque, O(1)", "pinned dependencies", `report/Project_Report.md` link, "delayed failure penalties", "Newtonian physics internalised", "every component is a formal analog", target network = "slow cortical consolidation" presented as fact. | Rewritten to match the code and results; cognitive links presented as analogies with stated limits and citations. | README, report, notebook, docstrings |
| 13 | **Report missing brief sections**: Discussion (challenges, biological parallels incl. model-free vs. model-based), exploration vs. exploitation analysis, code repository in conclusion. | Added §4.3, §6.1–6.4, §7 repository paragraph. | report |
| 14 | **Line-ending churn:** the only uncommitted changes in the original repo were CRLF conversions of 3 files. | Normalised to LF; added `.gitattributes`. | `.gitattributes`, text files |
| 15 | Dependencies: unpinned list described as "pinned"; Pillow (imported directly) and pytest missing. | Minimum versions, tested versions noted. | `requirements.txt` |
| 16 | Figures never closed (memory growth in long sessions); bar labels overlapped data points. | `plt.close(fig)`; labels moved. | `src/visualizer.py` |
| 17 | **Dashboard out of date** (`dashboard.html`, made before the audit): it embedded the original checkpoint and the old single-seed results, claimed the agent "recovered" after its collapse, and declared Shallow DQN "the parsimonious choice". Its generator (`src/dashboard.py`) was not in the project. | Generator and template added; the page now reads the current checkpoint and `experiment_results.json`, re-evaluates the checkpoint on the held-out seeds and refuses to build if the numbers disagree. Stage 5 panels show every seed and no longer pick a winner. Stage 6 notebook cell added. | `src/dashboard.py`, `src/templates/dashboard.html`, `tests/test_dashboard.py`, notebook, README |

## 3. Ambiguities in the brief and decisions taken

* **Sweep factors:** the brief lists learning rates, hidden sizes *and* buffer sizes, but its loop only varies learning rate × hidden size. We ran that 3 × 3 grid exactly and a separate one-factor buffer sweep (1k / 10k / 50k). The 27-configuration factorial was **not** run.
* **`convergence_episode = np.argmax(train_rewards > 195)`** returns 0 when the threshold is never reached; we report "never" instead and use validation checks, not noisy training returns.
* **Solved threshold:** the brief uses 195 (CartPole-v0). Gymnasium's CartPole-v1 threshold is 475. Both are shown; the deployed agent meets both on held-out test seeds.
* **Terminal flag:** the brief's example stores `terminated or truncated`; we deviate deliberately (issue 1) and say so in the notebook and report.
* **`render_mode='human'`:** not used, so the notebook runs headless; the agent is shown as a GIF.

## 4. Checkpoint decision

The original checkpoint scored 500.0 ± 0.0 on the 100 held-out test seeds. The retrained agent (fixed code, seed 42, deployed weights from episode 275) also scored 500.0 ± 0.0 on the same seeds, and it can be reproduced from the code, so it replaced the original (the notebook only replaces a checkpoint when the new one is at least as good). The original is still in Git history: `git show HEAD:saved_models/cartpole_dqn_best.pth > original.pth` (load it with `allow_unsafe_pickle=True`).

## 5. Verification performed

* Dashboard checked in headless Chrome (desktop, mobile, dark mode): no console errors; the in-page network and the saved PyTorch model pick the same action on 200 random states (max Q difference 6e-6); the sandbox balanced the pole for 500/500 steps in 5 of 5 runs.
* `python -m pytest -q`: 14 tests pass (buffer overwrite and seeded sampling, greedy action not consuming RNG, save/load for all three architectures with safe loading, training reproducibility, seeded validation and mode restore, truncation not stored as terminal, Bellman masking, saved checkpoint scores ≥ 475, dashboard matches checkpoint and results).
* Notebook executed end to end from a clean kernel twice (about 24 minutes each on 2 CPU cores, no errors). Every Stage 5 number, the main-agent result and the baseline were identical between the two runs (timings aside); an additional interrupted run also retrained the main agent to bit-identical weights and history.
* Serial vs. parallel Stage 5 runs give identical results (checked on a small configuration).
* README quickstart code run from the project root: loads the checkpoint with safe loading and scores 500.0 ± 0.0 on 100 held-out test seeds.
* Report re-rendered to PDF and checked page by page; DOCX schema validation passed.

## 6. Not verified / remaining gaps

* Stage 5 uses 3 seeds and short budgets; it can show instability but cannot rank close configurations.
* Results were produced with PyTorch 2.14.1 (CUDA build, run on CPU), Gymnasium 1.4.0, NumPy 2.5.3, Python 3.13. Other versions or hardware may give different numbers.
* The GitHub repository could not be checked from here. The report now links `https://github.com/El-shaba7/CartPole_DQN_Project` (the repo's configured `origin`); the previous report linked `.../Curious-CartPole-DQN`. Confirm which one is public before submitting.
* Changes are uncommitted; review them with `git status` / `git diff` and commit when satisfied.
