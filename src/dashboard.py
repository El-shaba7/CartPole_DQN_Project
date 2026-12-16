"""
Build the self-contained run dashboard (outputs/dashboard.html).

    python -m src.dashboard            # from the project root

The dashboard is generated from project files only:
  * saved_models/cartpole_dqn_best.pth   -> weights (for the in-browser policy sandbox),
                                            training history, architecture
  * outputs/experiment_results.json      -> Stage 5 sweeps and architecture comparison
It also re-runs two cheap, seeded evaluations so the headline numbers come straight from the
checkpoint: the random-policy baseline (same seeds as the notebook) and the greedy evaluation on
the 100 held-out test seeds. Both are checked against the values the notebook recorded.
"""

import argparse
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from src.trainer import DEFAULT_CHECKPOINT, PROJECT_ROOT, TEST_SEED_OFFSET, evaluate_on_test_seeds, load_model

TEMPLATE = Path(__file__).resolve().parent / "templates" / "dashboard.html"
DEFAULT_RESULTS = PROJECT_ROOT / "outputs" / "experiment_results.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "dashboard.html"
PLACEHOLDER = "/*__DATA__*/null"


def _describe(scores) -> dict:
    s = np.asarray(scores, dtype=float)
    return {"n": int(s.size), "mean": float(s.mean()), "std": float(s.std()), "median": float(np.median(s)),
            "min": float(s.min()), "max": float(s.max()), "success_rate": float(np.mean(s >= 500.0))}


def random_baseline(episodes: int = 100, seed: int = 42) -> dict:
    """Same procedure and seeds as the notebook's Stage 1.2 random agent."""
    env = gym.make("CartPole-v1")
    env.action_space.seed(seed)
    rewards = []
    try:
        for ep in range(episodes):
            env.reset(seed=seed + ep)
            total, done = 0.0, False
            while not done:
                _, r, terminated, truncated, _ = env.step(env.action_space.sample())
                total += float(r)
                done = terminated or truncated
            rewards.append(total)
    finally:
        env.close()
    return _describe(rewards)


def export_layers(model: torch.nn.Module) -> list:
    """Linear layers in order (ReLU between them), as row-major float lists for the browser forward pass."""
    layers = []
    for m in model.network:
        if isinstance(m, torch.nn.Linear):
            layers.append({"in": m.in_features, "out": m.out_features,
                           "w": [round(float(v), 7) for v in m.weight.detach().cpu().numpy().ravel()],
                           "b": [round(float(v), 7) for v in m.bias.detach().cpu().numpy().ravel()]})
        elif not isinstance(m, torch.nn.ReLU):
            raise ValueError(f"unsupported layer for the dashboard: {m}")
    return layers


def numpy_forward(layers: list, states: np.ndarray) -> np.ndarray:
    """Reference forward pass over the exported (rounded) weights; used to check the export."""
    x = np.asarray(states, dtype=np.float64)
    for i, L in enumerate(layers):
        x = x @ np.array(L["w"]).reshape(L["out"], L["in"]).T + np.array(L["b"])
        if i < len(layers) - 1:
            x = np.maximum(x, 0.0)
    return x


def _check_close(label, ours, recorded, tol=1e-6):
    if recorded is not None and abs(float(ours) - float(recorded)) > tol:
        raise RuntimeError(f"{label}: dashboard evaluation gives {ours}, but the notebook recorded {recorded}. "
                           "The checkpoint or results file may be out of date; rerun the notebook.")


def collect(checkpoint=DEFAULT_CHECKPOINT, results=DEFAULT_RESULTS, test_episodes: int = 100) -> dict:
    checkpoint, results = Path(checkpoint), Path(results)
    model, history = load_model(checkpoint)
    ck_raw = torch.load(checkpoint, map_location="cpu", weights_only=True)
    seed = int((history.get("config") or {}).get("seed", 42))

    layers = export_layers(model)
    probe = np.random.default_rng(0).uniform([-2.4, -2, -0.21, -2.5], [2.4, 2, 0.21, 2.5], size=(256, 4))
    with torch.no_grad():
        q_torch = model(torch.as_tensor(probe, dtype=torch.float32)).numpy()
    max_err = float(np.abs(numpy_forward(layers, probe) - q_torch).max())
    if max_err > 1e-3:
        raise RuntimeError(f"exported weights do not reproduce the network (max error {max_err})")

    final_scores = evaluate_on_test_seeds(model, episodes=test_episodes, seed=seed)
    final_eval = _describe(final_scores)
    baseline = random_baseline(100, seed)

    res = {}
    if results.exists():
        with open(results, encoding="utf-8") as f:
            res = json.load(f)
        main = res.get("main_agent", {})
        if main.get("test_episodes") == test_episodes:
            _check_close("held-out test mean", final_eval["mean"], main.get("test_mean"))
        _check_close("random baseline mean", baseline["mean"], main.get("random_baseline_mean"))
        res["source"] = str(results.relative_to(PROJECT_ROOT)) if results.is_relative_to(PROJECT_ROOT) else str(results)
        res["saved_at"] = datetime.fromtimestamp(results.stat().st_mtime).isoformat(timespec="seconds")
    res["final_evaluation"] = final_eval
    res["random_baseline"] = baseline

    loss_eps = history.get("loss_episodes") or []
    if loss_eps and loss_eps != list(range(loss_eps[0], loss_eps[0] + len(loss_eps))):
        raise RuntimeError("loss_episodes are not contiguous; the dashboard's loss chart assumes they are")
    hist = {
        "training_rewards": history.get("training_rewards", []),
        "epsilons": history.get("epsilons", []),
        "losses": history.get("losses", []),
        "loss_offset": loss_eps[0] if loss_eps else 0,
        "validation_rewards": [list(v) for v in history.get("validation_rewards", [])],
        "best_val_reward": history.get("best_val_reward"),
        "deployed_episode": history.get("deployed_episode"),
        "val_episodes": (history.get("config") or {}).get("val_episodes"),
        "config": history.get("config"),
    }

    with open(checkpoint, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "checkpoint": {"file": checkpoint.name, "sha256": sha, "arch": ck_raw.get("arch", "shallow"),
                       "state_dim": ck_raw["state_dim"], "action_dim": ck_raw["action_dim"],
                       "hidden_dim": ck_raw["hidden_dim"], "params": int(sum(p.numel() for p in model.parameters())),
                       "topology": [layers[0]["in"]] + [L["out"] for L in layers]},
        "history": hist,
        "model": {"layers": layers, "export_max_abs_error": max_err},
        "results": res,
        "evaluation_note": (f"Recomputed when this page was generated: {test_episodes} greedy episodes on test seeds "
                            f"{seed + TEST_SEED_OFFSET}–{seed + TEST_SEED_OFFSET + test_episodes - 1}; random baseline on "
                            f"seeds {seed}–{seed + 99} (same as the notebook)."),
        "versions": res.get("versions") or {"torch": torch.__version__, "gymnasium": gym.__version__, "numpy": np.__version__},
    }


def build_dashboard(checkpoint=DEFAULT_CHECKPOINT, results=DEFAULT_RESULTS, output=DEFAULT_OUTPUT,
                    test_episodes: int = 100) -> Path:
    data = collect(checkpoint, results, test_episodes)
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count(PLACEHOLDER) != 1:
        raise RuntimeError("dashboard template is missing its data placeholder")
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp")
    tmp.write_text(template.replace(PLACEHOLDER, payload), encoding="utf-8")
    os.replace(tmp, output)
    fe = data["results"]["final_evaluation"]
    print(f"🧭 Dashboard written to: {output}  (held-out test {fe['mean']:.2f} ± {fe['std']:.2f} over {fe['n']} episodes)")
    return output


def main():
    ap = argparse.ArgumentParser(description="Build the CartPole DQN run dashboard.")
    ap.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    ap.add_argument("--results", default=str(DEFAULT_RESULTS))
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--test-episodes", type=int, default=100)
    a = ap.parse_args()
    build_dashboard(a.checkpoint, a.results, a.output, a.test_episodes)


if __name__ == "__main__":
    main()
