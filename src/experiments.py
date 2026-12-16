"""
Stage 5 experiment runners: hyperparameter sweeps and architecture comparison.

Every configuration is trained once per seed. Each trained agent is then evaluated greedily
on held-out *test* seeds (see ``src.trainer.TEST_SEED_OFFSET``) that are never used for
training or checkpoint selection. Results are summarised across seeds, so differences can
be judged against seed-to-seed variability instead of a single run.
"""

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from src.trainer import PROJECT_ROOT, evaluate_on_test_seeds, train_dqn

DEFAULT_RESULTS_PATH = PROJECT_ROOT / "outputs" / "experiment_results.json"
SOLVED_THRESHOLD = 195.0  # threshold used in the assignment brief (CartPole-v0 convention)


def _first_check_at_or_above(validation_rewards, threshold=SOLVED_THRESHOLD):
    """Episode of the first validation check whose mean return is >= threshold, else None."""
    for ep, score in validation_rewards:
        if score >= threshold:
            return int(ep)
    return None


def run_single(job: dict) -> dict:
    """Train one configuration with one seed and evaluate it on the held-out test seeds."""
    torch.set_num_threads(1)  # identical results whether runs are executed serially or in parallel
    train_kwargs = dict(job["train_kwargs"])
    seed = int(job["seed"])
    test_episodes = int(job.get("test_episodes", 20))

    t0 = time.time()
    model, hist = train_dqn(seed=seed, verbose=False, **train_kwargs)
    scores = evaluate_on_test_seeds(model, episodes=test_episodes, seed=seed)
    return {
        "key": job["key"],
        "seed": seed,
        "test_mean": float(np.mean(scores)),
        "test_std": float(np.std(scores)),
        "test_min": float(np.min(scores)),
        "test_success_rate": float(np.mean(scores >= 500.0)),
        "first_val_at_195": _first_check_at_or_above(hist["validation_rewards"]),
        "best_val": float(hist["best_val_reward"]),
        "deployed_episode": hist["deployed_episode"],
        "validation_rewards": [[int(e), float(s)] for e, s in hist["validation_rewards"]],
        "train_episodes": len(hist["training_rewards"]),
        "env_steps": int(sum(hist["training_rewards"])),
        "params": int(sum(p.numel() for p in model.parameters())),
        "seconds": round(time.time() - t0, 1),
    }


def _run_jobs(jobs, n_jobs=1, verbose=True):
    results = []
    if n_jobs > 1:
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=get_context("spawn")) as pool:
            for res in pool.map(run_single, jobs):
                results.append(res)
                if verbose:
                    _print_run(res)
    else:
        for job in jobs:
            res = run_single(job)
            results.append(res)
            if verbose:
                _print_run(res)
    return results


def _print_run(r):
    conv = f"ep {r['first_val_at_195']}" if r["first_val_at_195"] is not None else "never"
    print(
        f"  {r['key']:<28} seed {r['seed']:<4} | test {r['test_mean']:6.1f} ± {r['test_std']:5.1f} "
        f"| first val ≥195: {conv:<6} | {r['seconds']:5.1f}s",
        flush=True,
    )


def summarise(runs):
    """Aggregate per-seed runs of one configuration."""
    means = np.array([r["test_mean"] for r in runs])
    firsts = [r["first_val_at_195"] for r in runs]
    reached = [f for f in firsts if f is not None]
    return {
        "n_seeds": len(runs),
        "seeds": [r["seed"] for r in runs],
        "test_mean_per_seed": means.tolist(),
        "test_mean": float(means.mean()),
        "test_sd_across_seeds": float(means.std(ddof=1)) if len(means) > 1 else 0.0,
        "seeds_reaching_195": len(reached),
        "seeds_at_500": int(np.sum(means >= 500.0)),
        "median_first_val_at_195": float(np.median(reached)) if reached else None,
        "params": runs[0]["params"],
    }


def _group(runs):
    grouped = {}
    for r in runs:
        grouped.setdefault(r["key"], []).append(r)
    return grouped


def hyperparameter_sweep(learning_rates, hidden_dims, seeds, episodes=200, epsilon_decay=70.0,
                         buffer_capacity=10000, test_episodes=20, n_jobs=1, verbose=True):
    """Full factorial learning-rate x hidden-width sweep (shallow 2-layer network)."""
    jobs = []
    for lr in learning_rates:
        for h in hidden_dims:
            for s in seeds:
                jobs.append({
                    "key": f"lr={lr:g}|hidden={h}",
                    "seed": s,
                    "test_episodes": test_episodes,
                    "train_kwargs": dict(arch="shallow", episodes=episodes, hidden_dim=h, lr=lr,
                                         buffer_capacity=buffer_capacity, epsilon_decay=epsilon_decay,
                                         val_freq=25, val_episodes=5),
                })
    runs = _run_jobs(jobs, n_jobs, verbose)
    return {
        "settings": {"learning_rates": list(learning_rates), "hidden_dims": list(hidden_dims), "seeds": list(seeds),
                     "episodes": episodes, "epsilon_decay": epsilon_decay, "buffer_capacity": buffer_capacity,
                     "test_episodes": test_episodes, "val_freq": 25, "val_episodes": 5},
        "summary": {k: summarise(v) for k, v in _group(runs).items()},
        "runs": runs,
    }


def buffer_size_sweep(buffer_sizes, seeds, lr=1e-3, hidden_dim=128, episodes=200, epsilon_decay=70.0,
                      test_episodes=20, n_jobs=1, verbose=True):
    """One-factor sweep of replay capacity with learning rate and width held fixed."""
    jobs = []
    for b in buffer_sizes:
        for s in seeds:
            jobs.append({
                "key": f"buffer={b}",
                "seed": s,
                "test_episodes": test_episodes,
                "train_kwargs": dict(arch="shallow", episodes=episodes, hidden_dim=hidden_dim, lr=lr,
                                     buffer_capacity=b, epsilon_decay=epsilon_decay, val_freq=25, val_episodes=5),
            })
    runs = _run_jobs(jobs, n_jobs, verbose)
    return {
        "settings": {"buffer_sizes": list(buffer_sizes), "seeds": list(seeds), "lr": lr, "hidden_dim": hidden_dim,
                     "episodes": episodes, "epsilon_decay": epsilon_decay, "test_episodes": test_episodes,
                     "val_freq": 25, "val_episodes": 5},
        "summary": {k: summarise(v) for k, v in _group(runs).items()},
        "runs": runs,
    }


def compare_architectures(archs, seeds, lr=1e-3, episodes=350, epsilon_decay=110.0, test_episodes=20,
                          n_jobs=1, verbose=True):
    """Shallow vs. Deep vs. Wide networks under identical training settings."""
    jobs = []
    for a in archs:
        for s in seeds:
            jobs.append({
                "key": a,
                "seed": s,
                "test_episodes": test_episodes,
                "train_kwargs": dict(arch=a, episodes=episodes, lr=lr, epsilon_decay=epsilon_decay,
                                     val_freq=25, val_episodes=5),
            })
    runs = _run_jobs(jobs, n_jobs, verbose)
    return {
        "settings": {"archs": list(archs), "seeds": list(seeds), "lr": lr, "episodes": episodes,
                     "epsilon_decay": epsilon_decay, "test_episodes": test_episodes, "val_freq": 25, "val_episodes": 5},
        "summary": {k: summarise(v) for k, v in _group(runs).items()},
        "runs": runs,
    }


def save_results(results: dict, path=DEFAULT_RESULTS_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1)
    print(f"🗂️ Experiment results saved to: {path}")


def load_results(path=DEFAULT_RESULTS_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def default_n_jobs() -> int:
    return max(1, min(2, os.cpu_count() or 1))
