"""Checks for the dashboard generator. Run from the project root:  python -m pytest -q"""
import json

import numpy as np
import pytest
import torch

from src.dashboard import DEFAULT_RESULTS, PLACEHOLDER, TEMPLATE, build_dashboard, numpy_forward
from src.trainer import DEFAULT_CHECKPOINT, load_model

needs_artifacts = pytest.mark.skipif(not (DEFAULT_CHECKPOINT.exists() and DEFAULT_RESULTS.exists()),
                                     reason="needs the saved checkpoint and outputs/experiment_results.json")


def _embedded(html: str) -> dict:
    line = next(l for l in html.split("\n") if l.startswith("const DATA = "))
    return json.loads(line[len("const DATA = "):].rstrip(";").replace("<\\/", "</"))


def test_template_has_single_placeholder():
    assert TEMPLATE.read_text(encoding="utf-8").count(PLACEHOLDER) == 1


@needs_artifacts
def test_dashboard_matches_checkpoint_and_results(tmp_path):
    out = build_dashboard(output=tmp_path / "dash.html", test_episodes=10)
    html = out.read_text(encoding="utf-8")
    assert PLACEHOLDER not in html
    data = _embedded(html)

    # Embedded weights reproduce the saved network's Q-values
    model, history = load_model(DEFAULT_CHECKPOINT)
    states = np.random.default_rng(3).uniform(-1, 1, size=(64, 4))
    with torch.no_grad():
        q = model(torch.as_tensor(states, dtype=torch.float32)).numpy()
    assert np.abs(numpy_forward(data["model"]["layers"], states) - q).max() < 1e-3

    # History and Stage 5 results are passed through unchanged
    assert data["history"]["deployed_episode"] == history["deployed_episode"]
    assert data["history"]["training_rewards"] == history["training_rewards"]
    results = json.loads(DEFAULT_RESULTS.read_text(encoding="utf-8"))
    for key in ("hyperparameter_sweep", "buffer_size_sweep", "architecture_comparison"):
        assert data["results"][key]["summary"] == results[key]["summary"]

    # Recomputed baseline equals the notebook's recorded value
    assert data["results"]["random_baseline"]["mean"] == pytest.approx(results["main_agent"]["random_baseline_mean"])
    assert data["results"]["final_evaluation"]["n"] == 10
