"""Fast checks for the DQN components. Run from the project root with:  python -m pytest -q"""
import numpy as np
import pytest
import torch
import gymnasium as gym

import src.trainer as trainer
from src.models import DQN, DeepDQN, WideDQN, build_q_network
from src.replay_buffer import ReplayBuffer
from src.trainer import (DEFAULT_CHECKPOINT, evaluate_on_test_seeds, load_model, save_model, train_dqn,
                         validate_agent)


def test_replay_buffer_capacity_and_overwrite():
    buf = ReplayBuffer(capacity=5, seed=0)
    for i in range(12):
        buf.push(np.full(4, i, dtype=np.float32), i % 2, 1.0, np.full(4, i + 1, dtype=np.float32), False)
    assert len(buf) == 5
    stored = sorted(int(t[0][0]) for t in buf.buffer)
    assert stored == [7, 8, 9, 10, 11]  # oldest transitions were overwritten (FIFO)


def test_replay_buffer_sampling_is_seeded_and_shaped():
    def filled(seed):
        b = ReplayBuffer(capacity=100, seed=seed)
        for i in range(50):
            b.push(np.random.rand(4), 1, 1.0, np.random.rand(4), i == 49)
        return b
    np.random.seed(0)
    a = filled(3).sample(16)
    np.random.seed(0)
    b = filled(3).sample(16)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)
    s, act, r, ns, d = a
    assert s.shape == ns.shape == (16, 4) and act.shape == r.shape == d.shape == (16,)
    assert s.dtype == np.float32 and act.dtype == np.int64


def test_greedy_action_does_not_consume_global_rng():
    net = DQN(4, 2)
    np.random.seed(123)
    expected = np.random.random()
    np.random.seed(123)
    net.act(np.zeros(4, dtype=np.float32), epsilon=0.0)
    got = np.random.random()
    assert expected == got


@pytest.mark.parametrize("arch,cls", [("shallow", DQN), ("deep", DeepDQN), ("wide", WideDQN)])
def test_save_load_roundtrip_every_architecture(tmp_path, arch, cls):
    model, hist = train_dqn(arch=arch, episodes=3, val_freq=1, val_episodes=1, verbose=False)
    path = tmp_path / f"{arch}.pth"
    save_model(model, hist, path)
    loaded, hist2 = load_model(path)  # weights_only=True (safe) loading must work
    assert type(loaded) is cls
    x = torch.randn(32, 4)
    with torch.no_grad():
        assert torch.equal(model(x), loaded(x))
    assert hist2["deployed_episode"] == hist["deployed_episode"]


def test_training_is_reproducible():
    h1 = train_dqn(episodes=25, val_freq=10, val_episodes=2, seed=7, verbose=False)[1]
    h2 = train_dqn(episodes=25, val_freq=10, val_episodes=2, seed=7, verbose=False)[1]
    assert h1["training_rewards"] == h2["training_rewards"]
    assert h1["validation_rewards"] == h2["validation_rewards"]
    assert h1["losses"] == h2["losses"]


def test_validation_is_seeded_and_restores_mode():
    net = DQN(4, 2)
    net.train()
    env = gym.make("CartPole-v1")
    a = validate_agent(env, net, episodes=3, return_all=True, seed=100)
    b = validate_agent(env, net, episodes=3, return_all=True, seed=100)
    env.close()
    assert np.array_equal(a, b)
    assert net.training  # mode restored


@pytest.mark.parametrize("terminal_on_truncation", [False, True])
def test_time_limit_truncation_is_not_stored_as_terminal(monkeypatch, terminal_on_truncation):
    # A 5-step time limit: the pole cannot fall that fast, so every episode ends by truncation.
    real_make = gym.make
    monkeypatch.setattr(trainer.gym, "make", lambda name, **kw: real_make(name, max_episode_steps=5))
    recorded = []
    real_push = ReplayBuffer.push

    def spy(self, s, a, r, ns, done):
        recorded.append(done)
        return real_push(self, s, a, r, ns, done)

    monkeypatch.setattr(ReplayBuffer, "push", spy)
    train_dqn(episodes=4, batch_size=8, val_freq=10, val_episodes=1, verbose=False,
              terminal_on_truncation=terminal_on_truncation)
    assert len(recorded) == 20
    if terminal_on_truncation:  # legacy behaviour, kept only for comparison
        assert recorded == [False, False, False, False, True] * 4
    else:
        assert not any(recorded)


def test_bellman_target_masks_only_terminal_transitions():
    target = build_q_network("shallow", 4, 2, hidden_dim=8)
    for p in target.parameters():
        torch.nn.init.constant_(p, 0.0)
    with torch.no_grad():
        target.network[-1].bias.fill_(10.0)  # Q_target(s', .) = 10 everywhere
    buf = ReplayBuffer(capacity=2, seed=0)
    buf.push(np.zeros(4), 0, 1.0, np.zeros(4), True)
    buf.push(np.zeros(4), 0, 1.0, np.zeros(4), False)
    s, a, r, ns, d = buf.sample(2)
    with torch.no_grad():
        nq = target(torch.as_tensor(ns)).max(1)[0].numpy()
    y = r + 0.99 * nq * (1 - d)
    assert sorted(y.tolist()) == pytest.approx([1.0, 1.0 + 0.99 * 10.0])


@pytest.mark.skipif(not DEFAULT_CHECKPOINT.exists(), reason="no saved checkpoint")
def test_saved_checkpoint_loads_and_balances():
    agent, history = load_model(DEFAULT_CHECKPOINT)
    scores = evaluate_on_test_seeds(agent, episodes=5, seed=42)
    assert scores.mean() >= 475
    assert len(history["training_rewards"]) > 0
