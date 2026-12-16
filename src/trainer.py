import copy
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym

from src.replay_buffer import ReplayBuffer
from src.models import build_q_network

# Project root (the folder that contains src/), so default paths work from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = PROJECT_ROOT / "saved_models" / "cartpole_dqn_best.pth"

# Disjoint environment-seed ranges keep training, validation and final testing separate:
#   training episode k  -> seed + k                      (k < 10,000)
#   validation episode i -> seed + VALIDATION_SEED_OFFSET + i   (same fixed set at every check)
#   test episode i       -> seed + TEST_SEED_OFFSET + i         (never used for model selection)
VALIDATION_SEED_OFFSET = 10_000
TEST_SEED_OFFSET = 20_000


def set_global_seeds(seed: int) -> None:
    """Seed Python, NumPy and PyTorch so that network initialisation is reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_batch(
    q_network: nn.Module,
    target_network: nn.Module,
    optimizer: optim.Optimizer,
    replay_buffer: ReplayBuffer,
    batch_size: int = 64,
    gamma: float = 0.99,
    device: torch.device = torch.device("cpu"),
) -> float:
    """
    Perform a single Bellman gradient descent step on a mini-batch from the Replay Buffer.

    Cognitive Science Analogy:
        The TD error (target_q - current_q) has the same form as the reward prediction error
        that phasic midbrain dopamine responses resemble (Schultz, Dayan & Montague, 1997).
        This is a functional analogy, not a claim that the two are the same mechanism.
    """
    states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

    # Convert NumPy arrays to PyTorch tensors on target device
    states_t = torch.as_tensor(states, dtype=torch.float32, device=device)
    actions_t = torch.as_tensor(actions, dtype=torch.int64, device=device).unsqueeze(1)
    rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1)
    next_states_t = torch.as_tensor(next_states, dtype=torch.float32, device=device)
    dones_t = torch.as_tensor(dones, dtype=torch.float32, device=device).unsqueeze(1)

    # Current Q(s, a) predicted by the online policy network
    current_q = q_network(states_t).gather(1, actions_t)

    # Bellman Target: r + gamma * max_a' Q_target(s', a') * (1 - done)
    # "done" here means a true terminal state; time-limit truncations keep bootstrapping.
    with torch.no_grad():
        next_q = target_network(next_states_t).max(dim=1, keepdim=True)[0]
        target_q = rewards_t + gamma * next_q * (1.0 - dones_t)

    # Compute MSE loss and backpropagate with gradient clipping for stability
    loss = nn.MSELoss()(current_q, target_q)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(q_network.parameters(), max_norm=1.0)
    optimizer.step()

    return float(loss.item())


def validate_agent(
    env: gym.Env,
    q_network: nn.Module,
    episodes: int = 10,
    device: torch.device = torch.device("cpu"),
    return_all: bool = False,
    seed: Optional[int] = None,
    epsilon: float = 0.0,
    rng: Optional[np.random.Generator] = None,
):
    """
    Evaluate the policy without learning. By default this is the greedy policy (epsilon = 0.0).

    Args:
        seed: If given, episode i is reset with ``seed + i`` so the same start states are
            used every time (reproducible, comparable evaluations). If None, the
            environment's current random state is used.
        epsilon: Exploration rate to evaluate with (only for the exploration analysis;
            validation and testing always use 0.0).
        rng: Generator for the epsilon draws (used only when epsilon > 0).
    """
    if epsilon > 0.0 and rng is None:
        rng = np.random.default_rng(seed)
    was_training = q_network.training
    q_network.eval()
    total_rewards = []

    for i in range(episodes):
        state, _ = env.reset(seed=None if seed is None else seed + i)
        episode_reward = 0.0
        terminated = truncated = False

        while not (terminated or truncated):
            action = q_network.act(state, epsilon=epsilon, device=device, rng=rng)
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += float(reward)

        total_rewards.append(episode_reward)

    q_network.train(was_training)
    if return_all:
        return np.array(total_rewards)
    return float(np.mean(total_rewards))


def evaluate_on_test_seeds(
    q_network: nn.Module,
    episodes: int = 100,
    seed: int = 42,
    env_name: str = "CartPole-v1",
    device: torch.device = torch.device("cpu"),
) -> np.ndarray:
    """Greedy evaluation on the held-out test seed range (never used for training or selection)."""
    env = gym.make(env_name)
    try:
        return validate_agent(
            env, q_network, episodes=episodes, device=device, return_all=True, seed=seed + TEST_SEED_OFFSET
        )
    finally:
        env.close()


def train_dqn(
    env_name: str = "CartPole-v1",
    arch: str = "shallow",
    episodes: int = 500,
    hidden_dim: int = 128,
    lr: float = 1e-3,
    buffer_capacity: int = 10000,
    batch_size: int = 64,
    gamma: float = 0.99,
    target_update_freq: int = 10,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.01,
    epsilon_decay: float = 150.0,
    val_freq: int = 25,
    val_episodes: int = 10,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
    verbose: bool = True,
    terminal_on_truncation: bool = False,
):
    """
    Complete Deep Q-Network (DQN) training pipeline with Experience Replay,
    Target Network stabilization, Exponential Epsilon Decay, and Periodic Validation.

    Reproducibility: every source of randomness (network initialisation, exploration,
    replay sampling, environment start states) is derived from ``seed``, so the same call
    gives the same result regardless of what ran before it.

    Args:
        terminal_on_truncation: If True, reproduces the original behaviour of treating the
            500-step time limit as a terminal state. Default False (correct handling: only
            ``terminated`` stops bootstrapping). Kept only for comparison experiments.

    Returns:
        (q_network, history): the network holding the best-validation weights, and a dict of
        metrics. ``history["deployed_episode"]`` is the episode whose weights were kept.
    """
    set_global_seeds(seed)
    rng = np.random.default_rng(seed)
    val_seed = seed + VALIDATION_SEED_OFFSET

    train_env = gym.make(env_name)
    val_env = gym.make(env_name)

    try:
        state_dim = int(train_env.observation_space.shape[0])
        action_dim = int(train_env.action_space.n)

        # Initialize online Q-network and frozen Target Q-network
        q_network = build_q_network(arch, state_dim, action_dim, hidden_dim=hidden_dim, device=device)
        target_network = build_q_network(arch, state_dim, action_dim, hidden_dim=hidden_dim, device=device)
        target_network.load_state_dict(q_network.state_dict())
        target_network.eval()

        optimizer = optim.Adam(q_network.parameters(), lr=lr)
        replay_buffer = ReplayBuffer(capacity=buffer_capacity, seed=seed)

        history = {
            "training_rewards": [],
            "validation_rewards": [],
            "losses": [],
            "loss_episodes": [],
            "epsilons": [],
            "best_val_reward": -float("inf"),
            "deployed_episode": None,
            "config": {
                "env_name": env_name, "arch": arch, "episodes": episodes, "hidden_dim": hidden_dim,
                "lr": lr, "buffer_capacity": buffer_capacity, "batch_size": batch_size, "gamma": gamma,
                "target_update_freq": target_update_freq, "epsilon_start": epsilon_start,
                "epsilon_end": epsilon_end, "epsilon_decay": epsilon_decay, "val_freq": val_freq,
                "val_episodes": val_episodes, "seed": seed, "val_seed": val_seed,
                "terminal_on_truncation": terminal_on_truncation,
            },
        }
        best_weights = copy.deepcopy(q_network.state_dict())

        for episode in range(episodes):
            # Exponential epsilon decay from epsilon_start -> epsilon_end
            epsilon = float(epsilon_end + (epsilon_start - epsilon_end) * np.exp(-episode / epsilon_decay))
            history["epsilons"].append(epsilon)

            state, _ = train_env.reset(seed=seed + episode)
            episode_reward = 0.0
            terminated = truncated = False
            episode_losses = []

            while not (terminated or truncated):
                action = q_network.act(state, epsilon=epsilon, device=device, rng=rng)
                next_state, reward, terminated, truncated, _ = train_env.step(action)

                # Only a real failure is terminal. Reaching the 500-step limit (truncated) is
                # not, so its transition still bootstraps from Q_target(s', a').
                done_for_target = (terminated or truncated) if terminal_on_truncation else terminated
                replay_buffer.push(state, action, float(reward), next_state, bool(done_for_target))
                state = next_state
                episode_reward += float(reward)

                if len(replay_buffer) >= batch_size:
                    loss = train_batch(
                        q_network, target_network, optimizer, replay_buffer, batch_size, gamma, device
                    )
                    episode_losses.append(loss)

            # Periodically synchronize Target Network weights (every target_update_freq episodes)
            if episode % target_update_freq == 0:
                target_network.load_state_dict(q_network.state_dict())

            history["training_rewards"].append(episode_reward)
            if episode_losses:
                history["losses"].append(float(np.mean(episode_losses)))
                history["loss_episodes"].append(episode)

            # Periodic Validation (greedy policy, fixed validation seeds disjoint from training)
            if episode % val_freq == 0 or episode == episodes - 1:
                val_reward = validate_agent(
                    val_env, q_network, episodes=val_episodes, device=device, seed=val_seed
                )
                history["validation_rewards"].append((episode, val_reward))

                # ">=" keeps the most recent of equally good checkpoints
                if val_reward >= history["best_val_reward"]:
                    history["best_val_reward"] = val_reward
                    history["deployed_episode"] = episode
                    best_weights = copy.deepcopy(q_network.state_dict())

                if verbose and (episode % 50 == 0 or episode == episodes - 1):
                    print(
                        f"Episode {episode:>3}/{episodes} | "
                        f"Train Reward: {episode_reward:>5.1f} | "
                        f"Val Reward ({val_episodes}-ep avg): {val_reward:>5.1f} | "
                        f"Epsilon: {epsilon:.3f}"
                    )
    finally:
        train_env.close()
        val_env.close()

    # Load best validation checkpoint into q_network
    q_network.load_state_dict(best_weights)
    return q_network, history


def _to_builtin(obj):
    """Convert NumPy scalars/arrays and tuples to plain Python types so checkpoints load with weights_only=True."""
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def save_model(q_network: nn.Module, history: dict, path=DEFAULT_CHECKPOINT) -> None:
    """Save trained model weights, architecture metadata and training metrics."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": q_network.state_dict(),
            "arch": getattr(q_network, "arch", "shallow"),
            "state_dim": int(q_network.state_dim),
            "action_dim": int(q_network.action_dim),
            "hidden_dim": int(q_network.hidden_dim),
            "history": _to_builtin(history),
        },
        path,
    )
    print(f"💾 Model & training history saved successfully to: {path}")


def load_model(path=DEFAULT_CHECKPOINT, device: torch.device = torch.device("cpu"), allow_unsafe_pickle: bool = False):
    """
    Load a saved DQN checkpoint.

    Checkpoints written by ``save_model`` contain only tensors and plain Python types, so they
    load with PyTorch's safe ``weights_only=True`` mode. ``allow_unsafe_pickle=True`` permits
    full unpickling for older checkpoints; only use it for files you trust.
    """
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except Exception:
        if not allow_unsafe_pickle:
            raise
        checkpoint = torch.load(path, map_location=device, weights_only=False)

    q_network = build_q_network(
        arch=checkpoint.get("arch", "shallow"),
        state_dim=checkpoint["state_dim"],
        action_dim=checkpoint["action_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        device=device,
    )
    q_network.load_state_dict(checkpoint["model_state_dict"])
    q_network.eval()
    history = checkpoint.get("history", {})
    # Restore (episode, reward) pairs as tuples for plotting code
    if "validation_rewards" in history:
        history["validation_rewards"] = [tuple(v) for v in history["validation_rewards"]]
    return q_network, history
