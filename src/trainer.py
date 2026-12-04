import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym

from src.replay_buffer import ReplayBuffer
from src.models import build_q_network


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

    Cognitive Science Parallel:
        The TD error (target_q - current_q) mathematically mirrors the phasic firing 
        of midbrain dopamine neurons encoding Reward Prediction Error (RPE).
    """
    states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

    # Convert NumPy arrays to PyTorch tensors on target device
    states_t = torch.FloatTensor(states).to(device)
    actions_t = torch.LongTensor(actions).unsqueeze(1).to(device)
    rewards_t = torch.FloatTensor(rewards).unsqueeze(1).to(device)
    next_states_t = torch.FloatTensor(next_states).to(device)
    dones_t = torch.FloatTensor(dones).unsqueeze(1).to(device)

    # Current Q(s, a) predicted by the online policy network
    current_q = q_network(states_t).gather(1, actions_t)

    # Bellman Target: r + gamma * max_a' Q_target(s', a') * (1 - done)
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
):
    """
    Evaluate the greedy policy (epsilon = 0.0) without exploration noise.
    """
    q_network.eval()
    total_rewards = []

    for _ in range(episodes):
        state, _ = env.reset()
        episode_reward = 0.0
        terminated = truncated = False

        while not (terminated or truncated):
            action = q_network.act(state, epsilon=0.0, device=device)
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward

        total_rewards.append(episode_reward)

    q_network.train()
    if return_all:
        return np.array(total_rewards)
    return float(np.mean(total_rewards))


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
):
    """
    Complete Deep Q-Network (DQN) training pipeline with Experience Replay,
    Target Network stabilization, Exponential Epsilon Decay, and Periodic Validation.
    """
    train_env = gym.make(env_name)
    val_env = gym.make(env_name)

    state_dim = train_env.observation_space.shape[0]
    action_dim = train_env.action_space.n

    # Initialize online Q-network and frozen Target Q-network
    q_network = build_q_network(arch, state_dim, action_dim, hidden_dim=hidden_dim, device=device)
    target_network = build_q_network(arch, state_dim, action_dim, hidden_dim=hidden_dim, device=device)
    target_network.load_state_dict(q_network.state_dict())
    target_network.eval()

    optimizer = optim.Adam(q_network.parameters(), lr=lr)
    replay_buffer = ReplayBuffer(capacity=buffer_capacity)

    history = {
        "training_rewards": [],
        "validation_rewards": [],
        "losses": [],
        "epsilons": [],
        "best_val_reward": -np.inf,
    }
    best_weights = copy.deepcopy(q_network.state_dict())

    for episode in range(episodes):
        # Exponential epsilon decay from epsilon_start -> epsilon_end
        epsilon = epsilon_end + (epsilon_start - epsilon_end) * np.exp(-episode / epsilon_decay)
        history["epsilons"].append(epsilon)

        state, _ = train_env.reset(seed=seed + episode)
        episode_reward = 0.0
        terminated = truncated = False
        episode_losses = []

        while not (terminated or truncated):
            action = q_network.act(state, epsilon=epsilon, device=device)
            next_state, reward, terminated, truncated, _ = train_env.step(action)
            done = terminated or truncated

            replay_buffer.push(state, action, reward, next_state, done)
            state = next_state
            episode_reward += reward

            if len(replay_buffer) >= batch_size:
                loss = train_batch(
                    q_network, target_network, optimizer, replay_buffer, batch_size, gamma, device
                )
                episode_losses.append(loss)

        # Periodically synchronize Target Network weights
        if episode % target_update_freq == 0:
            target_network.load_state_dict(q_network.state_dict())

        history["training_rewards"].append(episode_reward)
        if episode_losses:
            history["losses"].append(float(np.mean(episode_losses)))

        # Periodic Validation (greedy policy)
        if episode % val_freq == 0 or episode == episodes - 1:
            val_reward = validate_agent(val_env, q_network, episodes=val_episodes, device=device)
            history["validation_rewards"].append((episode, val_reward))

            if val_reward >= history["best_val_reward"]:
                history["best_val_reward"] = val_reward
                best_weights = copy.deepcopy(q_network.state_dict())

            if verbose and (episode % 50 == 0 or episode == episodes - 1):
                print(
                    f"Episode {episode:>3}/{episodes} | "
                    f"Train Reward: {episode_reward:>5.1f} | "
                    f"Val Reward (10-ep avg): {val_reward:>5.1f} | "
                    f"Epsilon: {epsilon:.3f}"
                )

    train_env.close()
    val_env.close()

    # Load best validation checkpoint into q_network
    q_network.load_state_dict(best_weights)
    return q_network, history


def save_model(q_network: nn.Module, history: dict, path: str = "../saved_models/cartpole_dqn_best.pth") -> None:
    """Save trained model weights and training metrics."""
    torch.save(
        {
            "model_state_dict": q_network.state_dict(),
            "arch": getattr(q_network, "arch", "shallow"),
            "state_dim": q_network.state_dim,
            "action_dim": q_network.action_dim,
            "hidden_dim": q_network.hidden_dim,
            "history": history,
        },
        path,
    )
    print(f"💾 Model & training history saved successfully to: {path}")


def load_model(path: str = "../saved_models/cartpole_dqn_best.pth", device: torch.device = torch.device("cpu")):
    """Load a saved DQN checkpoint."""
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
    return q_network, checkpoint["history"]