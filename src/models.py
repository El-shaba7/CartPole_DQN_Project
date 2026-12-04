import numpy as np
import torch
import torch.nn as nn


class DQN(nn.Module):
    """
    Standard Deep Q-Network (MLP with two hidden layers).
    Maps a continuous state vector s to expected action-values Q(s, a).

    Cognitive Science Parallel:
        - Value Estimation: Mirrors Orbitofrontal Cortex (OFC) encoding of expected action values.
        - Action Selection (epsilon-greedy): Models the prefrontal cortex balancing 
          exploratory curiosity against basal ganglia habit execution.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super(DQN, self).__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim

        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning Q-values for all possible actions."""
        return self.network(x)

    def act(self, state: np.ndarray, epsilon: float = 0.0, device: torch.device = torch.device("cpu")) -> int:
        """
        Select an action using an epsilon-greedy policy.

        Args:
            state (np.ndarray): Current environment observation.
            epsilon (float): Exploration probability in [0, 1].
            device (torch.device): Computation device (CPU/CUDA).

        Returns:
            int: Selected discrete action (0 or 1).
        """
        if np.random.random() < epsilon:
            # Explore: choose a random action uniformly
            return np.random.randint(self.action_dim)
        else:
            # Exploit: select the action with the highest predicted Q-value
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                q_values = self.forward(state_tensor)
                return int(q_values.argmax(dim=1).item())


class DeepDQN(DQN):
    """Deeper 3-hidden-layer Q-Network (256 -> 128 -> 64) for architecture comparison."""

    def __init__(self, state_dim: int, action_dim: int):
        super(DeepDQN, self).__init__(state_dim, action_dim, hidden_dim=256)
        self.network = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )


class WideDQN(DQN):
    """Wider single-hidden-layer Q-Network (512 units) for architecture comparison."""

    def __init__(self, state_dim: int, action_dim: int):
        super(WideDQN, self).__init__(state_dim, action_dim, hidden_dim=512)
        self.network = nn.Sequential(
            nn.Linear(state_dim, 512),
            nn.ReLU(),
            nn.Linear(512, action_dim),
        )


def build_q_network(arch: str, state_dim: int, action_dim: int, hidden_dim: int = 128, device: torch.device = torch.device("cpu")) -> DQN:
    """Factory helper to instantiate any supported Q-Network architecture."""
    arch = arch.lower()
    if arch in ["standard", "shallow"]:
        model = DQN(state_dim, action_dim, hidden_dim=hidden_dim)
    elif arch == "deep":
        model = DeepDQN(state_dim, action_dim)
    elif arch == "wide":
        model = WideDQN(state_dim, action_dim)
    else:
        raise ValueError(f"Unknown architecture '{arch}'. Choose from ['shallow', 'deep', 'wide'].")
    return model.to(device)