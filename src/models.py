from typing import Optional

import numpy as np
import torch
import torch.nn as nn


class DQN(nn.Module):
    """
    Standard Deep Q-Network (MLP with two hidden layers).
    Maps a continuous state vector s to expected action-values Q(s, a).

    Cognitive Science Analogy (not an equivalence):
        - Value estimation is loosely comparable to the expected-value signals reported in
          orbitofrontal cortex (OFC) and striatum.
        - Epsilon-greedy selection is a crude stand-in for the exploration/exploitation
          trade-off; it explores at random rather than by curiosity or uncertainty.
    """

    arch = "shallow"

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super(DQN, self).__init__()
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.hidden_dim = int(hidden_dim)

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

    def act(
        self,
        state: np.ndarray,
        epsilon: float = 0.0,
        device: torch.device = torch.device("cpu"),
        rng: Optional[np.random.Generator] = None,
    ) -> int:
        """
        Select an action using an epsilon-greedy policy.

        Args:
            state (np.ndarray): Current environment observation.
            epsilon (float): Exploration probability in [0, 1].
            device (torch.device): Computation device (CPU/CUDA).
            rng (np.random.Generator, optional): Generator for exploration draws. Falls back
                to NumPy's global generator when omitted.

        Returns:
            int: Selected discrete action (0 or 1).
        """
        # With epsilon == 0 no random number is drawn, so greedy evaluation never
        # consumes (and therefore never perturbs) the training random stream.
        if epsilon > 0.0:
            rand = rng.random() if rng is not None else np.random.random()
        else:
            rand = 1.0
        if rand < epsilon:
            # Explore: choose a random action uniformly
            if rng is not None:
                return int(rng.integers(self.action_dim))
            return int(np.random.randint(self.action_dim))
        else:
            # Exploit: select the action with the highest predicted Q-value
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
                q_values = self.forward(state_tensor)
                return int(q_values.argmax(dim=1).item())


class DeepDQN(DQN):
    """Deeper 3-hidden-layer Q-Network (256 -> 128 -> 64) for architecture comparison."""

    arch = "deep"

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

    arch = "wide"

    def __init__(self, state_dim: int, action_dim: int):
        super(WideDQN, self).__init__(state_dim, action_dim, hidden_dim=512)
        self.network = nn.Sequential(
            nn.Linear(state_dim, 512),
            nn.ReLU(),
            nn.Linear(512, action_dim),
        )


def build_q_network(arch: str, state_dim: int, action_dim: int, hidden_dim: int = 128, device: torch.device = torch.device("cpu")) -> DQN:
    """
    Factory helper to instantiate any supported Q-Network architecture.

    ``hidden_dim`` only applies to the shallow network; DeepDQN and WideDQN have fixed widths.
    """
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
