import numpy as np


class ReplayBuffer:
    """
    Circular Experience Replay Buffer for Deep Q-Learning.
    
    Cognitive Science Parallel:
        Mirrors hippocampal memory replay during sleep/rest, where past experiences 
        are reactivated in random order to consolidate learning and prevent 
        catastrophic forgetting of earlier states.
    """

    def __init__(self, capacity: int = 10000):
        """
        Initialize the replay buffer with a fixed maximum capacity.

        Args:
            capacity (int): Maximum number of transitions to store before overwriting oldest.
        """
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
        """Store a single transition tuple (s, a, r, s', done) in the buffer."""
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int):
        """
        Sample a random mini-batch of transitions to break temporal correlations.

        Args:
            batch_size (int): Number of transitions to sample.

        Returns:
            Tuple of NumPy arrays: (states, actions, rewards, next_states, dones)
        """
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[idx] for idx in indices]

        # Unzip the batch into separate component arrays
        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self) -> int:
        """Return the current number of stored transitions."""
        return len(self.buffer)