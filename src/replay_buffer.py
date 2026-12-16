from typing import Optional

import numpy as np


class ReplayBuffer:
    """
    Circular (ring-buffer) Experience Replay memory for Deep Q-Learning.

    Transitions are stored in a fixed-size Python list; once ``capacity`` is reached,
    the oldest transition is overwritten (FIFO). Mini-batches are drawn uniformly at
    random without replacement.

    Cognitive Science Analogy (not an equivalence):
        Loosely analogous to hippocampal replay during rest/sleep, where past experiences
        are reactivated out of their original order. Unlike biological replay, which is
        selective and structured, this buffer samples uniformly.
    """

    def __init__(self, capacity: int = 10000, seed: Optional[int] = None):
        """
        Initialize the replay buffer with a fixed maximum capacity.

        Args:
            capacity (int): Maximum number of transitions to store before overwriting the oldest.
            seed (int, optional): Seed for the buffer's own random generator, so that
                mini-batch sampling is reproducible.
        """
        self.capacity = capacity
        self.buffer = []
        self.position = 0
        self.rng = np.random.default_rng(seed)

    def push(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
        """
        Store a single transition tuple (s, a, r, s', done).

        ``done`` should be True only when s' is a true terminal state (pole fell or cart
        left the track). Time-limit truncation is not terminal, so it must not be stored
        as done=True, otherwise the Bellman target wrongly stops bootstrapping.
        """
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
        indices = self.rng.choice(len(self.buffer), size=batch_size, replace=False)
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
