import numpy as np

from learning.batch import Batch
from learning.sum_tree import SumTree
from learning.transition import Transition


class ReplayBuffer:
    """Circular experience buffer with optional Prioritized Experience Replay (PER)."""

    def __init__(self, capacity: int, obs_dim: int, prioritized: bool = True,
                 alpha: float = 0.6, eps: float = 1e-3, seed: int = 0):
        self.capacity = SumTree.round_up(capacity)
        c = self.capacity
        self.obs = np.zeros((c, obs_dim), np.float32)
        self.next_obs = np.zeros((c, obs_dim), np.float32)
        self.act = np.zeros(c, np.int64)
        self.rew = np.zeros(c, np.float32)
        self.done = np.zeros(c, np.float32)
        self.disc = np.zeros(c, np.float32)
        self.position = 0
        self.size = 0
        self.alpha = float(alpha)
        self.eps = float(eps)
        self.rng = np.random.default_rng(seed)
        self.tree = SumTree(c) if prioritized else None
        self.max_priority = 1.0

    def __len__(self) -> int:
        return self.size

    @property
    def prioritized(self) -> bool:
        return self.tree is not None

    def add(self, t: Transition) -> None:
        i = self.position
        self.obs[i] = t.state
        self.next_obs[i] = t.next_state
        self.act[i] = t.action
        self.rew[i] = t.reward
        self.done[i] = t.done
        self.disc[i] = t.discount
        if self.tree is not None:
            self.tree.set(i, self.max_priority)       # new experiences get the max priority
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, beta: float = 0.4) -> Batch:
        if self.tree is None:
            idx = self.rng.integers(0, self.size, batch_size)
            weights = np.ones(batch_size, np.float32)
        else:
            total = self.tree.total
            segment = total / batch_size
            targets = (np.arange(batch_size) + self.rng.random(batch_size)) * segment
            targets = np.minimum(targets, total * (1.0 - 1e-12))
            idx = np.minimum(self.tree.find(targets), self.size - 1)
            prob = np.maximum(self.tree.get(idx), 1e-12) / total
            weights = (self.size * prob) ** (-beta)
            weights = (weights / weights.max()).astype(np.float32)
        return Batch(self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx],
                     self.done[idx], self.disc[idx], weights, idx)

    def update_priorities(self, indices, td_abs) -> None:
        if self.tree is None:
            return
        priorities = (np.abs(td_abs) + self.eps) ** self.alpha
        self.max_priority = max(self.max_priority, float(priorities.max()))
        self.tree.set_many(indices, priorities)
