import numpy as np


class SumTree:
    """Binary tree whose internal nodes hold the sum of their children.

    Gives O(log n) priority updates and proportional sampling (used by prioritized replay).
    The capacity is rounded up to a power of two.
    """

    def __init__(self, capacity: int):
        self.capacity = self.round_up(capacity)
        self._tree = np.zeros(2 * self.capacity, np.float64)

    @staticmethod
    def round_up(n: int) -> int:
        return 1 << max(1, (int(n) - 1).bit_length())

    @property
    def total(self) -> float:
        return float(self._tree[1])

    def get(self, indices) -> np.ndarray:
        return self._tree[np.asarray(indices, np.int64) + self.capacity]

    def set(self, index: int, value: float) -> None:
        node = index + self.capacity
        delta = value - self._tree[node]
        while node >= 1:
            self._tree[node] += delta
            node >>= 1

    def set_many(self, indices, values) -> None:
        leaves = np.asarray(indices, np.int64) + self.capacity
        self._tree[leaves] = values
        nodes = np.unique(leaves >> 1)
        while True:
            self._tree[nodes] = self._tree[2 * nodes] + self._tree[2 * nodes + 1]
            if nodes[0] == 1:
                break
            nodes = np.unique(nodes >> 1)

    def find(self, targets) -> np.ndarray:
        """For each target in [0, total) return the leaf index whose cumulative range contains it."""
        t = np.array(targets, np.float64)
        node = np.ones(len(t), np.int64)
        while node[0] < self.capacity:
            left = node * 2
            left_sum = self._tree[left]
            go_right = t >= left_sum
            t = np.where(go_right, t - left_sum, t)
            node = np.where(go_right, left + 1, left)
        return node - self.capacity
