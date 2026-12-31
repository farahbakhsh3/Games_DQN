"""A tiny numpy value network: board features -> one number (the value of a board).

``hidden = []`` is a plain linear model (a learned heuristic); ``[32]`` adds one ReLU layer.
Trained with Adam on (features, target) pairs.
"""
from typing import List, Optional, Sequence

import numpy as np


class ValueNet:
    def __init__(self, n_inputs: int, hidden: Sequence[int] = (32,), seed: int = 0,
                 weights: Optional[List[np.ndarray]] = None, lr: float = 1e-3):
        self.sizes = [n_inputs, *[int(h) for h in hidden], 1]
        self.lr = lr
        rng = np.random.default_rng(seed)
        if weights is None:
            self.W = [rng.normal(0, np.sqrt(1.0 / self.sizes[i]), (self.sizes[i], self.sizes[i + 1])
                                 ).astype(np.float32) for i in range(len(self.sizes) - 1)]
            self.b = [np.zeros(self.sizes[i + 1], np.float32) for i in range(len(self.sizes) - 1)]
        else:
            n = len(self.sizes) - 1
            self.W = [np.array(w, np.float32) for w in weights[:n]]
            self.b = [np.array(b, np.float32) for b in weights[n:]]
        self.m = [np.zeros_like(p) for p in self.params()]
        self.v = [np.zeros_like(p) for p in self.params()]
        self.t = 0

    def params(self) -> List[np.ndarray]:
        return self.W + self.b

    def get_weights(self) -> List[np.ndarray]:
        return [p.copy() for p in self.params()]

    def _forward(self, x: np.ndarray):
        acts = [x]
        for i in range(len(self.W)):
            x = x @ self.W[i] + self.b[i]
            if i < len(self.W) - 1:
                x = np.maximum(x, 0.0)
            acts.append(x)
        return x[:, 0], acts

    def value(self, x: np.ndarray) -> np.ndarray:
        return self._forward(np.asarray(x, np.float32))[0]

    def train(self, x: np.ndarray, target: np.ndarray, clip: float = 5.0) -> float:
        """One Adam step on the squared error (clipped); returns the mean absolute TD error."""
        x = np.asarray(x, np.float32)
        out, acts = self._forward(x)
        err = np.asarray(target, np.float32) - out
        g = (-np.clip(err, -clip, clip) / len(err))[:, None].astype(np.float32)
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for i in reversed(range(len(self.W))):
            gW[i], gb[i] = acts[i].T @ g, g.sum(axis=0)
            if i > 0:
                g = (g @ self.W[i].T) * (acts[i] > 0)
        self.t += 1
        for p, m, v, gr in zip(self.params(), self.m, self.v, gW + gb):
            m *= 0.9
            m += 0.1 * gr
            v *= 0.999
            v += 0.001 * gr * gr
            p -= (self.lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)
                  ).astype(np.float32)
        return float(np.abs(err).mean())
