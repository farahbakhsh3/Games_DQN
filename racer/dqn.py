"""Double / dueling DQN for the racer environment (PyTorch)."""
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNet(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=256):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU())
        self.value = nn.Linear(hidden, 1)
        self.adv = nn.Linear(hidden, n_actions)

    def forward(self, x):
        h = self.body(x)
        a = self.adv(h)
        return self.value(h) + a - a.mean(dim=1, keepdim=True)


class Replay:
    def __init__(self, capacity):
        self.buf = deque(maxlen=capacity)

    def push(self, *t):
        self.buf.append(t)

    def sample(self, n):
        b = random.sample(self.buf, n)
        s, a, r, s2, d = zip(*b)
        return (torch.tensor(np.array(s), dtype=torch.float32),
                torch.tensor(a, dtype=torch.int64),
                torch.tensor(r, dtype=torch.float32),
                torch.tensor(np.array(s2), dtype=torch.float32),
                torch.tensor(d, dtype=torch.float32))

    def __len__(self):
        return len(self.buf)


class Agent:
    def __init__(self, obs_dim, n_actions, lr=5e-4, gamma=0.98, hidden=256,
                 batch=128, buffer=200_000, tau=0.005, device="cpu"):
        self.n_actions = n_actions
        self.gamma, self.batch, self.tau = gamma, batch, tau
        self.device = torch.device(device)
        self.q = QNet(obs_dim, n_actions, hidden).to(self.device)
        self.target = QNet(obs_dim, n_actions, hidden).to(self.device)
        self.target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.replay = Replay(buffer)
        self.meta = dict(obs_dim=obs_dim, n_actions=n_actions, hidden=hidden)

    @torch.no_grad()
    def act(self, obs, eps=0.0):
        if random.random() < eps:
            return random.randrange(self.n_actions)
        x = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return int(self.q(x).argmax(dim=1).item())

    def learn(self):
        if len(self.replay) < self.batch:
            return None
        s, a, r, s2, d = [t.to(self.device) for t in self.replay.sample(self.batch)]
        q = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            a2 = self.q(s2).argmax(dim=1, keepdim=True)          # double DQN
            q2 = self.target(s2).gather(1, a2).squeeze(1)
            y = r + self.gamma * (1.0 - d) * q2
        loss = F.smooth_l1_loss(q, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        with torch.no_grad():                                      # soft target update
            for tp, p in zip(self.target.parameters(), self.q.parameters()):
                tp.mul_(1 - self.tau).add_(self.tau * p)
        return float(loss.item())

    def save(self, path):
        torch.save(dict(model=self.q.state_dict(), meta=self.meta), path)

    @staticmethod
    def load(path, device="cpu"):
        ck = torch.load(path, map_location=device)
        m = ck["meta"]
        ag = Agent(m["obs_dim"], m["n_actions"], hidden=m["hidden"], device=device)
        ag.q.load_state_dict(ck["model"])
        ag.target.load_state_dict(ck["model"])
        return ag
