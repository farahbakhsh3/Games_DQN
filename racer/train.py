"""Train a DQN agent.   python train.py --episodes 400 --out runs/base"""
import argparse
import csv
import os
import time

import numpy as np
import torch

from dqn import Agent
from racer_env import RacerEnv


def run(episodes=400, out="runs/base", seed=0, lr=5e-4, gamma=0.98, hidden=256,
        batch=128, eps_steps=60_000, eps_end=0.03, warmup=2000, save_every=25,
        max_steps=3000, verbose=True):
    os.makedirs(out, exist_ok=True)
    np.random.seed(seed)
    torch.manual_seed(seed)
    import random
    random.seed(seed)
    env = RacerEnv(max_steps=max_steps)
    agent = Agent(env.obs_dim, env.n_actions, lr=lr, gamma=gamma, hidden=hidden, batch=batch)
    log_path = os.path.join(out, "log.csv")
    total = 0
    rows = []
    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "return", "score", "passed", "overtaken", "crashes",
                    "days", "steps", "eps", "loss"])
        t0 = time.time()
        for ep in range(1, episodes + 1):
            obs = env.reset(seed=seed * 100003 + ep)
            ret, losses, done = 0.0, [], False
            while not done:
                eps = max(eps_end, 1.0 - total / eps_steps * (1.0 - eps_end))
                a = agent.act(obs, eps)
                obs2, r, done, info = env.step(a)
                agent.replay.push(obs, a, r, obs2, float(done and not info["truncated"]))
                obs = obs2
                ret += r
                total += 1
                if total > warmup:
                    l = agent.learn()
                    if l is not None:
                        losses.append(l)
            row = [ep, round(ret, 2), info["score"], info["passed"], info["overtaken"],
                   info["crashes"], info["days"], env.steps, round(eps, 3),
                   round(float(np.mean(losses)) if losses else 0.0, 4)]
            w.writerow(row)
            f.flush()
            rows.append(row)
            if verbose:
                print("ep %4d  ret %8.1f  score %5d  passed %4d  crashes %3d  days %d  eps %.2f  (%.0fs)"
                      % (ep, ret, info["score"], info["passed"], info["crashes"],
                         info["days"], eps, time.time() - t0), flush=True)
            if ep % save_every == 0:
                agent.save(os.path.join(out, "ckpt_ep%04d.pt" % ep))
    agent.save(os.path.join(out, "last.pt"))
    last = rows[-20:]
    return float(np.mean([r[2] for r in last]))      # mean score of last 20 episodes


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--out", default="runs/base")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--eps-steps", type=int, default=60_000)
    ap.add_argument("--save-every", type=int, default=25)
    a = ap.parse_args()
    run(a.episodes, a.out, a.seed, a.lr, a.gamma, a.hidden, a.batch, a.eps_steps,
        save_every=a.save_every)
