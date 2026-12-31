"""Evaluate a checkpoint.   python test.py runs/base/best.pt --episodes 10 [--render]"""
import argparse

import numpy as np

from dqn import Agent
from racer_env import RacerEnv


def evaluate(agent, episodes=10, seed=12345, max_steps=3000, render=False):
    env = RacerEnv(max_steps=max_steps)
    scores, rets = [], []
    screen = None
    if render:
        import pygame
        from racer_play import Screen
        screen = Screen()
    for ep in range(episodes):
        obs = env.reset(seed=seed + ep)
        done, ret = False, 0.0
        while not done:
            obs, r, done, info = env.step(agent.act(obs, 0.0))
            ret += r
            if screen is not None and not screen.show(env.render(), info):
                return scores, rets
        scores.append(info["score"])
        rets.append(ret)
        print("episode %2d  score %5d  passed %4d  overtaken %4d  crashes %3d  days %d  return %.1f"
              % (ep + 1, info["score"], info["passed"], info["overtaken"], info["crashes"],
                 info["days"], ret))
    return scores, rets


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--render", action="store_true")
    a = ap.parse_args()
    s, r = evaluate(Agent.load(a.model), a.episodes, a.seed, render=a.render)
    print("mean score %.1f  |  mean return %.1f" % (np.mean(s), np.mean(r)))
