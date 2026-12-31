"""Small random hyper-parameter search with short runs.
python tune.py --trials 8 --episodes 120"""
import argparse
import csv
import itertools
import os
import random

from train import run

SPACE = dict(
    lr=[1e-3, 5e-4, 2e-4],
    gamma=[0.95, 0.98, 0.99],
    hidden=[128, 256],
    batch=[64, 128],
    eps_steps=[30_000, 60_000],
)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--episodes", type=int, default=120)
    ap.add_argument("--out", default="runs/tune")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    combos = list(itertools.product(*SPACE.values()))
    random.Random(0).shuffle(combos)
    results = []
    for i, vals in enumerate(combos[:a.trials]):
        cfg = dict(zip(SPACE.keys(), vals))
        print("\n### trial %d/%d  %s" % (i + 1, a.trials, cfg), flush=True)
        score = run(episodes=a.episodes, out=os.path.join(a.out, "t%02d" % i),
                    verbose=False, save_every=10_000, **cfg)
        print("   -> mean score (last 20 episodes): %.1f" % score, flush=True)
        results.append(dict(cfg, score=round(score, 2)))
    results.sort(key=lambda r: -r["score"])
    with open(os.path.join(a.out, "tune.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print("\nbest config:", results[0])
