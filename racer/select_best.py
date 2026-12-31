"""Evaluate every checkpoint of a run and keep the best as best.pt.
python select_best.py runs/base --episodes 8"""
import argparse
import csv
import glob
import os
import shutil

import numpy as np

from dqn import Agent
from test import evaluate

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--seed", type=int, default=777)
    a = ap.parse_args()
    cks = sorted(glob.glob(os.path.join(a.run_dir, "ckpt_ep*.pt"))) + \
        glob.glob(os.path.join(a.run_dir, "last.pt"))
    results = []
    for ck in cks:
        print("==", ck)
        scores, _ = evaluate(Agent.load(ck), a.episodes, a.seed)
        results.append((ck, float(np.mean(scores))))
    with open(os.path.join(a.run_dir, "select.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["checkpoint", "mean_score"])
        w.writerows(results)
    best = max(results, key=lambda r: r[1])
    shutil.copy(best[0], os.path.join(a.run_dir, "best.pt"))
    print("\nbest: %s  (mean score %.1f) -> %s" % (best[0], best[1], os.path.join(a.run_dir, "best.pt")))
