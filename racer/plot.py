"""Plot training curves.   python plot.py runs/base [runs/other ...] --out curves.png"""
import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(run_dir):
    with open(os.path.join(run_dir, "log.csv")) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def smooth(x, k=15):
    if len(x) < k:
        return x
    return np.convolve(x, np.ones(k) / k, mode="valid")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="curves.png")
    a = ap.parse_args()
    panels = [("return", "Episode return"), ("score", "Score (passed - overtaken + 100*days)"),
              ("passed", "Cars passed"), ("crashes", "Crashes")]
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (key, title) in zip(axs.ravel(), panels):
        for r in a.runs:
            d = load(r)
            ax.plot(d["episode"], d[key], alpha=0.2)
            s = smooth(d[key])
            ax.plot(d["episode"][len(d[key]) - len(s):], s, label=os.path.basename(r.rstrip("/")))
        ax.set_title(title)
        ax.set_xlabel("episode")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print("saved", a.out)
