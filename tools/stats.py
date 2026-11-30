"""Paired comparison of two models on the zero-day (or Learn-phase) splits.

Hierarchical bootstrap: resample held-out families with replacement, then the
seeds within each sampled family, and recompute the mean paired difference
(10,000 replicates) -> 95% percentile CI. Wilcoxon signed-rank test on the
per-family mean differences -> p-value.

Examples (paper, Section V):
    python tools/stats.py results/main/raw --dataset cicids2017 --a hybrid_knn --b xgboost --metric zd_detection
    python tools/stats.py results/learn/raw --dataset cicids2017 --learn --budget 400 --metric zd_recall
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def paired_diffs(raw_dir, dataset, metric, a=None, b=None, learn=False, budget=400):
    if learn:
        df = pd.concat(pd.read_csv(f) for f in glob.glob(os.path.join(raw_dir, f"{dataset}__learn__learn_metrics.csv")))
        A = df[df.budget == budget].set_index(["heldout_family", "seed"])[metric]
        B = df[df.budget == 0].set_index(["heldout_family", "seed"])[metric]
    else:
        df = pd.read_csv(os.path.join(raw_dir, f"{dataset}__zeroday__zd_metrics.csv"))
        A = df[df.model == a].set_index(["heldout_family", "seed"])[metric]
        B = df[df.model == b].set_index(["heldout_family", "seed"])[metric]
    return (A - B.reindex(A.index)).rename("diff").reset_index()


def hierarchical_bootstrap(d, n_boot=10_000, seed=0):
    rng = np.random.default_rng(seed)
    groups = [g["diff"].to_numpy() for _, g in d.groupby("heldout_family")]
    stats = np.empty(n_boot)
    for i in range(n_boot):
        fams = rng.integers(len(groups), size=len(groups))
        vals = [groups[f][rng.integers(len(groups[f]), size=len(groups[f]))] for f in fams]
        stats[i] = np.concatenate(vals).mean()
    return np.percentile(stats, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("--dataset", default="cicids2017")
    ap.add_argument("--metric", default="zd_detection")
    ap.add_argument("--a", default="hybrid_knn", help="model A (A - B is reported)")
    ap.add_argument("--b", default="xgboost", help="model B")
    ap.add_argument("--learn", action="store_true", help="compare budget vs b=0 in Learn results")
    ap.add_argument("--budget", type=int, default=400)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    d = paired_diffs(args.raw_dir, args.dataset, args.metric, args.a, args.b, args.learn, args.budget)
    lo, hi = hierarchical_bootstrap(d, args.n_boot, args.seed)
    fam = d.groupby("heldout_family")["diff"].mean()
    p = wilcoxon(fam).pvalue if len(fam) > 1 and (fam != 0).any() else float("nan")
    what = f"budget {args.budget} vs 0" if args.learn else f"{args.a} - {args.b}"
    print(f"{args.dataset} {args.metric} ({what}): mean diff {d['diff'].mean():+.3f}, "
          f"95% CI [{lo:+.3f}, {hi:+.3f}], splits improved {int((d['diff'] > 0).sum())}/{len(d)}, "
          f"families improved {int((fam > 0).sum())}/{len(fam)}, Wilcoxon p = {p:.3f}")


if __name__ == "__main__":
    main()
