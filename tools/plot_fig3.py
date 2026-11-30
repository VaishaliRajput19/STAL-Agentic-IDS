"""Paper Fig. 3: ZD Detection per held-out CICIDS2017 family (mean +/- std over seeds)
for XGBoost, the kNN novelty agent and Hybrid-kNN.

    python tools/plot_fig3.py results/main/raw --dataset cicids2017 --out fig_zd_family.pdf
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = [("xgboost", "XGBoost", "#ff7f0e"), ("knn", "kNN novelty", "#8c564b"),
          ("hybrid_knn", "Hybrid-kNN (proposed)", "#1f3a93")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("--dataset", default="cicids2017")
    ap.add_argument("--metric", default="zd_detection")
    ap.add_argument("--out", default="fig_zd_family.pdf")
    a = ap.parse_args()
    zd = pd.read_csv(os.path.join(a.raw_dir, f"{a.dataset}__zeroday__zd_metrics.csv"))
    agg = zd.groupby(["heldout_family", "model"])[a.metric].agg(["mean", "std"])
    fams = sorted(zd.heldout_family.unique())
    w = 0.8 / len(MODELS)
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    for i, (m, lab, c) in enumerate(MODELS):
        h = agg.xs(m, level="model").reindex(fams)
        ax.bar(np.arange(len(fams)) + (i - 1) * w, h["mean"], w, yerr=h["std"], capsize=1.5,
               label=lab, color=c, alpha=0.9)
        print(lab, dict(zip(fams, h["mean"].round(3))))
    ax.set_xticks(range(len(fams)), fams, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("ZD Detection", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="y", labelsize=7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3, frameon=False, fontsize=6.5)
    fig.savefig(a.out, bbox_inches="tight")
    print("->", a.out)


if __name__ == "__main__":
    main()
