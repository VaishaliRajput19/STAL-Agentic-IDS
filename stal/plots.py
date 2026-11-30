"""IEEE-ready vector figures (single column, 3.5 in wide, legible fonts)."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from .tables import NAMES

SHORT = {"random_forest": "RF", "xgboost": "XGBoost", "lightgbm": "LightGBM",
         "mlp": "MLP", "isolation_forest": "IF", "hybrid": "Hybrid-Avg",
         "hybrid_max": "Hybrid-Max", "knn": "kNN", "hybrid_knn": "Hybrid-kNN"}

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42,
    "axes.grid": True, "grid.alpha": 0.3, "lines.linewidth": 1.2,
})
STYLE = {
    "random_forest": dict(color="#1f77b4", ls="-"),
    "xgboost": dict(color="#ff7f0e", ls="-"),
    "lightgbm": dict(color="#2ca02c", ls="-"),
    "mlp": dict(color="#d62728", ls="-"),
    "isolation_forest": dict(color="#9467bd", ls=":"),
    "hybrid": dict(color="#7f7f7f", ls="--", lw=1.2),
    "hybrid_max": dict(color="black", ls="-", lw=1.6),
    "knn": dict(color="#8c564b", ls=":"),
    "hybrid_knn": dict(color="#e377c2", ls="-", lw=1.6),
}


def _sub(y, s, n, seed=0):
    if len(y) <= n:
        return y, s
    i = np.random.default_rng(seed).choice(len(y), n, replace=False)
    return y[i], s[i]


def roc_pr(dataset, curves, summary, outdir, max_points):
    """summary: DataFrame of mean/std per model (from tables.summarize)."""
    os.makedirs(outdir, exist_ok=True)
    fig_r, ax_r = plt.subplots(figsize=(3.5, 3.3))
    fig_p, ax_p = plt.subplots(figsize=(3.5, 3.3))
    ins = ax_r.inset_axes([0.42, 0.12, 0.52, 0.5])
    for m, (y, s) in curves.items():
        if m not in SHORT:
            continue
        y, s = _sub(y, s, max_points)
        st = STYLE.get(m, {})
        auc = summary.loc[m]
        fpr, tpr, _ = roc_curve(y, s)
        lab = f"{SHORT[m]} (AUC {auc['auc_mean']:.3f}$\\pm${auc['auc_std']:.3f})"
        ax_r.plot(fpr, tpr, label=lab, **st)
        ins.plot(fpr, tpr, **st)
        pr, rc, _ = precision_recall_curve(y, s)
        labp = f"{SHORT[m]} (AP {auc['pr_auc_mean']:.3f}$\\pm${auc['pr_auc_std']:.3f})"
        ax_p.plot(rc, pr, label=labp, **st)
    ax_r.set(xlabel="False positive rate", ylabel="True positive rate",
             xlim=(0, 1), ylim=(0, 1.01))
    ins.set(xlim=(0, 0.05), ylim=(0.8, 1.0)); ins.tick_params(labelsize=5.5)
    ins.set_title("zoom: FPR $\\leq$ 0.05", fontsize=6)
    ax_r.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    ax_p.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1))
    ax_p.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    for f, name in ((fig_r, "roc"), (fig_p, "pr")):
        f.savefig(os.path.join(outdir, f"{dataset}_{name}.pdf"), bbox_inches="tight")
        f.savefig(os.path.join(outdir, f"{dataset}_{name}.png"), dpi=200, bbox_inches="tight")
        plt.close(f)


def alpha_sensitivity(sweep, outdir):
    """Known-attack F1 and zero-day recall vs alpha (alpha=1: classifier only,
    alpha=0: Isolation Forest only)."""
    os.makedirs(outdir, exist_ok=True)
    for ds, g in sweep.groupby("dataset"):
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        for setting, col, lab, c in (("known", "f1", "Known-attack F1", "#1f77b4"),
                                     ("zeroday", "zd_recall", "Zero-day recall", "#d62728")):
            h = g[g.setting == setting]
            if h.empty or col not in h:
                continue
            agg = h.groupby("alpha")[col].agg(["mean", "std"])
            ax.errorbar(agg.index, agg["mean"], yerr=agg["std"], marker="o", ms=3,
                        capsize=2, label=lab, color=c)
        ax.set(xlabel=r"$\alpha$ (weight on classifier probability)", ylabel="Score",
               ylim=(0, 1.02))
        ax.legend(loc="lower center")
        fig.savefig(os.path.join(outdir, f"{ds}_alpha_sensitivity.pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(outdir, f"{ds}_alpha_sensitivity.png"), dpi=200,
                    bbox_inches="tight")
        plt.close(fig)


def zeroday_per_family(zd, outdir, models=("xgboost", "isolation_forest", "knn", "hybrid_max", "hybrid_knn")):
    os.makedirs(outdir, exist_ok=True)
    for ds, g in zd.groupby("dataset"):
        agg = (g[g.model.isin(models)].groupby(["heldout_family", "model"])["zd_recall"]
               .agg(["mean", "std"]).reset_index())
        fams = sorted(agg.heldout_family.unique())
        w = 0.8 / len(models)
        fig, ax = plt.subplots(figsize=(3.5, 2.4))
        for i, m in enumerate(models):
            h = agg[agg.model == m].set_index("heldout_family").reindex(fams)
            ax.bar(np.arange(len(fams)) + (i - (len(models) - 1) / 2) * w, h["mean"], w,
                   yerr=h["std"], capsize=1.5, label=SHORT[m],
                   color=STYLE[m]["color"], alpha=0.85)
        ax.set_xticks(range(len(fams)), fams, rotation=30, ha="right")
        ax.set(ylabel="Zero-day recall", ylim=(0, 1.05))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=5, frameon=False, fontsize=5.5)
        fig.savefig(os.path.join(outdir, f"{ds}_zeroday_per_family.pdf"), bbox_inches="tight")
        fig.savefig(os.path.join(outdir, f"{ds}_zeroday_per_family.png"), dpi=200,
                    bbox_inches="tight")
        plt.close(fig)
