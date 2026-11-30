"""Aggregate raw per-split results into mean ± std tables (LaTeX + Markdown)."""
from __future__ import annotations

import os

import pandas as pd

NAMES = {
    "random_forest": "Random Forest", "xgboost": "XGBoost", "lightgbm": "LightGBM",
    "mlp": "MLP", "isolation_forest": "Isolation Forest",
    "hybrid": "Hybrid-Avg (XGBoost+IF, Eq. 5)",
    "hybrid_max": "Hybrid-Max (XGBoost+IF)",
    "maxfuse_random_forest": "Max-fusion RF+IF",
    "maxfuse_lightgbm": "Max-fusion LightGBM+IF",
    "maxfuse_mlp": "Max-fusion MLP+IF",
    "knn": "kNN distance (k=5)",
    "hybrid_knn": "Hybrid-kNN (XGBoost+kNN)",
    "kmax_random_forest": "Max-fusion RF+kNN",
    "kmax_lightgbm": "Max-fusion LightGBM+kNN",
    "kmax_mlp": "Max-fusion MLP+kNN",
}
DS_NAMES = {"cicids2017": "CICIDS2017", "cicids2018": "CSE-CIC-IDS2018",
            "ciciot2023": "CIC-IoT-2023", "unsw_nb15": "UNSW-NB15"}
ORDER = list(NAMES)


def summarize(df, keys, cols):
    g = df.groupby(keys)[cols].agg(["mean", "std"])
    g.columns = [f"{c}_{s}" for c, s in g.columns]
    return g


def _fmt(m, s, d=3):
    return f"{m:.{d}f} $\\pm$ {0 if pd.isna(s) else s:.{d}f}"


def _write(path, latex, md):
    with open(path + ".tex", "w", encoding="utf-8") as f:
        f.write(latex)
    with open(path + ".md", "w", encoding="utf-8") as f:
        f.write(md)


def _table(df, keys, cols, headers, caption, label, path, bold_max=None):
    s = summarize(df, keys, cols).reset_index()
    s["_o"] = s["model"].map({m: i for i, m in enumerate(ORDER)})
    s = s.sort_values([keys[0], "_o"])
    lines = [r"\begin{table*}[t]", r"\centering", rf"\caption{{{caption}}}",
             rf"\label{{{label}}}", r"\footnotesize",
             r"\begin{tabular}{ll" + "c" * len(cols) + "}", r"\toprule",
             "Dataset & Model & " + " & ".join(headers) + r" \\", r"\midrule"]
    md = ["| Dataset | Model | " + " | ".join(headers) + " |",
          "|---|---|" + "---|" * len(cols)]
    for ds, g in s.groupby(keys[0], sort=False):
        best = {c: (g[f"{c}_mean"].min() if c in ("fpr", "zd_fpr") else g[f"{c}_mean"].max())
                for c in cols}
        for i, (_, r) in enumerate(g.iterrows()):
            cells = []
            for c in cols:
                txt = _fmt(r[f"{c}_mean"], r[f"{c}_std"])
                if abs(r[f"{c}_mean"] - best[c]) < 1e-12:
                    txt = r"\textbf{" + txt + "}"
                cells.append(txt)
            dsn = DS_NAMES.get(ds, ds) if i == 0 else ""
            lines.append(f"{dsn} & {NAMES[r['model']]} & " + " & ".join(cells) + r" \\")
            md.append(f"| {DS_NAMES.get(ds, ds)} | {NAMES[r['model']]} | " +
                      " | ".join(_fmt(r[f'{c}_mean'], r[f'{c}_std']).replace('$\\pm$', '±')
                                 for c in cols) + " |")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table*}", ""]
    _write(path, "\n".join(lines), "\n".join(md) + "\n")


def write_all(res, cfg, outdir):
    os.makedirs(outdir, exist_ok=True)
    q = cfg["tier_quantiles"]
    if "known_metrics" in res and not res["known_metrics"].empty:
        _table(res["known_metrics"], ["dataset", "model"],
               ["accuracy", "precision", "recall", "f1", "auc", "fpr", "mcc"],
               ["Acc.", "Prec.", "Rec.", "F1", "AUC", "FPR", "MCC"],
               f"Known-attack detection, mean $\\pm$ std over {cfg['n_folds']}-fold "
               f"stratified CV. All models operate at the same threshold: the "
               f"{q['alert']:.3g} quantile of their score on benign validation flows.",
               "tab:known", os.path.join(outdir, "table_known"))
        fam = res["known_family"]
        piv = (fam[fam.model.isin(["xgboost", "isolation_forest", "knn", "hybrid", "hybrid_max", "hybrid_knn"])]
               .groupby(["dataset", "family", "model"])["flagged_rate"].mean()
               .unstack("model").round(3))
        piv.to_csv(os.path.join(outdir, "table_known_per_family.csv"))
        with open(os.path.join(outdir, "table_known_per_family.md"), "w", encoding="utf-8") as f:
            f.write("Fraction of flows flagged (score > tau_a); the Benign row is the FPR.\n\n")
            f.write(piv.to_string())
        cm = (res["known_metrics"].groupby(["dataset", "model"])[["tp", "fn", "fp", "tn"]]
              .sum())
        cm.to_csv(os.path.join(outdir, "confusion_matrices_summed_over_folds.csv"))

    if "zd_metrics" in res and not res["zd_metrics"].empty:
        _table(res["zd_metrics"], ["dataset", "model"],
               ["zd_accuracy", "zd_recall", "zd_detection", "zd_fpr", "zd_auc"],
               ["ZD Acc.", "ZD Recall", "ZD Detection", "ZD FPR", "ZD AUC"],
               "Zero-day detection under leave-one-family-out, mean $\\pm$ std over "
               "held-out families and seeds. ZD Recall: held-out flows with score "
               "$>\\tau_a$; ZD Detection: held-out flows with score $>\\tau_m$.",
               "tab:zeroday", os.path.join(outdir, "table_zeroday"))
        zd = res["zd_metrics"]
        abl = zd[zd.model.isin(["xgboost", "isolation_forest", "knn", "hybrid", "hybrid_max", "hybrid_knn"])]
        _table(abl, ["dataset", "model"], ["known_f1", "zd_recall", "zd_detection", "zd_fpr"],
               ["Known F1", "ZD Recall", "ZD Detection", "ZD FPR"],
               "Ablation: contribution of each module (same zero-day splits).",
               "tab:ablation", os.path.join(outdir, "table_ablation"))
        (zd.groupby(["dataset", "heldout_family", "model"])
           [["zd_recall", "zd_detection", "zd_fpr", "zd_auc"]].agg(["mean", "std"])
           .round(3).to_csv(os.path.join(outdir, "table_zeroday_per_family.csv")))

    if "complementarity" in res and not res["complementarity"].empty:
        c = res["complementarity"]
        agg = (c.groupby(["dataset", "detector", "classifier"])
               [["detector_only", "classifier_only", "both"]].mean().round(3))
        agg.to_csv(os.path.join(outdir, "table_complementarity.csv"))
        fam_agg = (c.groupby(["dataset", "heldout_family", "detector", "classifier"])
                   [["detector_only", "classifier_only", "both"]].mean().round(3))
        fam_agg.to_csv(os.path.join(outdir, "table_complementarity_per_family.csv"))
        with open(os.path.join(outdir, "table_complementarity.md"), "w", encoding="utf-8") as f:
            f.write("Share of held-out (zero-day) flows flagged at each model's own Alert "
                    "threshold (~1% benign FPR).\n'detector_only' = caught by the anomaly "
                    "detector but missed by the classifier: the ceiling on what fusion can add."
                    "\n\n")
            f.write(agg.to_string())

    if "learn_metrics" in res and not res["learn_metrics"].empty:
        L = res["learn_metrics"]
        cols = ["zd_detection", "zd_recall", "zd_fpr", "zd_auc", "reviewed_attacks",
                "reviewed_false_alarms"]
        agg = L.groupby(["dataset", "budget"])[cols].agg(["mean", "std"]).round(3)
        agg.to_csv(os.path.join(outdir, "table_learn.csv"))
        fam = L.groupby(["dataset", "heldout_family", "budget"])[["zd_detection", "zd_recall"]].mean().round(3)
        fam.to_csv(os.path.join(outdir, "table_learn_per_family.csv"))
        with open(os.path.join(outdir, "table_learn.md"), "w", encoding="utf-8") as f:
            f.write("Learn phase: detection of the held-out family on the never-reviewed evaluation pool "
                    "after the analyst reviews the b highest-risk escalated flows (b = budget).\n\n")
            f.write(agg.to_string()); f.write("\n\nPer family (mean over seeds):\n\n"); f.write(fam.unstack("budget").to_string())

    if "holdout" in res and not res["holdout"].empty:
        h = res["holdout"]
        lines = [r"\begin{table}[t]", r"\centering",
                 r"\caption{Held-out attack families for zero-day evaluation.}",
                 r"\label{tab:holdout}", r"\footnotesize",
                 r"\begin{tabular}{llrrr}", r"\toprule",
                 r"Dataset & Held-out family & Flows (total) & Held-out test & Benign test \\",
                 r"\midrule"]
        for _, r in h.iterrows():
            lines.append(f"{DS_NAMES.get(r.dataset, r.dataset)} & {r.family} & "
                         f"{r.n_family_total:,} & {r.n_heldout_test:,} & {r.n_benign_test:,} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        _write(os.path.join(outdir, "table_holdout"), "\n".join(lines), h.to_string() + "\n")

    if "decisions" in res and not res["decisions"].empty:
        d = res["decisions"].copy()
        d["group"] = d.apply(lambda r: "Benign" if r.family == "Benign" else
                             ("Zero-day (held-out)" if r.setting == "zeroday" else "Known attack"),
                             axis=1)
        acts = ["Normal", "Monitor", "Alert", "Block"]
        keys = ["dataset", "model", "group"] if "model" in d else ["dataset", "group"]
        agg = d.groupby(keys)[acts].sum()
        pct = agg.div(agg.sum(axis=1), axis=0).mul(100).round(1)
        pct.to_csv(os.path.join(outdir, "table_decisions_percent.csv"))
        with open(os.path.join(outdir, "table_decisions_percent.md"), "w", encoding="utf-8") as f:
            f.write("Response-policy actions (% of flows per group).\n\n")
            f.write(pct.to_string())
