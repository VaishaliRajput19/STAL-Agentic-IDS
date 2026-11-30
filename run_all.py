"""Run the full STAL evaluation.

    python run_all.py --config configs/config.yaml                     # everything
    python run_all.py --datasets cicids2017 --stages known             # one dataset / stage
    python run_all.py --stages report                                  # rebuild tables/figures
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time

import numpy as np
import pandas as pd
import sklearn
import yaml

from stal import plots, tables
from stal.data import load_dataset
from stal.experiments import run_known, run_zeroday
from stal.learn import run_learn

CSV_KEYS = ["known_metrics", "known_family", "zd_metrics", "alpha_sweep", "decisions",
            "holdout", "timing", "llm_alerts", "complementarity", "learn_metrics"]


def _versions():
    v = {"python": platform.python_version(), "numpy": np.__version__,
         "pandas": pd.__version__, "sklearn": sklearn.__version__}
    for m in ("xgboost", "lightgbm"):
        try:
            v[m] = __import__(m).__version__
        except ImportError:
            v[m] = "NOT INSTALLED"
    return v


def _save(ds_name, stage, res, raw_dir):
    os.makedirs(raw_dir, exist_ok=True)
    for k in CSV_KEYS:
        if k in res and isinstance(res[k], pd.DataFrame) and not res[k].empty:
            res[k].to_csv(os.path.join(raw_dir, f"{ds_name}__{stage}__{k}.csv"), index=False)
    if "curves" in res:
        np.savez_compressed(os.path.join(raw_dir, f"{ds_name}__curves.npz"),
                            **{f"{m}__y": y for m, (y, s) in res["curves"].items()},
                            **{f"{m}__s": s for m, (y, s) in res["curves"].items()})


def _load_all(raw_dir):
    out = {}
    for k in CSV_KEYS:
        fs = [f for f in os.listdir(raw_dir) if f.endswith(f"__{k}.csv")]
        if fs:
            out[k] = pd.concat([pd.read_csv(os.path.join(raw_dir, f)) for f in sorted(fs)],
                               ignore_index=True)
    return out


def report(cfg):
    out = cfg["output_dir"]
    raw_dir = os.path.join(out, "raw")
    res = _load_all(raw_dir)
    tables.write_all(res, cfg, os.path.join(out, "tables"))
    fig_dir = os.path.join(out, "figures")
    if "known_metrics" in res:
        summ = tables.summarize(res["known_metrics"], ["dataset", "model"], ["auc", "pr_auc"])
        for f in os.listdir(raw_dir):
            if f.endswith("__curves.npz"):
                ds = f.split("__")[0]
                z = np.load(os.path.join(raw_dir, f))
                models = sorted({k.rsplit("__", 1)[0] for k in z.files},
                                key=lambda m: tables.ORDER.index(m))
                curves = {m: (z[f"{m}__y"], z[f"{m}__s"]) for m in models}
                plots.roc_pr(ds, curves, summ.loc[ds], fig_dir, cfg["curve_max_points"])
    if "alpha_sweep" in res:
        plots.alpha_sensitivity(res["alpha_sweep"], fig_dir)
    if "zd_metrics" in res:
        plots.zeroday_per_family(res["zd_metrics"], fig_dir)
    print(f"tables -> {out}/tables, figures -> {fig_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--stages", nargs="*", default=["known", "zeroday", "report"],
                    choices=["known", "zeroday", "learn", "report"])
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    out = cfg["output_dir"]
    raw_dir = os.path.join(out, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    names = args.datasets or [n for n, d in cfg["datasets"].items() if d.get("enabled")]
    info = {"config": cfg, "versions": _versions(), "datasets": {},
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    if {"known", "zeroday", "learn"} & set(args.stages):
        for name in names:
            print(f"\n=== {name} ===")
            t0 = time.time()
            ds = load_dataset(name, cfg["datasets"][name], cfg["random_seed"])
            info["datasets"][name] = ds.summary
            if "known" in args.stages:
                _save(name, "known", run_known(ds, cfg), raw_dir)
            if "zeroday" in args.stages:
                _save(name, "zeroday", run_zeroday(ds, cfg), raw_dir)
            if "learn" in args.stages:
                _save(name, "learn", run_learn(ds, cfg), raw_dir)
            info["datasets"][name]["runtime_s"] = round(time.time() - t0, 1)
        info["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(os.path.join(out, f"run_info_{time.strftime('%Y%m%d_%H%M%S')}.json"), "w") as f:
            json.dump(info, f, indent=2, default=str)

    if "report" in args.stages:
        report(cfg)


if __name__ == "__main__":
    main()
