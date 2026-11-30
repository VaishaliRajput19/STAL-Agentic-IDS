"""Experiment protocols.

run_known   : stratified k-fold CV on all families (known-attack detection).
run_zeroday : leave-one-family-out (LOFO) zero-day evaluation, repeated over seeds.

In every split the preprocessor, all models, the anomaly-score calibration and
all thresholds are fit on training/validation data only; test data is touched
only for scoring.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from .data import BENIGN, Dataset
from .metrics import binary_metrics, family_detection, zero_day_metrics
from .models import (AnomalyScorer, BenignPercentile, KNNScorer, build_preprocessor, fuse,
                     fuse_max, make_classifier, policy, tier_thresholds)


def _strat_labels(family, min_count):
    """Families too small to stratify are pooled into one stratum."""
    s = pd.Series(family)
    counts = s.value_counts()
    rare = counts[counts < min_count].index
    return s.where(~s.isin(rare), "__rare__").to_numpy()


def _fit_all(ds: Dataset, tr, va, test_sets: dict, cfg, seed):
    """Fit preprocessing + every model on `tr`, calibrate on `va`.

    Returns scores[model][split] for split in {"val", *test_sets}, and timings.
    """
    pre = build_preprocessor(ds.num_cols, ds.cat_cols, cfg.get("log_transform", True))
    Xtr = pre.fit_transform(ds.X.iloc[tr]).astype(np.float32)
    Xva = pre.transform(ds.X.iloc[va]).astype(np.float32)
    Xte = {k: pre.transform(ds.X.iloc[idx]).astype(np.float32) for k, idx in test_sets.items()}
    ytr, yva = ds.y[tr], ds.y[va]

    scores, timing = {}, {}
    for name in cfg["classifiers"]:
        clf = make_classifier(name, cfg["models"].get(name), seed, cfg["allow_fallback_models"])
        t0 = time.perf_counter(); clf.fit(Xtr, ytr); timing[name] = time.perf_counter() - t0
        scores[name] = {"val": clf.predict_proba(Xva)[:, 1]}
        t0 = time.perf_counter()
        for k, X in Xte.items():
            scores[name][k] = clf.predict_proba(X)[:, 1]
        timing[name + "_predict_per_flow_ms"] = (
            1e3 * (time.perf_counter() - t0) / max(1, sum(len(v) for v in Xte.values())))

    an = AnomalyScorer(cfg["models"]["isolation_forest"], seed,
                       cfg["iforest_train_on"], cfg["anomaly_normalization"])
    t0 = time.perf_counter(); an.fit(Xtr, ytr); timing["isolation_forest"] = time.perf_counter() - t0
    an.calibrate(Xva[yva == 0])
    scores["isolation_forest"] = {"val": an.score(Xva), **{k: an.score(X) for k, X in Xte.items()}}

    if _knn_on(cfg):
        kn = KNNScorer(cfg["models"].get("knn"), seed)
        t0 = time.perf_counter(); kn.fit(Xtr, ytr); kn.calibrate(Xva[yva == 0])
        scores["knn"] = {"val": kn.score(Xva), **{k: kn.score(X) for k, X in Xte.items()}}
        timing["knn"] = time.perf_counter() - t0

    base, iso = scores[cfg["hybrid_base"]], scores["isolation_forest"]
    # (a) original averaging fusion, Eq. (5)
    scores["hybrid"] = {k: fuse(base[k], iso[k], cfg["alpha"]) for k in base}
    for a in cfg["alpha_grid"]:
        scores[f"hybrid@{a:.2f}"] = {k: fuse(base[k], iso[k], a) for k in base}
    # (b) max-fusion on the benign-percentile scale, for every classifier base
    for c in cfg["classifiers"]:
        pct = BenignPercentile(scores[c]["val"][yva == 0])
        scores[f"maxfuse_{c}"] = {k: fuse_max(pct(scores[c][k]), iso[k]) for k in scores[c]}
        if _knn_on(cfg):
            scores[f"kmax_{c}"] = {k: fuse_max(pct(scores[c][k]), scores["knn"][k])
                                   for k in scores[c]}
        if c == cfg["hybrid_base"]:
            scores["hybrid_max"] = scores[f"maxfuse_{c}"]
            scores["_p_pct"] = {k: pct(scores[c][k]) for k in scores[c]}
            if _knn_on(cfg):
                scores["hybrid_knn"] = scores[f"kmax_{c}"]
    return scores, timing, yva


def _anomaly_of(cfg):
    return "knn" if _proposed(cfg) == "hybrid_knn" else "isolation_forest"


def _knn_on(cfg):
    return cfg.get("models", {}).get("knn", {}).get("enabled", False)


PROPOSED_DEFAULT = "hybrid_max"


def _proposed(cfg):
    return cfg.get("proposed", PROPOSED_DEFAULT)


def _main_models(cfg):
    others = [c for c in cfg["classifiers"] if c != cfg["hybrid_base"]]
    m = list(cfg["classifiers"]) + ["isolation_forest", "hybrid", "hybrid_max"]
    m += [f"maxfuse_{c}" for c in others]
    if _knn_on(cfg):
        m += ["knn", "hybrid_knn"] + [f"kmax_{c}" for c in others]
    return m


def _hybrids(cfg):
    return ("hybrid", "hybrid_max") + (("hybrid_knn",) if _knn_on(cfg) else ())


# --------------------------------------------------------------------------
def run_known(ds: Dataset, cfg):
    seed = cfg["random_seed"]
    k = cfg["n_folds"]
    strat = _strat_labels(ds.family, 2 * k)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    rows, fam_rows, sweep, dec_rows, time_rows, alerts = [], [], [], [], [], []
    curves = {m: ([], []) for m in _main_models(cfg)}

    for fold, (tr_full, te) in enumerate(skf.split(np.zeros(len(strat)), strat)):
        print(f"    [{ds.name}] known-attack fold {fold + 1}/{k}")
        tr, va = train_test_split(tr_full, test_size=cfg["val_fraction"],
                                  stratify=_strat_labels(ds.family[tr_full], 2),
                                  random_state=seed + fold)
        scores, timing, yva = _fit_all(ds, tr, va, {"test": te}, cfg, seed + fold)
        yte, fte = ds.y[te], ds.family[te]
        time_rows.append({"dataset": ds.name, "fold": fold, **timing})

        for m in _main_models(cfg):
            t = tier_thresholds(scores[m]["val"], yva, cfg["tier_quantiles"])
            met = binary_metrics(yte, scores[m]["test"], t["alert"])
            rows.append({"dataset": ds.name, "fold": fold, "model": m, **met,
                         "tau_m": t["monitor"], "tau_a": t["alert"], "tau_b": t["block"]})
            for f, (rate, n) in family_detection(fte, scores[m]["test"], t["alert"]).items():
                fam_rows.append({"dataset": ds.name, "fold": fold, "model": m,
                                 "family": f, "flagged_rate": rate, "n": n})
            ys, ss = curves[m]
            ys.append(yte); ss.append(scores[m]["test"])

        for a in cfg["alpha_grid"]:
            key = f"hybrid@{a:.2f}"
            t = tier_thresholds(scores[key]["val"], yva, cfg["tier_quantiles"])
            met = binary_metrics(yte, scores[key]["test"], t["alert"])
            sweep.append({"dataset": ds.name, "setting": "known", "split": fold,
                          "alpha": a, "f1": met["f1"], "recall": met["recall"],
                          "fpr": met["fpr"], "auc": met["auc"]})

        # response-policy decisions per family, for both fusion rules
        for hm in _hybrids(cfg):
            t = tier_thresholds(scores[hm]["val"], yva, cfg["tier_quantiles"])
            acts = policy(scores[hm]["test"], t)
            for f in np.unique(fte):
                vc = pd.Series(acts[fte == f]).value_counts()
                dec_rows.append({"dataset": ds.name, "model": hm, "setting": "known",
                                 "split": fold, "family": f,
                                 **{a: int(vc.get(a, 0)) for a in
                                    ["Normal", "Monitor", "Alert", "Block"]}})

        if fold == 0:
            t = tier_thresholds(scores[_proposed(cfg)]["val"], yva, cfg["tier_quantiles"])
            acts = policy(scores[_proposed(cfg)]["test"], t)
            alerts.append(_alerts_for_llm(ds, te, scores, acts, t, cfg, "known"))
        if cfg.get("alerts_only"):
            break

    curves = {m: (np.concatenate(v[0]), np.concatenate(v[1])) for m, v in curves.items()}
    return {
        "known_metrics": pd.DataFrame(rows), "known_family": pd.DataFrame(fam_rows),
        "alpha_sweep": pd.DataFrame(sweep), "decisions": pd.DataFrame(dec_rows),
        "timing": pd.DataFrame(time_rows), "llm_alerts": pd.concat(alerts),
        "curves": curves,
    }


# --------------------------------------------------------------------------
def run_zeroday(ds: Dataset, cfg):
    zcfg = cfg["zero_day"]
    counts = pd.Series(ds.family).value_counts()
    eligible = [f for f, c in counts.items()
                if f != BENIGN and c >= zcfg["min_family_samples"]]
    print(f"    [{ds.name}] zero-day held-out families: {eligible}")
    attack_fams = [f for f in counts.index if f != BENIGN]
    empty = {"zd_metrics": pd.DataFrame(), "alpha_sweep": pd.DataFrame(),
             "decisions": pd.DataFrame(), "holdout": pd.DataFrame(),
             "llm_alerts": pd.DataFrame()}
    if len(attack_fams) < 2 or not eligible:
        print(f"    [{ds.name}] SKIPPING zero-day: needs >= 2 attack families, found {attack_fams}")
        return empty
    rows, sweep, dec_rows, holdout_rows, alerts, comp_rows = [], [], [], [], [], []

    for seed in zcfg["seeds"]:
        rng = np.random.default_rng(seed)
        for fam in eligible:
            held = np.where(ds.family == fam)[0]
            rest = np.where(ds.family != fam)[0]
            if len(held) > zcfg["max_heldout_samples"]:
                held = rng.choice(held, zcfg["max_heldout_samples"], replace=False)
            rest_tr, rest_te = train_test_split(
                rest, test_size=zcfg["test_fraction"],
                stratify=_strat_labels(ds.family[rest], 2), random_state=seed)
            tr, va = train_test_split(
                rest_tr, test_size=cfg["val_fraction"],
                stratify=_strat_labels(ds.family[rest_tr], 2), random_state=seed)
            if ds.y[tr].min() == ds.y[tr].max():
                print(f"    [{ds.name}] skip {fam}: no attack flows left for training")
                continue
            benign_te = rest_te[ds.family[rest_te] == BENIGN]
            zd = np.concatenate([held, benign_te])
            # leakage guard: the held-out family never reaches training or validation
            assert not np.isin(ds.family[np.concatenate([tr, va])], [fam]).any()

            print(f"    [{ds.name}] seed {seed} held-out {fam}: "
                  f"{len(held)} held-out + {len(benign_te)} benign test flows")
            scores, _, yva = _fit_all(ds, tr, va, {"zd": zd, "known": rest_te}, cfg, seed)
            yzd = ds.y[zd]
            held_mask = ds.family[zd] == fam
            if seed == zcfg["seeds"][0]:
                holdout_rows.append({"dataset": ds.name, "family": fam,
                                     "n_family_total": int(counts[fam]),
                                     "n_heldout_test": int(len(held)),
                                     "n_benign_test": int(len(benign_te)),
                                     "n_train": int(len(tr)), "n_val": int(len(va))})

            for m in _main_models(cfg):
                t = tier_thresholds(scores[m]["val"], yva, cfg["tier_quantiles"])
                zm = zero_day_metrics(yzd, scores[m]["zd"], held_mask, t)
                km = binary_metrics(ds.y[rest_te], scores[m]["known"], t["alert"])
                rows.append({"dataset": ds.name, "seed": seed, "heldout_family": fam,
                             "model": m, **zm, "known_f1": km["f1"], "known_auc": km["auc"]})

            # complementarity: held-out flows an anomaly detector flags (at its own
            # tau_a) that each classifier misses (at its own tau_a)
            flags = {}
            for m in list(cfg["classifiers"]) + ["isolation_forest"] + (["knn"] if _knn_on(cfg) else []):
                tm = tier_thresholds(scores[m]["val"], yva, cfg["tier_quantiles"])
                flags[m] = scores[m]["zd"][held_mask] > tm["alert"]
            for det in [d for d in ("isolation_forest", "knn") if d in flags]:
                for c in cfg["classifiers"]:
                    comp_rows.append({"dataset": ds.name, "seed": seed, "heldout_family": fam,
                                      "detector": det, "classifier": c,
                                      "detector_only": float((flags[det] & ~flags[c]).mean()),
                                      "classifier_only": float((flags[c] & ~flags[det]).mean()),
                                      "both": float((flags[c] & flags[det]).mean())})

            for a in cfg["alpha_grid"]:
                key = f"hybrid@{a:.2f}"
                t = tier_thresholds(scores[key]["val"], yva, cfg["tier_quantiles"])
                zm = zero_day_metrics(yzd, scores[key]["zd"], held_mask, t)
                sweep.append({"dataset": ds.name, "setting": "zeroday",
                              "split": f"{seed}:{fam}", "alpha": a,
                              "zd_recall": zm["zd_recall"], "zd_detection": zm["zd_detection"],
                              "zd_fpr": zm["zd_fpr"], "zd_auc": zm["zd_auc"]})

            for hm in _hybrids(cfg):
                t = tier_thresholds(scores[hm]["val"], yva, cfg["tier_quantiles"])
                acts_hm = policy(scores[hm]["zd"], t)
                vc = pd.Series(acts_hm[held_mask]).value_counts()
                dec_rows.append({"dataset": ds.name, "model": hm, "setting": "zeroday",
                                 "split": f"{seed}:{fam}", "family": fam,
                                 **{a: int(vc.get(a, 0)) for a in
                                    ["Normal", "Monitor", "Alert", "Block"]}})
                if hm == _proposed(cfg):
                    t, acts = t, acts_hm
            if seed == zcfg["seeds"][0]:
                sel = np.where(held_mask)[0]
                sub = {m: {"zd": scores[m]["zd"][sel]} for m in scores}
                alerts.append(_alerts_for_llm(ds, zd[sel], sub, acts[sel], t, cfg,
                                              f"zeroday:{fam}", split="zd", per_action=5))

    return {"zd_metrics": pd.DataFrame(rows), "alpha_sweep": pd.DataFrame(sweep),
            "decisions": pd.DataFrame(dec_rows), "holdout": pd.DataFrame(holdout_rows),
            "complementarity": pd.DataFrame(comp_rows),
            "llm_alerts": pd.concat(alerts) if alerts else pd.DataFrame()}


# --------------------------------------------------------------------------
def _alerts_for_llm(ds, idx, scores, acts, t, cfg, setting, split="test", per_action=None):
    """Sample real flows per action tier, with p, s, R and context, for the LLM study."""
    per_action = per_action or cfg["llm_alerts_per_action"]
    df = pd.DataFrame({
        "dataset": ds.name, "setting": setting, "row_index": idx,
        "true_family": ds.family[idx], "true_label": ds.label[idx],
        "attack_probability": scores[cfg["hybrid_base"]][split],
        "attack_probability_pct": scores["_p_pct"][split],
        "anomaly_score": scores[_anomaly_of(cfg)][split],
        "risk_score": scores[_proposed(cfg)][split], "policy_action": acts,
        "fusion": "avg" if _proposed(cfg) == "hybrid" else "max",
        "anomaly_detector": _anomaly_of(cfg), "proposed_model": _proposed(cfg), "alpha": cfg["alpha"], "tau_m": t["monitor"], "tau_a": t["alert"], "tau_b": t["block"],
    })
    ctx = ds.context.iloc[idx].reset_index(drop=True).add_prefix("ctx_")
    df = pd.concat([df.reset_index(drop=True), ctx], axis=1)
    parts = [g.sample(min(len(g), per_action), random_state=cfg.get("llm_alert_seed", 0))
             for _, g in df.groupby("policy_action")]
    return pd.concat(parts) if parts else df.head(0)
