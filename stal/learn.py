"""Learn phase: closed-loop analyst feedback on zero-day escalations.

For every leave-one-family-out split (same splits as the zero-day protocol):

  1. The held-out (unseen) family and the benign test flows are each split into
     a FEEDBACK pool and an EVALUATION pool (disjoint).
  2. Round 0: the Hybrid-kNN agents are trained without the held-out family and
     score the feedback pool; flows with R > tau_m are escalated.
  3. Analyst review: an analyst inspects the b highest-risk escalated flows
     (budget b). Their true labels stand in for the analyst's verdicts.
  4. Learn: the reviewed flows are added to the training data, XGBoost is
     retrained, confirmed false alarms are added to the kNN benign reference,
     and thresholds are re-calibrated on the (unchanged) validation set.
  5. Detection of the same family is measured on the EVALUATION pool, which was
     never reviewed, before (b = 0) and after learning.

The evaluation pool never contributes to training, so the measured gain is the
effect of learning from feedback, not of seeing the test flows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .data import BENIGN, Dataset
from .metrics import zero_day_metrics
from .models import (BenignPercentile, KNNScorer, build_preprocessor, fuse_max,
                     make_classifier, tier_thresholds)


def _strat(family, min_count=2):
    s = pd.Series(family)
    c = s.value_counts()
    return s.where(~s.isin(c[c < min_count].index), "__rare__").to_numpy()


def _score_round(Xtr, ytr, Xva, yva, evals, cfg, seed, knn_extra_benign=None):
    """Fit XGBoost + kNN, calibrate on validation, return R for every eval set."""
    clf = make_classifier(cfg["hybrid_base"], cfg["models"].get(cfg["hybrid_base"]), seed,
                          cfg["allow_fallback_models"])
    clf.fit(Xtr, ytr)
    p = {k: clf.predict_proba(X)[:, 1] for k, X in evals.items()}
    p_va = clf.predict_proba(Xva)[:, 1]

    kn = KNNScorer(cfg["models"].get("knn"), seed)
    if knn_extra_benign is not None and len(knn_extra_benign):
        kn.fit(np.vstack([Xtr[ytr == 0], knn_extra_benign]),
               np.zeros(int((ytr == 0).sum()) + len(knn_extra_benign), dtype=int))
    else:
        kn.fit(Xtr, ytr)
    kn.calibrate(Xva[yva == 0])
    s_va = kn.score(Xva)
    pct = BenignPercentile(p_va[yva == 0])
    R_va = fuse_max(pct(p_va), s_va)
    t = tier_thresholds(R_va, yva, cfg["tier_quantiles"])
    R = {k: fuse_max(pct(p[k]), kn.score(X)) for k, X in evals.items()}
    return R, t


def run_learn(ds: Dataset, cfg):
    lcfg = cfg.get("learn", {})
    budgets = lcfg.get("budgets", [0, 25, 100, 400])
    fb_frac = lcfg.get("feedback_fraction", 0.5)
    zcfg = cfg["zero_day"]
    counts = pd.Series(ds.family).value_counts()
    eligible = [f for f, c in counts.items() if f != BENIGN and c >= zcfg["min_family_samples"]]
    if len([f for f in counts.index if f != BENIGN]) < 2 or not eligible:
        print(f"    [{ds.name}] SKIPPING learn: needs >= 2 attack families")
        return {"learn_metrics": pd.DataFrame()}
    print(f"    [{ds.name}] learn phase, families {eligible}, budgets {budgets}")
    rows = []
    for seed in zcfg["seeds"]:
        rng = np.random.default_rng(1000 + seed)
        for fam in eligible:
            held = np.where(ds.family == fam)[0]
            rest = np.where(ds.family != fam)[0]
            if len(held) > zcfg["max_heldout_samples"]:
                held = rng.choice(held, zcfg["max_heldout_samples"], replace=False)
            rest_tr, rest_te = train_test_split(rest, test_size=zcfg["test_fraction"],
                                                stratify=_strat(ds.family[rest]), random_state=seed)
            tr, va = train_test_split(rest_tr, test_size=cfg["val_fraction"],
                                      stratify=_strat(ds.family[rest_tr]), random_state=seed)
            benign_te = rest_te[ds.family[rest_te] == BENIGN]
            held = rng.permutation(held)
            benign_te = rng.permutation(benign_te)
            h_fb, h_ev = held[: int(len(held) * fb_frac)], held[int(len(held) * fb_frac):]
            b_fb, b_ev = benign_te[: int(len(benign_te) * fb_frac)], benign_te[int(len(benign_te) * fb_frac):]
            assert not np.isin(ds.family[np.concatenate([tr, va])], [fam]).any()
            assert not set(h_fb) & set(h_ev) and not set(b_fb) & set(b_ev)

            pre = build_preprocessor(ds.num_cols, ds.cat_cols, cfg.get("log_transform", True))
            Xtr = pre.fit_transform(ds.X.iloc[tr]).astype(np.float32)
            T = lambda idx: pre.transform(ds.X.iloc[idx]).astype(np.float32)
            Xva, Xfb, Xev = T(va), T(np.concatenate([h_fb, b_fb])), T(np.concatenate([h_ev, b_ev]))
            ytr, yva = ds.y[tr], ds.y[va]
            y_fb = np.r_[np.ones(len(h_fb), int), np.zeros(len(b_fb), int)]
            y_ev = np.r_[np.ones(len(h_ev), int), np.zeros(len(b_ev), int)]
            held_ev = y_ev == 1

            R0, t0 = _score_round(Xtr, ytr, Xva, yva, {"fb": Xfb, "ev": Xev}, cfg, seed)
            escalated = np.where(R0["fb"] > t0["monitor"])[0]
            order = escalated[np.argsort(-R0["fb"][escalated])]
            print(f"    [{ds.name}] seed {seed} {fam}: {len(h_fb)} feedback / {len(h_ev)} eval held-out flows, "
                  f"{len(escalated)} escalated in feedback pool")

            for b in budgets:
                rev = order[:b]
                n_att = int(y_fb[rev].sum())
                if b == 0:
                    R, t = R0, t0
                else:
                    Xtr2 = np.vstack([Xtr, Xfb[rev]])
                    ytr2 = np.r_[ytr, y_fb[rev]]
                    fa = Xfb[rev][y_fb[rev] == 0]
                    R, t = _score_round(Xtr2, ytr2, Xva, yva, {"ev": Xev}, cfg, seed, knn_extra_benign=fa)
                zm = zero_day_metrics(y_ev, R["ev"], held_ev, t)
                rows.append({"dataset": ds.name, "seed": seed, "heldout_family": fam, "budget": b,
                             "reviewed": int(len(rev)), "reviewed_attacks": n_att,
                             "reviewed_false_alarms": int(len(rev) - n_att),
                             "escalated_in_feedback_pool": int(len(escalated)),
                             "n_eval_heldout": int(len(h_ev)), **zm})
    return {"learn_metrics": pd.DataFrame(rows)}
