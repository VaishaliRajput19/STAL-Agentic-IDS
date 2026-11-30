"""Preprocessing, supervised classifiers, anomaly scorer, risk fusion, policy."""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder, StandardScaler

_WARNED = set()
ACTIONS = np.array(["Normal", "Monitor", "Alert", "Block"])


# --------------------------------------------------------------------------
# Sense phase: Eq. (1). Fit on the TRAINING split only.
# --------------------------------------------------------------------------
def signed_log1p(x):
    """sign(x) * log(1 + |x|): compresses heavy-tailed flow counts/rates."""
    return np.sign(x) * np.log1p(np.abs(x))


def build_preprocessor(num_cols, cat_cols, log_transform=True):
    steps = [("impute", SimpleImputer(strategy="median"))]
    if log_transform:
        steps.append(("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")))
    steps += [("var", VarianceThreshold(0.0)), ("zscore", StandardScaler())]
    transformers = [("num", Pipeline(steps), num_cols)]
    if cat_cols:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]), cat_cols))
    return ColumnTransformer(transformers, remainder="drop")


# --------------------------------------------------------------------------
# Threat Classification Agent: Eq. (2)
# --------------------------------------------------------------------------
def make_classifier(name, params, seed, allow_fallback=False):
    params = dict(params or {})
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, **params)
    if name == "mlp":
        if "hidden_layer_sizes" in params:
            params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
        return MLPClassifier(activation="relu", random_state=seed, **params)
    if name == "xgboost":
        try:
            from xgboost import XGBClassifier
            return XGBClassifier(random_state=seed, eval_metric="logloss", **params)
        except ImportError:
            return _fallback(name, params, seed, allow_fallback)
    if name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
            return LGBMClassifier(random_state=seed, verbose=-1, **params)
        except ImportError:
            return _fallback(name, params, seed, allow_fallback)
    raise ValueError(f"unknown classifier {name}")


def _fallback(name, params, seed, allow):
    if not allow:
        raise ImportError(f"{name} is not installed. `pip install -r requirements.txt`")
    from sklearn.ensemble import HistGradientBoostingClassifier
    if name not in _WARNED:
        _WARNED.add(name)
        warnings.warn(f"{name} not installed: using HistGradientBoosting stand-in "
                      "(smoke test only, NOT for paper results)")
    return HistGradientBoostingClassifier(max_iter=params.get("n_estimators", 100),
                                          learning_rate=params.get("learning_rate", 0.1),
                                          random_state=seed)


# --------------------------------------------------------------------------
# Anomaly scorers: Isolation Forest (Hybrid-Avg baseline) and kNN novelty agent, Eq. (3)
# --------------------------------------------------------------------------
class AnomalyScorer:
    """Isolation Forest anomaly score s_i.

    raw score  = -IsolationForest.score_samples(x) = 2^(-E[h(x)] / c(psi)),
                 where psi is the sub-sample size (max_samples), as in
                 Liu, Ting & Zhou (2008).
    benign_cdf = fraction of benign VALIDATION flows with a lower raw score,
                 i.e. the anomaly percentile relative to normal traffic. This
                 puts s_i on the same [0, 1] scale as the classifier
                 probability before fusion.
    """

    def __init__(self, params, seed, train_on="benign", normalization="benign_cdf"):
        self.model = IsolationForest(random_state=seed, **dict(params or {}))
        self.train_on = train_on
        self.normalization = normalization
        self.pct = None

    def fit(self, X, y):
        Xfit = X[y == 0] if self.train_on == "benign" else X
        self.model.fit(Xfit)
        return self

    def raw(self, X):
        return -self.model.score_samples(X)

    def calibrate(self, X_benign_val):
        self.pct = BenignPercentile(self.raw(X_benign_val))
        return self

    def score(self, X):
        r = self.raw(X)
        if self.normalization == "raw":
            return r
        if self.pct is None:
            raise RuntimeError("call calibrate() before score()")
        return self.pct(r)


class KNNScorer:
    """Distance-based novelty score: mean Euclidean distance from a flow to its k
    nearest BENIGN training flows (on the log-scaled, standardized features).

    The reference set is a fixed random sample of benign training flows
    (n_reference) to bound runtime. Scores are mapped to the benign-validation
    percentile exactly like the Isolation Forest score.
    """

    def __init__(self, params, seed):
        p = dict(params or {})
        self.k = int(p.get("k", 5))
        self.n_ref = int(p.get("n_reference", 20000))
        self.seed = seed
        self.nn = None
        self.pct = None

    def fit(self, X, y):
        ref = X[y == 0]
        if len(ref) > self.n_ref:
            idx = np.random.default_rng(self.seed).choice(len(ref), self.n_ref, replace=False)
            ref = ref[idx]
        self.nn = NearestNeighbors(n_neighbors=self.k, algorithm="brute", n_jobs=-1).fit(ref)
        return self

    def raw(self, X):
        d, _ = self.nn.kneighbors(X, return_distance=True)
        return d.mean(axis=1)

    def calibrate(self, X_benign_val):
        self.pct = BenignPercentile(self.raw(X_benign_val))
        return self

    def score(self, X):
        return self.pct(self.raw(X))


# --------------------------------------------------------------------------
# Risk fusion (max: Eq. 4; average: Eq. 5) and response policy (Eq. 6)
# --------------------------------------------------------------------------
def fuse(p, s, alpha):
    """Original averaging fusion, Eq. (5)."""
    return alpha * p + (1.0 - alpha) * s


class BenignPercentile:
    """Maps any score to its percentile among BENIGN validation flows (0-1).

    Applied to the classifier probability and to the anomaly score, it puts both
    agents on the same scale: 0.99 means "higher than 99% of normal traffic".
    """

    TIE_EPS = 1e-4

    def __init__(self, benign_val_scores):
        self.ref = np.sort(np.asarray(benign_val_scores, dtype=float))
        self.lo, self.hi = self.ref[0], self.ref[-1]

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        pct = np.searchsorted(self.ref, x, side="right") / len(self.ref)
        # tie-breaker: keeps the raw ordering among tied values and above the benign
        # maximum, so thresholds at high quantiles never sit exactly at 1.0
        span = self.hi - self.lo if self.hi > self.lo else 1.0
        return pct + self.TIE_EPS * (x - self.lo) / span


def fuse_max(p_pct, s_pct):
    """Max-fusion: alarm if EITHER agent finds the flow unusual for normal traffic."""
    return np.maximum(p_pct, s_pct)


def tier_thresholds(val_scores, y_val, quantiles):
    """tau_m, tau_a, tau_b = quantiles of the score on benign validation flows."""
    b = val_scores[y_val == 0]
    t = {k: float(np.quantile(b, q)) for k, q in quantiles.items()}
    assert t["block"] >= t["alert"] >= t["monitor"], t
    return t


def policy(scores, t):
    idx = np.select([scores > t["block"], scores > t["alert"], scores > t["monitor"]],
                    [3, 2, 1], 0)
    return ACTIONS[idx]
