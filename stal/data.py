"""Dataset loading, attack-family mapping, cleaning and de-duplication.

Every dataset is reduced to the same representation:
    X       feature DataFrame (numeric columns + optional categorical columns)
    y       binary label (0 = benign, 1 = attack)
    family  attack family per flow ("Benign" for normal traffic)
    label   original fine-grained label (for per-class reporting)
    context columns kept aside for the LLM reasoning agent (not model features)
"""
from __future__ import annotations

import glob
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

BENIGN = "Benign"

# Identifier / leakage-prone columns removed from model features.
ID_COLS = {
    "flow_id", "src_ip", "source_ip", "dst_ip", "destination_ip", "src_port",
    "source_port", "timestamp", "simillarhttp", "srcip", "dstip", "sport",
    "dsport", "stime", "ltime", "unnamed_0",
}

# Columns copied aside as context for the LLM agent (if present).
CONTEXT_CANDIDATES = [
    "protocol", "proto", "protocol_type", "destination_port", "dst_port",
    "service", "flow_duration", "dur", "total_fwd_packets", "tot_fwd_pkts",
    "spkts", "total_backward_packets", "tot_bwd_pkts", "dpkts",
    "flow_bytes_s", "sbytes", "dbytes", "rate",
]


def norm_col(name: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", str(name).strip().lower()).strip("_")


# --------------------------------------------------------------------------
# Attack-family mapping
# --------------------------------------------------------------------------
def family_cicids(label: str) -> str:
    """CICIDS2017 and CSE-CIC-IDS2018 labels -> attack family."""
    l = str(label).strip().lower()
    compact = re.sub(r"[^a-z]", "", l)
    if l in ("benign", "normal"):
        return BENIGN
    if "ddos" in compact:
        return "DDoS"
    if compact.startswith("dos"):
        return "DoS"
    if "portscan" in compact:
        return "PortScan"
    # web checks before brute force: "Brute Force -Web", "Brute Force -XSS"
    if "web" in compact or "xss" in compact or "sql" in compact:
        return "WebAttack"
    if "patator" in compact or "bruteforce" in compact:
        return "BruteForce"
    if "bot" in compact:
        return "Bot"
    if "infilt" in compact:
        return "Infiltration"
    if "heartbleed" in compact:
        return "Heartbleed"
    return "Other"


def family_ciciot(label: str) -> str:
    """CIC-IoT-2023 34-class labels -> 7 attack families + Benign."""
    l = re.sub(r"[^a-z]", "", str(label).strip().lower())
    if "benign" in l:
        return BENIGN
    if l.startswith("ddos"):
        return "DDoS"
    if l.startswith("dos"):
        return "DoS"
    if l.startswith("mirai"):
        return "Mirai"
    if l.startswith("recon") or "vulnerabilityscan" in l:
        return "Recon"
    if "spoof" in l:
        return "Spoofing"
    if "bruteforce" in l:
        return "BruteForce"
    if l.startswith("web"):            # 8-class versions use "Web-based"
        return "Web"
    if any(k in l for k in ("sqlinjection", "xss", "uploading", "backdoor",
                            "browserhijacking", "commandinjection")):
        return "Web"
    return "Other"


def family_unsw(cat) -> str:
    c = str(cat).strip()
    if c == "" or c.lower() in ("nan", "none", "normal"):
        return BENIGN
    c = c.title()
    return {"Backdoors": "Backdoor"}.get(c, c)


FAMILY_MAPS = {"cicids": family_cicids, "ciciot": family_ciciot, "unsw": family_unsw}


# --------------------------------------------------------------------------
@dataclass
class Dataset:
    name: str
    X: pd.DataFrame
    y: np.ndarray
    family: np.ndarray
    label: np.ndarray
    context: pd.DataFrame
    num_cols: list
    cat_cols: list
    summary: dict = field(default_factory=dict)


def _read_sampled(files, label_col, family_col, mapper, bfrac, afrac, rng):
    parts = []
    for path in files:
        print(f"    reading {path}")
        for chunk in pd.read_csv(path, chunksize=250_000, encoding="latin-1"):
            chunk.columns = [norm_col(c) for c in chunk.columns]
            if label_col not in chunk.columns:
                raise KeyError(f"label column '{label_col}' not in {path}; "
                               f"columns: {list(chunk.columns)[:10]}...")
            raw = chunk[label_col].astype(str).str.strip()
            chunk = chunk[raw.str.lower() != label_col]          # repeated headers
            raw = raw[chunk.index]
            if family_col:
                fam = chunk[family_col].map(mapper)
                lab = chunk[family_col].astype(str).str.strip()
                y01 = pd.to_numeric(chunk[label_col], errors="coerce").fillna(0)
                fam = fam.where(~((y01 == 0) & (fam != BENIGN)), BENIGN)
            else:
                fam = raw.map(mapper)
                lab = raw
            chunk = chunk.assign(__family=fam.values, __label=lab.values)
            benign = chunk["__family"] == BENIGN
            pieces = []
            for mask, frac in ((benign, bfrac), (~benign, afrac)):
                sub = chunk[mask]
                if frac < 1.0 and len(sub):
                    sub = sub.sample(frac=frac, random_state=int(rng.integers(1 << 31)))
                pieces.append(sub)
            parts.append(pd.concat(pieces))
    return pd.concat(parts, ignore_index=True)


def load_dataset(name: str, dcfg: dict, seed: int) -> Dataset:
    files = sorted({f for pat in dcfg["files"] for f in glob.glob(pat)})
    if not files:
        raise FileNotFoundError(f"[{name}] no files match {dcfg['files']}")
    rng = np.random.default_rng(seed)
    label_col = norm_col(dcfg["label_col"])
    family_col = norm_col(dcfg["family_col"]) if dcfg.get("family_col") else None
    mapper = FAMILY_MAPS[dcfg["family_map"]]

    df = _read_sampled(files, label_col, family_col, mapper,
                       dcfg.get("benign_sample_frac", 1.0),
                       dcfg.get("attack_sample_frac", 1.0), rng)
    n_read = len(df)

    other = (df["__family"] == "Other").sum()
    if other:
        print(f"    WARNING: {other} rows with unmapped labels "
              f"{df.loc[df['__family'] == 'Other', '__label'].unique()[:10]} dropped")
        df = df[df["__family"] != "Other"]

    # caps per family
    caps = []
    for fam, g in df.groupby("__family", sort=False):
        cap = dcfg.get("max_benign") if fam == BENIGN else dcfg.get("max_per_family")
        if cap and len(g) > cap:
            g = g.sample(n=cap, random_state=int(rng.integers(1 << 31)))
        caps.append(g)
    df = pd.concat(caps, ignore_index=True)

    # ---- features ------------------------------------------------------
    cat_cols = [norm_col(c) for c in dcfg.get("categorical_cols", [])]
    drop = set(ID_COLS) | {norm_col(c) for c in dcfg.get("drop_cols", [])}
    drop |= {label_col, "__family", "__label"}
    if family_col:
        drop.add(family_col)
    context = df[[c for c in CONTEXT_CANDIDATES if c in df.columns]].copy()
    feat_cols = [c for c in df.columns if c not in drop]
    X = df[feat_cols].copy()
    num_cols = [c for c in feat_cols if c not in cat_cols]
    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    for c in cat_cols:
        X[c] = X[c].astype(str).str.strip()
    X[num_cols] = X[num_cols].replace([np.inf, -np.inf], np.nan)
    empty = [c for c in num_cols if X[c].isna().all()]
    X = X.drop(columns=empty)
    num_cols = [c for c in num_cols if c not in empty]

    family = df["__family"].to_numpy()
    label = df["__label"].to_numpy()
    y = (family != BENIGN).astype(np.int8)

    # ---- de-duplication (leakage control) -----------------------------
    key = pd.util.hash_pandas_object(X, index=False).to_numpy()
    kdf = pd.DataFrame({"k": key, "y": y})
    dup_exact = kdf.duplicated(["k", "y"]).to_numpy()
    conflict_keys = kdf[~dup_exact].groupby("k")["y"].nunique()
    conflict_keys = set(conflict_keys[conflict_keys > 1].index)
    conflict = np.isin(key, list(conflict_keys)) if conflict_keys else np.zeros(len(key), bool)
    keep = ~dup_exact & ~conflict

    X = X.loc[keep].reset_index(drop=True)
    context = context.loc[keep].reset_index(drop=True)
    y, family, label = y[keep], family[keep], label[keep]

    fam_counts = pd.Series(family).value_counts().to_dict()
    summary = {
        "dataset": name, "rows_read": int(n_read),
        "duplicates_removed": int(dup_exact.sum()),
        "conflicting_label_rows_removed": int((conflict & ~dup_exact).sum()),
        "rows_final": int(len(y)), "benign": int((y == 0).sum()),
        "attack": int((y == 1).sum()), "n_features": int(X.shape[1]),
        "family_counts": {k: int(v) for k, v in fam_counts.items()},
    }
    print(f"    {name}: {summary['rows_final']} rows "
          f"({summary['benign']} benign / {summary['attack']} attack), "
          f"{summary['n_features']} features, "
          f"{summary['duplicates_removed']} duplicates removed")
    return Dataset(name, X, y, family, label, context, num_cols, cat_cols, summary)
