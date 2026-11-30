"""Generate a small synthetic CICIDS2017-style CSV to smoke-test the pipeline.

The numbers it produces mean NOTHING; it only checks that the code runs end to end.
"""
import os

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
FAMILIES = {  # label: (n, mean shift)
    "BENIGN": (12000, 0.0), "DDoS": (1500, 3.0), "PortScan": (1200, -2.5),
    "DoS Hulk": (1200, 2.0), "FTP-Patator": (800, -1.5), "Bot": (600, 1.2),
    "Web Attack \x96 XSS": (300, -3.5), "Heartbleed": (11, 5.0),
}
d = 20
rows = []
for lab, (n, shift) in FAMILIES.items():
    center = np.zeros(d)
    center[rng.choice(d, 6, replace=False)] = shift
    X = rng.normal(center, 1.0, size=(n, d))
    df = pd.DataFrame(X, columns=[f" Feature {i}" for i in range(d)])
    df.insert(0, " Destination Port", rng.integers(1, 65535, n))
    df[" Label"] = lab
    rows.append(df)
df = pd.concat(rows, ignore_index=True)
df.loc[rng.choice(len(df), 50), " Feature 3"] = np.inf
df.loc[rng.choice(len(df), 50), " Feature 4"] = np.nan
df = pd.concat([df, df.sample(200, random_state=1)])          # duplicates
os.makedirs("data/synthetic", exist_ok=True)
half = len(df) // 2
df.iloc[:half].to_csv("data/synthetic/part1.csv", index=False, encoding="latin-1")
df.iloc[half:].to_csv("data/synthetic/part2.csv", index=False, encoding="latin-1")
print("wrote data/synthetic/part{1,2}.csv", df.shape)
