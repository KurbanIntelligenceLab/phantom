#!/usr/bin/env python3
"""Held-out fit of the learned end-to-end surrogates (pixels -> realized detector score) of MV-CNN and
STREAM-MV, for the supplement (supp:mechanism) and Sec. 5.2.

Reads the per-epoch training logs (results_csv/merged/pr_sscore_train.csv for MV-CNN,
sscore_train_stream_mv.csv for STREAM-MV). The attacked checkpoint is the epoch with the best held-out
within-clip change correlation (the quantity a gradient attack follows); keys report that correlation
and the across-clip score correlation at the same checkpoint.

    python analysis/surrogate_keys.py    # prints the keys
"""
from __future__ import annotations

import os
import sys

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
LOGS = {"mv_cnn": "pr_sscore_train.csv", "stream_mv": "sscore_train_stream_mv.csv"}


def surrogate_keys() -> dict:
    keys, dmax = {}, []
    for pipe, f in LOGS.items():
        p = os.path.join(ROOT, "results_csv", "merged", f)
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p)
        for ds, g in d.groupby("dataset"):
            b = g.loc[g.val_delta_corr.idxmax()]
            keys[f"sur.dcorr.{pipe}.{ds}"] = f"{b.val_delta_corr:.2f}"
            keys[f"sur.corr.{pipe}.{ds}"] = f"{b.val_corr:.2f}".replace("-", "$-$")
            dmax.append(b.val_delta_corr)
    if dmax:
        keys["sur.dcorr.max"] = f"{max(dmax):.2f}"
    return keys


if __name__ == "__main__":
    for k, v in sorted(surrogate_keys().items()):
        print(f"{k}={v}")
    sys.exit(0)
