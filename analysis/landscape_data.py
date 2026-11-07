#!/usr/bin/env python3
"""Rows of the realized-score slices (Fig. 2, Fig. S1, keys land.*): results/pr_landscape, where every
(pipeline, quantile) re-run by a swap job (a clip withheld from the paper replaced by the next clip in margin
order, experiments/pr_landscape.py SKIP_CLIPS) takes the place of the original rows."""
from __future__ import annotations

import glob
import os

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SWAP_JOBS = ("landscape_swap",)


def landscape_rows():
    fs = sorted(glob.glob(os.path.join(ROOT, "results", "pr_landscape", "sh_*.csv")))
    if not fs:
        return None
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    for job in SWAP_JOBS:
        sw = sorted(glob.glob(os.path.join(ROOT, "results", job, "sh_*.csv")))
        if not sw:
            continue
        s = pd.concat([pd.read_csv(f) for f in sw], ignore_index=True)
        keys = set(zip(s["pipe"], s["quantile"]))
        d = pd.concat([d[[k not in keys for k in zip(d["pipe"], d["quantile"])]], s], ignore_index=True)
    return d
