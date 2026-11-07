#!/usr/bin/env python3
"""Experiment harness, stage 1: prompt-grouped cross-validation folds (run locally after
`slurmboard sync pull pr_inventory`; writes manifests/pr_folds.csv, which jobs read).

Design (paper/PLAN.md section 4.1, P4 and P9)
* Eligible clips probed cleanly and cover config.T frames at config.FPS, recomputed here from
  the probed frame count and rate (the inventory's covers_t column records its own T).
* Every prompt group (inventory column prompt_key) is hashed to one of N_FOLDS folds, so all
  renderings of a prompt land in the same fold: no prompt is ever in a readout's training data
  and in its test data.
* Per dataset and fold, the pool holds GEN_PER_FOLD generated clips, stratified evenly over
  generators, with role "attack", and REAL_PER_FOLD real clips with role "calib".
* Fold f is evaluated with a readout trained on the pools of the other folds, its threshold set on
  its own calib clips, and its attack set drawn from its own attack clips.
"""
from __future__ import annotations

import glob
import hashlib
import sys

import numpy as np
import pandas as pd

from phantom import clips, config

GEN_PER_FOLD = 1000
REAL_PER_FOLD = 2000
SEED = 0
OUT = "manifests/pr_folds.csv"


def fold_of(dataset: str, key: str) -> int:
    h = hashlib.sha1(f"{dataset}:{key}".encode()).hexdigest()
    return int(h, 16) % config.N_FOLDS


def eligible(inv: pd.DataFrame) -> pd.Series:
    covers = [bool(pd.notna(n) and pd.notna(f) and clips.frames_at_fps(int(n), float(f), config.T, config.FPS))
              for n, f in zip(inv["n_frames"], inv["fps"])]
    return pd.Series(covers, index=inv.index) & inv["error"].isna()


def build(inv: pd.DataFrame) -> pd.DataFrame:
    ok = inv[eligible(inv)].copy()
    ok["fold"] = [fold_of(d, k) for d, k in zip(ok["dataset"], ok["prompt_key"])]
    rng = np.random.default_rng(SEED)
    parts = []
    for (ds, fold), g in ok.groupby(["dataset", "fold"], sort=True):
        gens = sorted(g.loc[g.label == 1, "generator"].unique())
        quota = GEN_PER_FOLD // len(gens)
        for gen in gens:
            cand = g[(g.label == 1) & (g.generator == gen)]
            if len(cand) < quota:
                raise AssertionError(f"{ds} fold {fold} {gen}: {len(cand)} eligible < quota {quota}")
            parts.append(cand.iloc[rng.permutation(len(cand))[:quota]].assign(role="attack"))
        reals = g[g.label == 0]
        if len(reals) < REAL_PER_FOLD:
            raise AssertionError(f"{ds} fold {fold}: {len(reals)} eligible reals < {REAL_PER_FOLD}")
        parts.append(reals.iloc[rng.permutation(len(reals))[:REAL_PER_FOLD]].assign(role="calib"))
    out = pd.concat(parts, ignore_index=True)
    cols = ["dataset", "fold", "role", "clip_id", "generator", "label", "prompt_key", "path",
            "n_frames", "fps"]
    return out[cols].sort_values(["dataset", "fold", "role", "generator", "clip_id"]).reset_index(drop=True)


def check(folds: pd.DataFrame) -> None:
    """Fail loudly on any leakage or duplication."""
    assert not folds.duplicated(["dataset", "clip_id"]).any(), "a clip appears twice"
    per_key = folds.groupby(["dataset", "prompt_key"])["fold"].nunique()
    assert (per_key == 1).all(), "a prompt spans several folds"
    assert set(folds.loc[folds.role == "attack", "label"]) == {1}
    assert set(folds.loc[folds.role == "calib", "label"]) == {0}


def main() -> int:
    files = [f for f in sorted(glob.glob("results/pr_inventory/sh_*.csv"))]
    if not files:
        print("no inventory shards; run `slurmboard --json sync pull pr_inventory` first")
        return 1
    inv = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    inv = inv.drop_duplicates(["dataset", "clip_id"])
    print(f"EXP=pr_splits seed={SEED} folds={config.N_FOLDS} gen_per_fold={GEN_PER_FOLD} "
          f"real_per_fold={REAL_PER_FOLD} T={config.T} fps={config.FPS} inventory_rows={len(inv)}")
    summary = (inv.assign(eligible=eligible(inv))
               .groupby(["dataset", "generator"])
               .agg(clips=("clip_id", "size"), eligible=("eligible", "sum"),
                    fps_median=("fps", "median"), frames_median=("n_frames", "median")))
    print(summary.to_string())
    folds = build(inv)
    check(folds)
    folds.to_csv(OUT, index=False)
    counts = folds.groupby(["dataset", "fold", "role"]).size().unstack("role")
    print(counts.to_string())
    print(f"RESULT exp=pr_splits rows={len(folds)} out={OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
