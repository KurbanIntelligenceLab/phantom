#!/usr/bin/env python3
"""Validate the local feature shards of the pr_feat_<pipe> jobs (run after `sync pull`).

For each pipeline and shard k of NSHARDS (the split of experiments/pr_features.py: fold rows
[k::NSHARDS]) a landed shard must
  * be free of NUL bytes and hold one well-formed row per expected clip, in order;
  * have numeric feature values on valid rows (finite or empty) and no values on invalid rows.
Prints one line per pipeline and lists every bad or missing shard, so a damaged shard (e.g. two
writers on one $OUT.part) is re-run with `slurmboard run pr_feat_<pipe> --array <k>`.
Usage: python experiments/pr_validate_features.py [pipe ...]
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np
import pandas as pd

NSHARDS = {"codec_mv": 30, "clip_lp": 30, "restrav": 30, "clip_h264": 30, "flow_ts": 10}


def check_shard(path: str, expected: pd.DataFrame) -> str:
    raw = open(path, "rb").read()
    if b"\x00" in raw:
        return "NUL bytes"
    rows = list(csv.reader(raw.decode("utf-8").splitlines()))
    if not rows:
        return "empty"
    header, body = rows[0], rows[1:]
    if header[:4] != ["dataset", "clip_id", "valid", "error"]:
        return f"bad header {header[:4]}"
    if any(len(r) != len(header) for r in body):
        return "ragged rows"
    got = [(r[0], r[1]) for r in body]
    want = list(zip(expected.dataset, expected.clip_id))
    if got != want:
        return f"clip list differs ({len(got)} rows, {len(want)} expected)"
    for r in body:
        vals = r[4:]
        if r[2] == "1":
            try:
                v = np.array([float(x) if x != "" else np.nan for x in vals])
            except ValueError:
                return f"non-numeric feature in {r[1]}"
            if np.isinf(v).any():
                return f"infinite feature in {r[1]}"
        elif r[2] == "0":
            if any(x != "" for x in vals):
                return f"invalid row with values: {r[1]}"
        else:
            return f"bad valid flag {r[2]!r}"
    return "ok"


def main(argv) -> int:
    folds = pd.read_csv("manifests/pr_folds.csv")
    bad_total = 0
    for pipe in (argv[1:] or list(NSHARDS)):
        n = NSHARDS[pipe]
        status, dims = {}, set()
        for k in range(n):
            path = f"results/pr_feat_{pipe}/sh_{k:04d}.csv"
            if not os.path.exists(path):
                status[k] = "missing"
                continue
            status[k] = check_shard(path, folds.iloc[k::n])
            if status[k] == "ok":
                dims.add(len(next(csv.reader(open(path)))) - 4)
        ok = [k for k, s in status.items() if s == "ok"]
        bad = {k: s for k, s in status.items() if s != "ok"}
        bad_total += sum(s != "missing" for s in bad.values())
        print(f"{pipe}: ok={len(ok)}/{n} dims={sorted(dims)} " +
              (" ".join(f"[{k}: {s}]" for k, s in sorted(bad.items())) if bad else ""))
        if bad:
            print(f"RERUN pipe={pipe} array={','.join(str(k) for k in sorted(bad))}")
    return 1 if bad_total else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
