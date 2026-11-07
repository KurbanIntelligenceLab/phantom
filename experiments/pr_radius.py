#!/usr/bin/env python3
"""Experiment harness, X8: the invariance radius of the canonical codec stage.

For a clip x and a direction v (max |v| = 1), r(x, v) is the smallest l_inf step t such that the
realized clip realize(x + t v) gets a different canonical motion field than x; found by bisection
on t in (0, 8/255] to TOL. The 8-bit rounding alone gives r >= 1/510 for sign directions; the
question is whether the codec adds any invariance beyond it.

Clips: the first N_CLIPS (env, default 20) clips of every dataset and fold in
manifests/pr_folds.csv (real and generated; 200 clips) among those Codec-MV can featurize
(pr_feat_codec_mv valid: at least 7 frames with motion), task k taking [k * CHUNK, (k + 1) * CHUNK).
The proxy direction is skipped for a clip whose surrogate gives no gradient. Directions at the canonical
recipe: proxy (sign of the S3 surrogate's gradient of the fold-0 Codec-MV score), dense sign
(Rademacher), coherent (+1 everywhere), gaussian (normalized to max |v| = 1). Encoder sweep for the
dense-sign direction: CRF {18, 23, 28, 33, 38} x motion-search range {16, 32} x preset
{ultrafast, medium, veryslow}. Every setting first passes the determinism gate (two encodes give
the same motion field). One CSV row per (clip, setting, direction) to $OUT.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

from phantom import clips, codec, pipelines
from phantom.attacks import Target
from phantom.io import private_tmp
from phantom.readout import load_readout
from phantom.surrogates import attach_s3

VERSION = "1.0"
TOL = 1e-5
T_MAX = 8 / 255
CANONICAL = {"crf": 23, "merange": 16, "preset": "medium"}
SWEEP = [{"crf": c, "merange": m, "preset": p} for c, m, p in
         itertools.product((18, 23, 28, 33, 38), (16, 32), ("ultrafast", "medium", "veryslow"))]
COLUMNS = ["dataset", "fold", "clip_id", "label", "generator", "crf", "merange", "preset", "direction",
           "deterministic", "r", "r_times_510", "encodes"]


def seed_for(*parts) -> int:
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def field(u8, setting):
    return codec.motion_field(u8, crf=setting["crf"], preset=setting["preset"], merange=setting["merange"])


def radius(x0, v, mv0, setting) -> tuple:
    """Bisection for the smallest step that changes the motion field; (r, encodes); r = inf if
    even T_MAX leaves it unchanged."""
    changed = lambda t: not np.array_equal(field(clips.realize((x0 + t * v).clamp(0, 1)), setting), mv0)
    if not changed(T_MAX):
        return float("inf"), 1
    lo, hi, n = 0.0, T_MAX, 1
    while hi - lo > TOL:
        mid = (lo + hi) / 2
        n += 1
        if changed(mid):
            hi = mid
        else:
            lo = mid
    return hi, n


def directions(x0_u8, x0, ds, readout, tau, rng):
    import torch
    gen = torch.Generator().manual_seed(int(rng.integers(2**31)))
    dense = torch.randint(0, 2, tuple(x0.shape), generator=gen).to(x0) * 2 - 1
    gauss = torch.randn(tuple(x0.shape), generator=gen).to(x0)
    pipe = pipelines.get("codec_mv", device="cpu")
    attach_s3(pipe, x0_u8)
    target = Target(pipe, readout, tau, x0_u8)
    out = {"dense_sign": dense, "coherent": torch.ones_like(x0), "gaussian": gauss / gauss.abs().max()}
    try:
        g = target.grad(target.x0)
        if float(g.abs().max()) > 0:
            out = {"proxy": g.sign().to(x0), **out}
    except RuntimeError:                       # the surrogate has no motion to differentiate
        pass
    return out


def main() -> int:
    out = os.environ["OUT"]
    task, chunk = int(os.environ.get("TASK_ID", "0")), int(os.environ.get("CHUNK", "5"))
    n_clips = int(os.environ.get("N_CLIPS", "20"))
    folds = pd.read_csv("manifests/pr_folds.csv")
    valid = pd.concat([pd.read_csv(f, usecols=["dataset", "clip_id", "valid"])
                       for f in sorted(glob.glob("results/pr_feat_codec_mv/sh_*.csv"))])
    folds = folds.merge(valid[valid.valid == 1][["dataset", "clip_id"]], on=["dataset", "clip_id"])
    items = pd.concat([g.head(n_clips) for _, g in folds.groupby(["dataset", "fold"], sort=True)])
    items = items.iloc[task * chunk:(task + 1) * chunk]
    with open("results/pr_readouts_codec_mv/sh_0000.json") as f:
        doc = json.load(f)
    print(f"EXP=pr_radius version={VERSION} task={task} clips={len(items)} tol={TOL} "
          f"t_max_levels={T_MAX * 255:.0f} settings={len(SWEEP)} canonical={CANONICAL}", flush=True)
    rows = []
    for i, row in enumerate(items.itertuples(index=False)):
        r = doc["datasets"][row.dataset]["folds"][str(row.fold)]
        readout, tau = load_readout(r["readout"]), float(r["tau"])
        x0_u8 = clips.load_clip(row.path)
        x0 = clips.to_tensor(x0_u8)
        rng = np.random.default_rng(seed_for(row.dataset, row.clip_id))
        dirs = directions(x0_u8, x0, row.dataset, readout, tau, rng)
        for setting in [CANONICAL] + [s for s in SWEEP if s != CANONICAL]:
            mv0 = field(x0_u8, setting)
            deterministic = bool(np.array_equal(field(x0_u8, setting), mv0))
            names = list(dirs) if setting == CANONICAL else ["dense_sign"]
            for name in names:
                rad, n = radius(x0, dirs[name], mv0, setting) if deterministic else (float("nan"), 0)
                rows.append({"dataset": row.dataset, "fold": int(row.fold), "clip_id": row.clip_id, "label": row.label,
                             "generator": row.generator, **setting, "direction": name,
                             "deterministic": int(deterministic), "r": rad, "r_times_510": rad * 510,
                             "encodes": n + 2})
                print(f"RESULT clip={row.clip_id} crf={setting['crf']} merange={setting['merange']} "
                      f"preset={setting['preset']} direction={name} deterministic={int(deterministic)} "
                      f"r_times_510={rad * 510:.4f}", flush=True)
        print(f"progress {i + 1}/{len(items)} clips", flush=True)
    tmp = private_tmp(out)
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows or [{"dataset": "", "clip_id": "empty"}])
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
