#!/usr/bin/env python3
"""Experiment harness, X6 (mechanism II, dispersion): how far random realizable perturbations move a
detector's score, and how often they flip a flagged clip.

For one pipeline (env PIPE) and the first N_CLIPS clips of the attack set of every dataset and fold
in FOLDS (env; default 0 for the fold-0 jobs, the *_f14 jobs add folds 1-4: the folds are the
seeds), task k handles clips
[k * CHUNK, (k + 1) * CHUNK) of that list (results/pr_readouts_<PIPE>/sh_0000.json, or the readouts
job named by env READOUTS, e.g. the adversarially tuned one of X11). Env CLIP_OFFSET skips the first clips of
each attack set and env DATASETS (comma list) keeps only those benchmarks.
Per clip and budget eps in EPS_LEVELS (gray levels), K random perturbations of two kinds are
realized and scored:
  dense  every pixel moved by +eps or -eps (Rademacher), clipped to [0, 1];
  patch  one Square-style patch (area 5% of a frame) of one random frame set to x0 +/- eps, with
         an independent sign per channel (a single Square query).
One CSV row per (clip, kind, eps): the score change Delta = f(x + delta) - f(x) (mean, sd, 5/50/95%
quantiles), the share of draws with Delta exactly 0, and the flip rate P[f(x + delta) < tau].
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys

import numpy as np
import pandas as pd

from phantom import clips, pipelines
from phantom.attacks import Target
from phantom.io import Resume, job_json
from phantom.readout import load_readout

VERSION = "1.3"
EPS_LEVELS = (1, 2, 4)
PATCH_AREA = 0.05
BATCH = 16
COLUMNS = ["status", "dataset", "fold", "clip_id", "generator", "pipe", "kind", "eps_levels", "k",
           "clean_score", "tau", "delta_mean", "delta_sd", "delta_q05", "delta_q50", "delta_q95",
           "frac_zero", "flip_rate"]


def seed_for(*parts) -> int:
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def draw(x0, kind: str, eps: float, n: int, gen):
    import torch
    t_len, ch, h, w = x0.shape
    if kind == "dense":
        signs = torch.randint(0, 2, (n,) + tuple(x0.shape), generator=gen).to(x0) * 2 - 1
        return [(x0 + eps * s).clamp(0, 1) for s in signs]
    side = max(1, int(round(math.sqrt(PATCH_AREA * h * w))))
    out = []
    for _ in range(n):
        t = int(torch.randint(t_len, (1,), generator=gen))
        r, c = (int(torch.randint(0, h - side + 1, (1,), generator=gen)),
                int(torch.randint(0, w - side + 1, (1,), generator=gen)))
        signs = (torch.randint(0, 2, (ch, 1, 1), generator=gen).to(x0) * 2 - 1)
        x = x0.clone()
        x[t, :, r:r + side, c:c + side] = (x0[t, :, r:r + side, c:c + side] + eps * signs).clamp(0, 1)
        out.append(x)
    return out


def main() -> int:
    import torch
    name, out = os.environ["PIPE"], os.environ["OUT"]
    task, chunk = int(os.environ.get("TASK_ID", "0")), int(os.environ.get("CHUNK", "10"))
    n_clips, k = int(os.environ.get("N_CLIPS", "100")), int(os.environ.get("K", "128"))
    off = int(os.environ.get("CLIP_OFFSET", "0"))          # skip the first CLIP_OFFSET attack-set clips
    folds = [int(f) for f in os.environ.get("FOLDS", "0").split(",")]
    workers = int(os.environ.get("WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    pipe = pipelines.get(name)
    with open(job_json(os.environ.get("READOUTS", f"pr_readouts_{name}"))) as f:   # results/, else shipped inputs/
        doc = json.load(f)
    keep = set(os.environ["DATASETS"].split(",")) if os.environ.get("DATASETS") else None   # benchmarks to measure
    items = [(ds, fold, cid, doc["datasets"][ds]["folds"][str(fold)]) for ds in sorted(doc["datasets"])
             if keep is None or ds in keep
             for fold in folds for cid in doc["datasets"][ds]["folds"][str(fold)]["attack_set"][off:off + n_clips]]
    items = items[task * chunk:(task + 1) * chunk]
    print(f"EXP=pr_dispersion version={VERSION} pipe={name} kind={pipe.kind} task={task} "
          f"clips={len(items)} offset={off} k={k} eps_levels={list(EPS_LEVELS)} patch_area={PATCH_AREA}", flush=True)
    meta = pd.read_csv("manifests/pr_folds.csv").set_index(["dataset", "clip_id"])
    sink = Resume(out, COLUMNS)                # a re-run resumes after the clips an earlier run finished
    for i, (ds, fold, cid, r) in enumerate(items):
        if sink.count(status="ok", dataset=ds, clip_id=cid) >= 2 * len(EPS_LEVELS):
            print(f"progress {i + 1}/{len(items)} clips (done earlier)", flush=True)
            continue
        readout, tau = load_readout(r["readout"]), float(r["tau"])
        if hasattr(pipe, "use"):
            pipe.use(ds, fold)
        row = meta.loc[(ds, cid)]
        x0_u8 = clips.load_clip(row.path)
        target = Target(pipe, readout, tau, x0_u8, workers=workers)
        try:
            clean = target.score(target.x0)
            for kind in ("dense", "patch"):
                for lv in EPS_LEVELS:
                    gen = torch.Generator(device="cpu").manual_seed(seed_for(ds, cid, kind, lv))
                    s = np.concatenate([target.scores(draw(target.x0, kind, lv / 255, min(BATCH, k - j), gen))
                                        for j in range(0, k, BATCH)])
                    d = s - clean
                    fin = d[np.isfinite(d)]
                    q = np.quantile(fin, [0.05, 0.5, 0.95]) if fin.size else [math.nan] * 3
                    res = {"status": "ok", "dataset": ds, "fold": fold, "clip_id": cid,
                           "generator": row.generator, "pipe": name, "kind": kind,
                           "eps_levels": lv, "k": k, "clean_score": clean, "tau": tau,
                           "delta_mean": float(fin.mean()) if fin.size else math.nan,
                           "delta_sd": float(fin.std()) if fin.size else math.nan,
                           "delta_q05": q[0], "delta_q50": q[1], "delta_q95": q[2],
                           "frac_zero": float((d == 0).mean()), "flip_rate": float((s < tau).mean())}
                    sink.write(res)
                    print(f"RESULT pipe={name} dataset={ds} clip={cid} kind={kind} eps={lv} "
                          f"flip_rate={res['flip_rate']:.3f} delta_sd={res['delta_sd']:.4g} "
                          f"frac_zero={res['frac_zero']:.3f}", flush=True)
        finally:
            target.close()
        print(f"progress {i + 1}/{len(items)} clips", flush=True)
    sink.finish(empty_row={"status": "empty", "pipe": name})
    return 0


if __name__ == "__main__":
    sys.exit(main())
