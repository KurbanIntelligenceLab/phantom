#!/usr/bin/env python3
"""Experiment harness, Fig. 2 (bottom) on real data: 2-D slices of the realized score around a flagged clip.

Task k -> pipeline PIPES[k // len(QUANTS)] and quantile QUANTS[k % len(QUANTS)]. The clip is fixed by
rule, not by look: among the first 40 attack-set clips of GVB fold 0, the one at that quantile of the
margin f(x) - tau (0.5 is shown in the paper, the others in the supplement). Directions: u = -sign of
the attacker's gradient (exact for CLIP-LP, the S3 proxy for the motion-field pipelines), so that the
first-order step is (a, b) = (1, 0); v = random signs. Every grid point x0 + eps (a u + b v), a, b in
[-1.5, 1.5] (GRID points per axis, eps = EPS gray levels), is realized to 8 bits and scored through
the full pipeline. The l_inf budget section is the diamond |a| + |b| <= 1. One CSV row per grid point
(pipe, quantile, clip, a, b, score, tau, clean score) to $OUT.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from phantom import clips
from phantom import pipelines
from phantom.attacks import Target
from phantom.io import private_tmp
from phantom.readout import load_readout
from phantom.surrogates import attach_s3, attach_stream_flow

VERSION = "1.2"   # 1.1: LS_TASK runs one (pipeline, quantile); SKIP_CLIPS gives a withheld clip's place to the next
                  # 1.2: CLIP (+ PIPES_EXPLICIT) slices a named clip; STREAM-MV takes its RAFT proxy (Fig. 1 row 2)
PIPES = ("clip_lp", "codec_mv", "mv_cnn")
QUANTS = (0.5, 0.1, 0.3, 0.7, 0.9)
COLUMNS = ["pipe", "quantile", "dataset", "fold", "clip_id", "a", "b", "score", "tau", "clean_score", "eps_levels"]


def seed_for(*parts) -> int:
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def main() -> int:
    import torch
    out, task = os.environ["OUT"], int(os.environ.get("TASK_ID", "0"))
    grid, eps_levels = int(os.environ.get("GRID", "41")), float(os.environ.get("EPS", "2"))
    workers = int(os.environ.get("WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    task = int(os.environ.get("LS_TASK", task))                 # one (pipeline, quantile) as a single job
    explicit = os.environ.get("CLIP", "")                         # 1.2: a named clip, one task per pipeline
    if explicit:
        name, q = os.environ["PIPES_EXPLICIT"].split(",")[task], -1.0
    else:
        name, q = PIPES[task // len(QUANTS)], QUANTS[task % len(QUANTS)]
    skip = [c for c in os.environ.get("SKIP_CLIPS", "").split(",") if c]
    ds, fold = "gvb", 0
    pipe = pipelines.get(name)
    with open(f"results/pr_readouts_{name}/sh_0000.json") as f:
        r = json.load(f)["datasets"][ds]["folds"][str(fold)]
    ids, scores, tau = r["attack_set"][:40], np.asarray(r["attack_scores"][:40], float), float(r["tau"])
    order = np.argsort(scores - tau)
    if explicit:
        cid, pos = explicit, -1
    else:
        pos = int(round(q * (len(ids) - 1)))
        while ids[int(order[pos])] in skip:                      # a withheld clip (not reproduced in the paper)
            pos += 1                                            # gives way to the next clip in margin order
        cid = ids[int(order[pos])]
    print(f"EXP=pr_landscape version={VERSION} pipe={name} quantile={q} clip={cid} rank={pos} "
          f"skipped={'+'.join(skip) or 'none'} grid={grid} "
          f"eps_levels={eps_levels} workers={workers}", flush=True)
    if hasattr(pipe, "use"):
        pipe.use(ds, fold)
    meta = pd.read_csv("manifests/pr_folds.csv").set_index(["dataset", "clip_id"])
    x0_u8 = clips.load_clip(meta.loc[(ds, cid)].path)
    if pipe.kind == "domain_changing":
        (attach_stream_flow if name == "stream_mv" else attach_s3)(pipe, x0_u8)
    readout = load_readout(r["readout"])
    target = Target(pipe, readout, tau, x0_u8)
    x0 = target.x0
    u = -target.grad(x0).sign().to(x0)
    gen = torch.Generator().manual_seed(seed_for(name, cid))
    v = (torch.randint(0, 2, tuple(x0.shape), generator=gen) * 2 - 1).to(x0)
    eps = eps_levels / 255
    pool = ThreadPoolExecutor(workers)

    def realized(xs):
        prepared = list(pool.map(pipe.prepare, [clips.realize(x) for x in xs]))
        res = []
        for p in prepared:
            feats = pipe.from_prepared(p)
            res.append(float(readout.score(feats)[0]) if feats is not None else math.inf)
        return res

    s0 = realized([x0])[0]
    axis = np.linspace(-1.5, 1.5, grid)
    pts = [(a, b) for b in axis for a in axis]
    rows = []
    for j in range(0, len(pts), 32):                        # stream: 32 realized clips in memory at a time
        chunk = pts[j:j + 32]
        vals = realized([(x0 + eps * (a * u + b * v)).clamp(0, 1) for a, b in chunk])
        rows += [{"pipe": name, "quantile": q, "dataset": ds, "fold": fold, "clip_id": cid, "a": round(a, 4),
                  "b": round(b, 4), "score": s, "tau": tau, "clean_score": s0, "eps_levels": eps_levels}
                 for (a, b), s in zip(chunk, vals)]
        if (j // 32) % 10 == 0:
            print(f"progress {min(j + 32, len(pts))}/{len(pts)}", flush=True)
    pool.shutdown()
    target.close()
    sc = np.array([row["score"] for row in rows])
    inside = np.array([abs(row["a"]) + abs(row["b"]) <= 1 + 1e-9 for row in rows])
    step = min(rows, key=lambda row: (row["a"] - 1) ** 2 + row["b"] ** 2)
    print(f"RESULT exp=pr_landscape pipe={name} quantile={q} clip={cid} margin={s0 - tau:.4g} "
          f"evading_share_in_budget={np.mean(sc[inside] < tau):.3f} distinct_scores={len(np.unique(sc))} "
          f"first_order_step_evades={int(step['score'] < tau)}", flush=True)
    tmp = private_tmp(out)
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
