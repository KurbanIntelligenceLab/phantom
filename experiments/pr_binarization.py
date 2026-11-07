#!/usr/bin/env python3
"""Experiment harness, validation L2b: the binarization test (Zimmermann et al., NeurIPS 2022).

An attack that reports "no evasion" is only informative if it would have found one that exists.
For one pipeline (env PIPE), the first N_CLIPS attack-set clips of every dataset and fold in FOLDS
(env, default all five), and each budget in EPS_LEVELS: draw a feasible point
x' = realize(x0 + eps r) (r Rademacher; ||x' - x0||_inf = eps) and replace the detector's readout by
the binary one through the midpoint of the two realized feature vectors,
    s(f) = u . (f - (f0 + f') / 2),  u = 2 (f0 - f') / ||f0 - f'||^2,
so that x0 scores +1 (flagged) and x' scores -1 (evades), tau = 0; missing features take the
detector readout's medians. Every attack family is then run once at that budget against the
binarized detector: a sound attack evades it (an evasion provably exists). One CSV row per
(clip, eps, family) to $OUT; task k handles clips [k * CHUNK, (k + 1) * CHUNK). First-order families use
the pipeline's gradient by kind (exact, identity, S3); env PROXY overrides it (sflow: STREAM-MV's RAFT proxy).
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

from phantom import clips, pipelines
from phantom.attacks import FAMILIES, Target, project
from phantom.io import private_tmp
from phantom.readout import Readout, load_readout
from phantom.surrogates import attach_s3, attach_stream_flow

VERSION = "1.1"   # 1.1: env PROXY overrides the proxy (STREAM-MV: sflow, the RAFT proxy)
EPS_LEVELS = (2, 8)
DEFAULT = {"differentiable": ("pgd", "apgd", "square", "simba", "nes"),
           "near_identity": ("pgd", "apgd", "square", "simba", "nes"),
           "domain_changing": ("pgd", "apgd", "square", "simba", "nes")}
COLUMNS = ["dataset", "fold", "clip_id", "pipe", "eps_levels", "family", "proxy", "success", "queries",
           "feature_gap"]


def seed_for(*parts) -> int:
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def binarized(f0: np.ndarray, f1: np.ndarray, median: np.ndarray) -> Readout:
    a, b = np.where(np.isnan(f0), median, f0), np.where(np.isnan(f1), median, f1)
    d = a - b
    u = 2 * d / float(d @ d)
    return Readout(median=np.asarray(median, float), w=u, b=float(-u @ ((a + b) / 2)))


def main() -> int:
    import torch
    name, out = os.environ["PIPE"], os.environ["OUT"]
    task, chunk = int(os.environ.get("TASK_ID", "0")), int(os.environ.get("CHUNK", "4"))
    n = int(os.environ.get("N_CLIPS", "4"))
    folds = [int(f) for f in os.environ.get("FOLDS", "0,1,2,3,4").split(",")]
    workers = int(os.environ.get("WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    pipe = pipelines.get(name)
    attacks = tuple(os.environ["ATTACKS"].split(",")) if os.environ.get("ATTACKS") else DEFAULT[pipe.kind]
    proxy = os.environ.get("PROXY") or {"differentiable": "exact", "near_identity": "bpda_identity",
                                        "domain_changing": "s3"}[pipe.kind]
    attach = {"s3": attach_s3, "sflow": attach_stream_flow}.get(proxy)
    with open(f"results/pr_readouts_{name}/sh_0000.json") as f:
        doc = json.load(f)
    items = [(ds, fold, cid, doc["datasets"][ds]["folds"][str(fold)]) for ds in sorted(doc["datasets"])
             for fold in folds for cid in doc["datasets"][ds]["folds"][str(fold)]["attack_set"][:n]]
    items = items[task * chunk:(task + 1) * chunk]
    meta = pd.read_csv("manifests/pr_folds.csv").set_index(["dataset", "clip_id"])
    print(f"EXP=pr_binarization version={VERSION} pipe={name} proxy={proxy} task={task} clips={len(items)} "
          f"eps_levels={list(EPS_LEVELS)} attacks={','.join(attacks)}", flush=True)
    rows = []
    for i, (ds, fold, cid, r) in enumerate(items):
        if hasattr(pipe, "use"):
            pipe.use(ds, fold)
        ro = load_readout(r["readout"])
        median = np.concatenate([p.median for p in ro.parts]) if hasattr(ro, "parts") else ro.median
        x0_u8 = clips.load_clip(meta.loc[(ds, cid)].path)
        f0 = pipe.realized(x0_u8)
        if f0 is None:
            continue
        if attach is not None:
            attach(pipe, x0_u8)
        x0 = clips.to_tensor(x0_u8).to(pipe.device)
        for lv in EPS_LEVELS:
            eps = lv / 255
            gen = torch.Generator().manual_seed(seed_for(ds, cid, lv))
            x1 = project(x0 + eps * (torch.randint(0, 2, tuple(x0.shape), generator=gen).to(x0) * 2 - 1), x0, eps)
            f1 = pipe.realized(clips.realize(x1))
            if f1 is None or np.allclose(np.nan_to_num(f0), np.nan_to_num(f1)):
                continue
            if len(median) != len(f0):
                raise AssertionError(f"readout medians ({len(median)}) do not match the features ({len(f0)})")
            readout = binarized(f0, f1, median)
            for family in attacks:
                target = Target(pipe, readout, 0.0, x0_u8, workers=workers)
                try:
                    res = FAMILIES[family](target, eps, rng=np.random.default_rng(seed_for(ds, cid, lv, family)))
                    ok = bool(res.evaded) and target.verify(res.x)[0] < 0
                finally:
                    target.close()
                rows.append({"dataset": ds, "fold": fold, "clip_id": cid, "pipe": name, "eps_levels": lv,
                             "family": family, "proxy": proxy if family in ("pgd", "apgd") else "",
                             "success": int(ok), "queries": res.queries,
                             "feature_gap": float(np.linalg.norm(np.nan_to_num(f0 - f1)))})
                print(f"RESULT pipe={name} clip={cid} eps={lv} family={family} success={int(ok)} "
                      f"queries={res.queries}", flush=True)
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
