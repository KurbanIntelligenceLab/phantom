#!/usr/bin/env python3
"""Experiment harness, X10 (negative control): a genuine motion change moves the detector, visibly.

For one pipeline (env PIPE), each dataset and each fold in FOLDS (env, default all five; the folds
are the seeds), two clip sets: the first N_CLIPS clips of the fold's attack set (flagged; evasion
rate) and a random sample of N_CLIPS real and N_CLIPS generated clips of the fold (AUC under drift). Each clip is panned coherently: frame k is shifted horizontally by
k * d pixels (bilinear, border replicated), d in DRIFTS (0 = clean), then realized and scored.
One CSV row per (clip, d): score, tau, evaded, and the perceptual cost against the clean clip
(LPIPS, PSNR). Task k handles items [k * CHUNK, (k + 1) * CHUNK).
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np
import pandas as pd

from phantom import clips, perceptual, pipelines
from phantom.io import private_tmp
from phantom.readout import load_readout

VERSION = "1.0"
DRIFTS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)
COLUMNS = ["dataset", "fold", "clip_id", "label", "generator", "set", "drift_px", "score", "tau", "evaded",
           "lpips", "psnr"]


def pan(u8: np.ndarray, d: float) -> np.ndarray:
    """Shift frame k right by k * d pixels (bilinear, border replicated); uint8 in and out."""
    import torch
    import torch.nn.functional as F
    if d == 0:
        return u8
    x = clips.to_tensor(u8)                                              # [T, 3, H, W]
    t, _, h, w = x.shape
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    grids = []
    for k in range(t):
        shift = 2 * k * d / (w - 1)                                      # pixels -> normalized
        grids.append(torch.stack([xs - shift, ys], dim=-1))
    out = F.grid_sample(x, torch.stack(grids), mode="bilinear", padding_mode="border", align_corners=True)
    return clips.realize(out)


def work_list(pipe_name: str, n: int, fold_ids) -> list:
    with open(f"results/pr_readouts_{pipe_name}/sh_0000.json") as f:
        doc = json.load(f)
    folds = pd.read_csv("manifests/pr_folds.csv")
    items = []
    for ds in sorted(doc["datasets"]):
        for fold in fold_ids:
            r = doc["datasets"][ds]["folds"][str(fold)]
            items += [(ds, fold, cid, "attack", r) for cid in r["attack_set"][:n]]
            ff = folds[(folds.dataset == ds) & (folds.fold == fold)]
            for label in (0, 1):
                sample = ff[ff.label == label].sample(n=min(n, int((ff.label == label).sum())), random_state=fold)
                items += [(ds, fold, cid, "auc", r) for cid in sample.clip_id]
    return items


def main() -> int:
    name, out = os.environ["PIPE"], os.environ["OUT"]
    task, chunk = int(os.environ.get("TASK_ID", "0")), int(os.environ.get("CHUNK", "20"))
    n = int(os.environ.get("N_CLIPS", "20"))
    folds = [int(f) for f in os.environ.get("FOLDS", "0,1,2,3,4").split(",")]
    pipe = pipelines.get(name)
    dev = str(pipe.device)
    items = work_list(name, n, folds)[task * chunk:(task + 1) * chunk]
    meta = pd.read_csv("manifests/pr_folds.csv").set_index(["dataset", "clip_id"])
    print(f"EXP=pr_drift version={VERSION} pipe={name} task={task} clips={len(items)} "
          f"drifts={list(DRIFTS)}", flush=True)
    rows = []
    for i, (ds, fold, cid, which, r) in enumerate(items):
        readout, tau = load_readout(r["readout"]), float(r["tau"])
        if hasattr(pipe, "use"):
            pipe.use(ds, fold)
        row = meta.loc[(ds, cid)]
        u8 = clips.load_clip(row.path)
        for d in DRIFTS:
            moved = pan(u8, d)
            f = pipe.realized(moved)
            score = float(readout.score(f)[0]) if f is not None else float("inf")
            cost = {"lpips": 0.0, "psnr": float("inf")} if d == 0 else \
                {"lpips": perceptual.lpips_video(moved, u8, dev), "psnr": perceptual.psnr(moved, u8)}
            rows.append({"dataset": ds, "fold": fold, "clip_id": cid, "label": int(row.label), "generator": row.generator,
                         "set": which, "drift_px": d, "score": score, "tau": tau,
                         "evaded": int(score < tau), **cost})
        print(f"progress {i + 1}/{len(items)} clips", flush=True)
    tmp = private_tmp(out)
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows or [{"dataset": "", "clip_id": "empty"}])
    os.replace(tmp, out)
    print(f"RESULT exp=pr_drift pipe={name} task={task} rows={len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
