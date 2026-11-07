#!/usr/bin/env python3
"""Stage 2 for MV-MobileNet (our re-implementation of Groenquist et al.; phantom.mvmobile): train one model per
dataset and fold, score that fold's clips (review R1, 2026-10-11).

Task k (0-9) takes dataset sorted(datasets)[k // 5] and fold k % 5. Clips: those Codec-MV can featurize (valid in
results/pr_feat_codec_mv, the population MV-CNN uses) whose field $DATA_DIR/phantom/mvsrc/<dataset>/<clip>.npz
(experiments/mv_fields.py) exists. Standardization statistics come from the training folds only. Saves
$DATA_DIR/phantom/mvmobile/<dataset>/fold<k>.pt and fold<k>.json (stats, training log) and writes the feature rows of
the fold's clips (dataset, clip_id, valid, error, mv_mobile_0 = clip logit), the schema of pr_features.py, to $OUT,
so pr_readouts.py runs unchanged with PIPE=mv_mobile.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from phantom import config, mvmobile
from phantom.io import job_dir, model_tag, private_tmp

VERSION = "1.0"
# The attacker's replica (USENIX plan E1, 2026-11-03): env SEED_OFFSET shifts every seed and env MODEL_TAG names the
# weights fold<k><tag>.pt, so a replica trains on the same folds with other seeds next to the detector itself.
SEED_OFFSET = int(os.environ.get("SEED_OFFSET", "0"))


def load(ds: str, clip_id: str):
    path = os.path.join(config.data_dir(), "phantom", "mvsrc", ds, f"{clip_id}.npz")
    try:
        with np.load(path) as z:
            dx, dy, src = z["dx"], z["dy"], z["src"]
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e)[:80]}"
    if dx.shape != (config.T, config.GRID, config.GRID) or dy.shape != dx.shape or src.shape != dx.shape:
        return None, f"bad shape {dx.shape}"
    return (dx, dy, src), ""


def main() -> int:
    import torch
    out = os.environ["OUT"]
    task = int(os.environ.get("TASK_ID", "0"))
    epochs = int(os.environ.get("EPOCHS", "8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    folds = pd.read_csv("manifests/pr_folds.csv")
    ds = sorted(folds.dataset.unique())[task // config.N_FOLDS]
    k = task % config.N_FOLDS
    feat = pd.concat([pd.read_csv(f, usecols=["dataset", "clip_id", "valid"])
                      for f in sorted(glob.glob(os.path.join(job_dir("pr_feat_codec_mv"), "sh_*.csv")))])
    ok_codec = set(feat[(feat.valid == 1) & (feat.dataset == ds)].clip_id)
    d = folds[folds.dataset == ds].reset_index(drop=True)
    print(f"EXP=mvmobile_train version={VERSION} dataset={ds} fold={k} clips={len(d)} epochs={epochs} device={device}",
          flush=True)
    t0 = time.time()
    fields, errors = [None] * len(d), [""] * len(d)
    for i, r in enumerate(d.itertuples(index=False)):
        if r.clip_id not in ok_codec:
            errors[i] = "not valid for Codec-MV"
            continue
        fields[i], errors[i] = load(ds, r.clip_id)
    valid = np.array([f is not None for f in fields])
    tr = valid & (d.fold != k).to_numpy()
    te = valid & (d.fold == k).to_numpy()
    print(f"loaded valid={int(valid.sum())} train={int(tr.sum())} test={int(te.sum())} elapsed_s={time.time() - t0:.0f}",
          flush=True)
    vx = np.concatenate([fields[i][0][fields[i][2] != 0] for i in np.flatnonzero(tr)]).astype(np.float64)
    vy = np.concatenate([fields[i][1][fields[i][2] != 0] for i in np.flatnonzero(tr)]).astype(np.float64)
    stats = (float(vx.mean()), float(vx.std() + 1e-6), float(vy.mean()), float(vy.std() + 1e-6))   # training folds only
    ch = np.zeros((len(d), config.T, 6, config.GRID, config.GRID), dtype=np.float16)
    for i in np.flatnonzero(valid):
        dx, dy, src = fields[i]
        ch[i] = mvmobile.channels(dx, dy, src < 0, src > 0, stats).numpy().astype(np.float16)
    y = d.label.to_numpy()
    model, log = mvmobile.train(ch[tr], y[tr], epochs=epochs, seed=k + SEED_OFFSET, device=device)
    logits = np.full(len(d), np.nan)
    idx = np.flatnonzero(te)
    with torch.no_grad():
        for j in range(0, len(idx), 64):
            b = idx[j:j + 64]
            logits[b] = mvmobile.clip_logit(model, torch.from_numpy(ch[b].astype(np.float32)).to(device)).cpu().numpy()
    md = os.path.join(config.data_dir(), "phantom", "mvmobile", ds)
    os.makedirs(md, exist_ok=True)
    tmp = private_tmp(os.path.join(md, f"fold{k}{model_tag()}.pt"))
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, os.path.join(md, f"fold{k}{model_tag()}.pt"))
    with open(os.path.join(md, f"fold{k}{model_tag()}.json"), "w") as f:
        json.dump({"version": VERSION, "stats": list(stats), "n_train": int(tr.sum()), **log}, f)
    print(f"RESULT exp=mvmobile_train dataset={ds} fold={k} n_train={int(tr.sum())} n_test={int(te.sum())} "
          f"best_val_auc={log['best_val_auc']:.4f} best_val_loss={log['best_val_loss']:.4f} best_epoch={log['best_epoch']} "
          f"seconds={time.time() - t0:.0f}", flush=True)
    rows = d[(d.fold == k)]
    tmp = private_tmp(out)
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "clip_id", "valid", "error", "mv_mobile_0"])
        for i in rows.index:
            ok = bool(te[i])
            w.writerow([ds, d.clip_id[i], int(ok), "" if ok else errors[i], f"{logits[i]:.8g}" if ok else ""])
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
