#!/usr/bin/env python3
"""Experiment harness, stage 2 for MV-CNN: train one model per dataset and fold, score every clip.

Reads manifests/pr_folds.csv and the harness motion fields
$DATA_DIR/phantom/mv/<dataset>/<clip_id>.npz (int16 dx, dy [T, G, G], written by
pr_feat_codec_mv for its valid clips). A clip without a readable field of the right shape is
invalid (reported). For each dataset and fold k: train on the valid clips of the other folds,
score fold k's clips, and save the model to $DATA_DIR/phantom/mvcnn/<dataset>/fold<k>.pt.
Writes the stage-2 feature table to $OUT (dataset, clip_id, valid, error, mv_cnn_0 = logit), the
same schema as pr_features.py, so pr_readouts.py runs unchanged with PIPE=mv_cnn.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from phantom import config, mvcnn
from phantom.io import job_dir, model_tag, private_tmp

VERSION = "1.0"
# The attacker's replica (USENIX plan E1, 2026-11-03): env SEED_OFFSET shifts every seed and env MODEL_TAG names the
# weights fold<k><tag>.pt, so a replica trains on the same folds with other seeds next to the detector itself.
SEED_OFFSET = int(os.environ.get("SEED_OFFSET", "0"))
FOLDS = [int(f) for f in os.environ.get("FOLDS", ",".join(map(str, range(config.N_FOLDS)))).split(",")]


def load_field(ds: str, clip_id: str):
    path = os.path.join(config.data_dir(), "phantom", "mv", ds, f"{clip_id}.npz")
    try:
        with np.load(path) as z:
            dx, dy = z["dx"], z["dy"]
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e)[:80]}"
    if dx.shape != (config.T, config.GRID, config.GRID) or dy.shape != dx.shape:
        return None, f"bad shape {dx.shape}"
    return mvcnn.stack(dx, dy).numpy(), ""


def main() -> int:
    import torch
    out = os.environ["OUT"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    epochs = int(os.environ.get("EPOCHS", "30"))
    folds = pd.read_csv("manifests/pr_folds.csv")
    print(f"EXP=pr_mvcnn version={VERSION} clips={len(folds)} epochs={epochs} device={device} "
          f"T={config.T} grid={config.GRID}", flush=True)
    t0 = time.time()
    x = np.zeros((len(folds), 2 * config.T, config.GRID, config.GRID), dtype=np.float32)
    valid = np.zeros(len(folds), dtype=bool)
    errors = [""] * len(folds)
    for i, row in enumerate(folds.itertuples(index=False)):
        field, err = load_field(row.dataset, row.clip_id)
        if field is not None:
            x[i], valid[i] = field, True
        errors[i] = err
        if (i + 1) % 5000 == 0:
            print(f"progress loaded {i + 1}/{len(folds)} valid={int(valid[:i + 1].sum())} "
                  f"elapsed_s={time.time() - t0:.0f}", flush=True)
    print(f"loaded valid={int(valid.sum())} invalid={int((~valid).sum())}", flush=True)
    logits = np.full(len(folds), np.nan)
    labels = folds.label.to_numpy()
    for ds in sorted(folds.dataset.unique()):
        for k in FOLDS:
            tr = ((folds.dataset == ds) & (folds.fold != k)).to_numpy() & valid
            te = ((folds.dataset == ds) & (folds.fold == k)).to_numpy() & valid
            model, log = mvcnn.train(x[tr], labels[tr], epochs=epochs, seed=k + SEED_OFFSET, device=device)
            with torch.no_grad():
                xt = torch.from_numpy(x[te]).to(device)
                logits[te] = torch.cat([model(xt[j:j + 2048])[:, 0] for j in range(0, len(xt), 2048)]).cpu().numpy()
            d = os.path.join(config.data_dir(), "phantom", "mvcnn", ds)
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, f"fold{k}{model_tag()}.pt")
            tmp = private_tmp(path)
            torch.save(model.state_dict(), tmp)
            os.replace(tmp, path)
            with open(os.path.join(d, f"fold{k}{model_tag()}.json"), "w") as f:
                json.dump({"version": VERSION, "n_train": int(tr.sum()), **log}, f)
            print(f"RESULT exp=pr_mvcnn dataset={ds} fold={k} n_train={int(tr.sum())} "
                  f"n_test={int(te.sum())} best_val_auc={log['best_val_auc']:.4f} "
                  f"best_epoch={log['best_epoch']}", flush=True)
    tmp = private_tmp(out)
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "clip_id", "valid", "error", "mv_cnn_0"])
        for i, row in enumerate(folds.itertuples(index=False)):
            ok = bool(valid[i]) and np.isfinite(logits[i])
            w.writerow([row.dataset, row.clip_id, int(ok), errors[i], f"{logits[i]:.9g}" if ok else ""])
    os.replace(tmp, out)
    print(f"done elapsed_s={time.time() - t0:.0f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
