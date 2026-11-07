#!/usr/bin/env python3
"""Experiment harness, X7 data: every fold clip at 128 x 128, for training the learned surrogates S1/S2.

Task k of NSHARDS takes the rows [k::NSHARDS] of manifests/pr_folds.csv, loads each canonical
clip (T frames, 512^2) and area-downsamples it by 4 (one pixel per 4 x 4 block; 4 x 4 pixels per
16 x 16 macroblock). Writes one file per dataset, $DATA_DIR/phantom/cache128/sh_<k>_<dataset>.npz,
with frames uint8 [N, T, 128, 128, 3] and the dataset / clip_id of each row (per dataset, so a
training task reads only its own dataset: the shared file system is read once per need), and a CSV
index (dataset, clip_id, ok, error) to $OUT.
"""
from __future__ import annotations

import csv
import os
import sys

import cv2
import numpy as np
import pandas as pd

from phantom import clips, config
from phantom.io import private_tmp

VERSION = "1.0"
SIZE = 128


def main() -> int:
    out = os.environ["OUT"]
    task, nshards = int(os.environ["TASK_ID"]), int(os.environ["NSHARDS"])
    rows = pd.read_csv("manifests/pr_folds.csv").iloc[task::nshards]
    print(f"EXP=pr_cache version={VERSION} task={task}/{nshards} clips={len(rows)} size={SIZE}", flush=True)
    frames, keep, index = [], [], []
    for i, r in enumerate(rows.itertuples(index=False)):
        try:
            u8 = clips.load_clip(r.path)
            small = np.stack([cv2.resize(f, (SIZE, SIZE), interpolation=cv2.INTER_AREA) for f in u8])
            frames.append(small)
            keep.append((r.dataset, r.clip_id))
            index.append((r.dataset, r.clip_id, 1, ""))
        except Exception as e:
            index.append((r.dataset, r.clip_id, 0, f"{type(e).__name__}: {str(e)[:100]}"))
        if (i + 1) % 250 == 0:
            print(f"progress {i + 1}/{len(rows)}", flush=True)
    d = os.path.join(config.data_dir(), "phantom", "cache128")
    os.makedirs(d, exist_ok=True)
    for ds in sorted({k[0] for k in keep}):
        idx = [i for i, k in enumerate(keep) if k[0] == ds]
        path = os.path.join(d, f"sh_{task:04d}_{ds}.npz")
        tmp = private_tmp(path, ".npz")
        np.savez(tmp, frames=np.stack([frames[i] for i in idx]), dataset=np.array([ds] * len(idx)),
                 clip_id=np.array([keep[i][1] for i in idx]))
        os.replace(tmp, path)
    tmp = private_tmp(out)
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "clip_id", "ok", "error"])
        w.writerows(index)
    os.replace(tmp, out)
    print(f"RESULT exp=pr_cache task={task} clips={len(keep)} failed={len(index) - len(keep)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
