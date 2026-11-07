#!/usr/bin/env python3
"""Motion fields with reference directions for MV-MobileNet (review R1, 2026-10-11).

For every clip of manifests/pr_folds.csv (sorted by dataset and clip id; task k takes [k * CHUNK, (k + 1) * CHUNK)),
encode canonically, parse the 16 x 16 macroblock field and save $DATA_DIR/phantom/mvsrc/<dataset>/<clip_id>.npz with
dx, dy (int16, as phantom.temporalspec.displacements) and src (int8: -1 past reference, +1 future, 0 no vector).
One CSV row per clip to $OUT (dataset, clip_id, ok, error, n_past, n_future).
"""
from __future__ import annotations

import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from phantom import clips, codec, config, temporalspec
from phantom.io import private_tmp

VERSION = "1.0"


def one(row):
    try:
        mv = codec.motion_field(clips.load_clip(row.path))
        dx, dy = temporalspec.displacements(mv)
        src = np.sign(np.asarray(mv)[..., 0]).astype(np.int8)
        d = os.path.join(config.data_dir(), "phantom", "mvsrc", row.dataset)
        os.makedirs(d, exist_ok=True)
        tmp = private_tmp(os.path.join(d, row.clip_id), ".npz")
        np.savez_compressed(tmp, dx=dx.astype(np.int16), dy=dy.astype(np.int16), src=src)
        os.replace(tmp, os.path.join(d, f"{row.clip_id}.npz"))
        return {"dataset": row.dataset, "clip_id": row.clip_id, "ok": 1, "error": "",
                "n_past": int((src < 0).sum()), "n_future": int((src > 0).sum())}
    except Exception as e:                                   # reported per clip, never fatal
        return {"dataset": row.dataset, "clip_id": row.clip_id, "ok": 0, "error": f"{type(e).__name__}: {str(e)[:80]}",
                "n_past": "", "n_future": ""}


def main() -> int:
    out = os.environ["OUT"]
    task, chunk = int(os.environ.get("TASK_ID", "0")), int(os.environ.get("CHUNK", "200"))
    workers = int(os.environ.get("WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    folds = pd.read_csv("manifests/pr_folds.csv").sort_values(["dataset", "clip_id"])
    items = list(folds.iloc[task * chunk:(task + 1) * chunk].itertuples(index=False))
    print(f"EXP=mv_fields version={VERSION} task={task} clips={len(items)} workers={workers}", flush=True)
    t0 = time.time()
    tmp = private_tmp(out)
    with open(tmp, "w", newline="") as f, ThreadPoolExecutor(workers) as pool:
        w = csv.DictWriter(f, fieldnames=["dataset", "clip_id", "ok", "error", "n_past", "n_future"])
        w.writeheader()
        for i, r in enumerate(pool.map(one, items)):
            w.writerow(r)
            if (i + 1) % 50 == 0:
                print(f"progress {i + 1}/{len(items)} elapsed_s={time.time() - t0:.0f}", flush=True)
    os.replace(tmp, out)
    print(f"RESULT exp=mv_fields task={task} clips={len(items)} seconds={time.time() - t0:.0f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
