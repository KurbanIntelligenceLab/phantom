#!/usr/bin/env python3
"""Experiment harness, STREAM stage 1: the bitstream representations of every clip (phantom.stream).

The work list is manifests/pr_folds.csv ordered by (dataset, fold, clip_id) and cut into chunks
of CHUNK (env, default 250) clips that never straddle a (dataset, fold); task k handles chunk k.
Each clip is loaded canonically (clips.load_clip), encoded as STREAM's MPEG-4 Part 2 bitstream, and
its representations at every frame STREAM's sampling can visit (stream.needed_frames(T)) are kept
at the loader's 256 x 256: the GOP's I-frame (RGB), the residuals (BGR) and the accumulated
motion vectors, all uint8 exactly as the release's dataset hands them to its transforms. Writes
$DATA_DIR/phantom/stream/rep/<dataset>_f<fold>_<j>.npz and one CSV row per clip to $OUT.
"""
from __future__ import annotations

import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from phantom import clips, config, stream
from phantom.io import private_tmp

VERSION = "1.0"
COLUMNS = ["dataset", "fold", "clip_id", "label", "valid", "error", "pack", "index"]


def chunks(chunk: int) -> list:
    """[(dataset, fold, j, rows)] in task order."""
    folds = pd.read_csv("manifests/pr_folds.csv").sort_values(["dataset", "fold", "clip_id"])
    out = []
    for (ds, fold), g in folds.groupby(["dataset", "fold"], sort=True):
        for j, lo in enumerate(range(0, len(g), chunk)):
            out.append((ds, int(fold), j, g.iloc[lo:lo + chunk]))
    return out


def one(row, frames):
    try:
        rep = stream.realize(clips.load_clip(row.path), frames)
        return rep, ""
    except Exception as e:                                       # reported per clip, never silent
        return None, f"{type(e).__name__}: {str(e)[:120]}"


def main() -> int:
    out, task = os.environ["OUT"], int(os.environ.get("TASK_ID", "0"))
    chunk = int(os.environ.get("CHUNK", "250"))
    workers = int(os.environ.get("WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    work = chunks(chunk)
    frames = stream.needed_frames(config.T)
    if max(frames) >= stream.GOP:
        raise RuntimeError("packs store one I-frame per clip; T must fit one GOP")
    print(f"EXP=pr_stream_rep version={VERSION} task={task} n_tasks={len(work)} chunk={chunk} "
          f"frames={frames} size={stream.SCALE} workers={workers}", flush=True)
    if task >= len(work):
        raise SystemExit(f"task {task} past the {len(work)} chunks")
    ds, fold, j, rows = work[task]
    name = f"{ds}_f{fold}_{j}"
    t0 = time.time()
    reps, records = [], []
    with ThreadPoolExecutor(workers) as pool:
        for i, (row, (rep, err)) in enumerate(zip(rows.itertuples(index=False),
                                                   pool.map(lambda r: one(r, frames), rows.itertuples(index=False)))):
            records.append({"dataset": ds, "fold": fold, "clip_id": row.clip_id, "label": int(row.label),
                            "valid": int(rep is not None), "error": err, "pack": name,
                            "index": len(reps) if rep is not None else ""})
            if rep is not None:
                reps.append(rep)
            if (i + 1) % 50 == 0:
                print(f"progress {i + 1}/{len(rows)} valid={len(reps)} elapsed_s={time.time() - t0:.0f}", flush=True)
    d = os.path.join(config.data_dir(), "phantom", "stream", "rep")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{name}.npz")
    tmp = private_tmp(path, ".npz")
    ok = [r for r in records if r["valid"]]
    np.savez_compressed(tmp, clip_id=np.array([r["clip_id"] for r in ok], str),
                        label=np.array([r["label"] for r in ok], np.int8), frames=np.array(frames, np.int16),
                        iframe=np.stack([r["iframe"][0] for r in reps]) if reps else np.zeros((0,), np.uint8),
                        residual=np.stack([r["residual"] for r in reps]) if reps else np.zeros((0,), np.uint8),
                        mv=np.stack([r["mv"] for r in reps]) if reps else np.zeros((0,), np.uint8))
    os.replace(tmp, path)
    tmp = private_tmp(out)
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(records)
    os.replace(tmp, out)
    print(f"RESULT exp=pr_stream_rep pack={name} clips={len(rows)} valid={len(ok)} "
          f"bytes={os.path.getsize(path)} elapsed_s={time.time() - t0:.0f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
