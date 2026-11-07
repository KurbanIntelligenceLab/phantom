#!/usr/bin/env python3
"""Experiment harness, stage 2: realized features of every clip in manifests/pr_folds.csv.

One job per pipeline (env PIPE in phantom.pipelines.REGISTRY); task k of NSHARDS handles
rows[k::NSHARDS]. Each clip is loaded as the canonical tensor (clips.load_clip) and featurized
through the pipeline's exact realized path, with the CPU-side `prepare` step (decoding, codec
round trip, motion-field parsing) running in WORKERS threads while the model step runs on the
main thread. Writes a CSV shard to $OUT:
    dataset, clip_id, valid, error, f_0 .. f_{dim-1}
For codec_mv the block displacements (dx, dy) are also saved, int16, to
$DATA_DIR/phantom/mv/<dataset>/<clip_id>.npz for the MV-CNN and surrogate stages.
"""
from __future__ import annotations

import csv
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from phantom import clips, config, pipelines, temporalspec
from phantom.io import private_tmp

VERSION = "1.0"


def feature_columns(pipe) -> list:
    if pipe.dim == temporalspec.N_FEATURES and pipe.name in ("codec_mv", "flow_ts"):
        return list(temporalspec.FEATURE_NAMES)
    return [f"{pipe.name}_{i}" for i in range(pipe.dim)]


def bounded_map(pool, fn, items, ahead):
    """pool.map with at most `ahead` results in flight, in input order (bounded memory)."""
    pending = deque()
    for item in items:
        pending.append(pool.submit(fn, item))
        if len(pending) >= ahead:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def save_mv(mv: np.ndarray, dataset: str, clip_id: str) -> None:
    dx, dy = temporalspec.displacements(mv)
    if np.abs(dx).max(initial=0) > np.iinfo(np.int16).max or np.abs(dy).max(initial=0) > np.iinfo(np.int16).max:
        raise OverflowError("motion vector exceeds int16")
    d = os.path.join(config.data_dir(), "phantom", "mv", dataset)
    os.makedirs(d, exist_ok=True)
    tmp = private_tmp(os.path.join(d, clip_id), ".npz")
    np.savez_compressed(tmp, dx=dx.astype(np.int16), dy=dy.astype(np.int16))
    os.replace(tmp, os.path.join(d, f"{clip_id}.npz"))


def main() -> int:
    name = os.environ["PIPE"]
    task, nshards = int(os.environ["TASK_ID"]), int(os.environ["NSHARDS"])
    workers = int(os.environ.get("WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    out = os.environ["OUT"]
    pipe = pipelines.get(name)
    rows = pd.read_csv(os.environ.get("FOLDS_CSV", "manifests/pr_folds.csv"))
    shard = rows.iloc[task::nshards].reset_index(drop=True)
    print(f"EXP=pr_features version={VERSION} pipe={name} kind={pipe.kind} dim={pipe.dim} "
          f"device={pipe.device} task={task}/{nshards} clips={len(shard)} workers={workers} "
          f"T={config.T} fps={config.FPS} size={config.SIZE}", flush=True)

    def prepare(row):
        try:
            return row, pipe.prepare(clips.load_clip(row.path)), ""
        except Exception as e:
            return row, None, f"{type(e).__name__}: {str(e)[:120]}"

    cols = feature_columns(pipe)
    t0, n_ok, n_bad = time.time(), 0, 0
    tmp = private_tmp(out)
    with open(tmp, "w", newline="") as f, ThreadPoolExecutor(workers) as pool:
        w = csv.writer(f)
        w.writerow(["dataset", "clip_id", "valid", "error"] + cols)
        items = shard.itertuples(index=False)
        for i, (row, prepared, err) in enumerate(bounded_map(pool, prepare, items, 2 * workers)):
            feats = None
            if prepared is not None:
                try:
                    feats = pipe.from_prepared(prepared)
                    if feats is None:
                        err = "no feature vector (too few frames with motion)"
                    elif name == "codec_mv":
                        save_mv(prepared, row.dataset, row.clip_id)
                except Exception as e:
                    feats, err = None, f"{type(e).__name__}: {str(e)[:120]}"
            if feats is None:
                n_bad += 1
                w.writerow([row.dataset, row.clip_id, 0, err] + [""] * len(cols))
            else:
                n_ok += 1
                w.writerow([row.dataset, row.clip_id, 1, ""] + [f"{v:.9g}" for v in feats])
            if (i + 1) % 250 == 0:
                f.flush()
                rate = (i + 1) / (time.time() - t0)
                print(f"progress {i + 1}/{len(shard)} ({100 * (i + 1) / len(shard):.0f}%) valid={n_ok} "
                      f"invalid={n_bad} clips_per_s={rate:.2f}", flush=True)
    os.replace(tmp, out)
    print(f"RESULT exp=pr_features pipe={name} task={task} clips={len(shard)} valid={n_ok} "
          f"invalid={n_bad} elapsed_s={time.time() - t0:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
