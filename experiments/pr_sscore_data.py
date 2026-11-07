#!/usr/bin/env python3
"""Experiment harness, review 8b.1 (E3/E4): training data for learned surrogates of MV-CNN near real clips.

Task k covers chunk k of CLIPS_PER_DS (env, default 600) clips per dataset drawn (seeded) from folds
1-4 of manifests/pr_folds.csv, never fold 0 (the attacked fold), restricted to clips with a harness
motion field. Each clip is loaded once and realized in the 10 versions of phantom.surrogate_data.SPECS
(clean, dense signs, Square-like patches, smooth noise; 1-4 gray levels); every version is encoded with
the canonical recipe, its motion field parsed, and scored by the fold-0 MV-CNN of its dataset (the
model the attack targets). Saves sscore_<k>.npz next to the shard (clip, kind, level, seed, logit and
the int16 field dx, dy [T, G, G]) and one CSV row per version to $OUT.
"""
from __future__ import annotations

import csv
import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from phantom import clips, config, pipelines, temporalspec
from phantom.io import private_tmp
from phantom.surrogate_data import SPECS, perturb

VERSION = "1.1"
COLUMNS = ["dataset", "clip_id", "fold", "label", "kind", "level", "seed", "logit"]


def seed_for(*parts) -> int:
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def main() -> int:
    out, task = os.environ["OUT"], int(os.environ.get("TASK_ID", "0"))
    per_ds, n_tasks = int(os.environ.get("CLIPS_PER_DS", "600")), int(os.environ.get("N_TASKS", "60"))
    workers = int(os.environ.get("WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "6")))
    datasets = ("aigvd", "gvb")
    per_task_ds = n_tasks // len(datasets)
    ds = datasets[task // per_task_ds]
    chunk = task % per_task_ds
    m = pd.read_csv("manifests/pr_folds.csv")
    m = m[(m.dataset == ds) & (m.fold != 0)]
    have = [c for c in m.clip_id if os.path.exists(os.path.join(config.data_dir(), "phantom", "mv", ds, f"{c}.npz"))]
    m = m[m.clip_id.isin(set(have))].sample(n=min(per_ds, len(have)), random_state=0).reset_index(drop=True)
    size = int(np.ceil(len(m) / per_task_ds))
    part = m.iloc[chunk * size:(chunk + 1) * size]
    name = os.environ.get("PIPE", "mv_cnn")                         # the detector the surrogate imitates
    pipe = pipelines.get(name)
    pipe.use(ds, 0)
    print(f"EXP=sscore_data version={VERSION} pipe={name} task={task} dataset={ds} clips={len(part)} "
          f"versions={len(SPECS)} workers={workers}", flush=True)
    rows, fields = [], {"dx": [], "dy": []}
    pool = ThreadPoolExecutor(workers)
    for i, r in enumerate(part.itertuples()):
        x0 = clips.load_clip(r.path)
        specs = [(k, lv, seed_for(r.clip_id, k, lv)) for k, lv in SPECS]
        versions = [perturb(x0, k, lv, sd) for k, lv, sd in specs]
        mvs = list(pool.map(pipe.prepare, versions))
        for (k, lv, sd), mv in zip(specs, mvs):
            logit = float(pipe.from_prepared(mv)[0])
            if name in ("mv_cnn", "codec_mv"):
                dx, dy = temporalspec.displacements(mv)
            else:                                                        # no H.264 field to keep
                dx = dy = np.zeros((1, 1, 1), np.int16)
            fields["dx"].append(dx.astype(np.int16)); fields["dy"].append(dy.astype(np.int16))
            rows.append({"dataset": ds, "clip_id": r.clip_id, "fold": int(r.fold), "label": int(r.label),
                         "kind": k, "level": lv, "seed": sd, "logit": logit})
        if i % 5 == 0:
            print(f"progress {i + 1}/{len(part)} clips", flush=True)
    pool.shutdown()
    d = pd.DataFrame(rows)
    spread = d.groupby("clip_id").logit.agg(lambda v: v.max() - v.min()).median() if len(d) else float("nan")
    print(f"RESULT exp=pr_sscore_data task={task} dataset={ds} rows={len(d)} "
          f"median_within_clip_logit_range={spread:.4g}", flush=True)
    path = os.path.join(os.path.dirname(out), f"sscore_{task:03d}.npz")
    tmp = private_tmp(path, ".npz")
    np.savez_compressed(tmp, clip_id=d.clip_id.to_numpy(str), kind=d.kind.to_numpy(str), level=d.level.to_numpy(),
                        seed=d.seed.to_numpy(np.int64), logit=d.logit.to_numpy(), dx=np.stack(fields["dx"]),
                        dy=np.stack(fields["dy"]))
    os.replace(tmp, path)
    tmp = private_tmp(out)
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
