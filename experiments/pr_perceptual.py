#!/usr/bin/env python3
"""Experiment harness, X9: perceptual cost of the realized adversarial clips at their cost-to-evade.

Lists every fold-0 adversarial delta saved by the attack jobs,
$DATA_DIR/phantom/adv/<dataset>/<pipe>/<family>/<clip_id>.npz (int8 realized delta), sorted; task k
handles files [k * CHUNK, (k + 1) * CHUNK); env PIPES (comma list) restricts the files to those
pipelines. Rebuilds the adversarial clip from the clean canonical
clip and writes one CSV row per file to $OUT: realized l_inf, PSNR, LPIPS, SSIM, VMAF and temporal
flicker (tOF), from phantom.perceptual.
"""
from __future__ import annotations

import csv
import glob
import os
import sys

import numpy as np
import pandas as pd

from phantom import clips, config, perceptual
from phantom.io import private_tmp

VERSION = "1.0"
COLUMNS = ["dataset", "pipe", "family", "clip_id", "linf_levels", "changed_frac", "psnr", "lpips",
           "ssim", "vmaf", "tof"]


def main() -> int:
    import torch
    out = os.environ["OUT"]
    task, chunk = int(os.environ.get("TASK_ID", "0")), int(os.environ.get("CHUNK", "200"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = os.path.join(config.data_dir(), "phantom", "adv")
    files = sorted(p for p in glob.glob(os.path.join(root, "*", "*", "*", "*.npz")) if ".part." not in p)
    if os.environ.get("PIPES"):
        keep = set(os.environ["PIPES"].split(","))
        files = [p for p in files if p.split(os.sep)[-3] in keep]
    mine = files[task * chunk:(task + 1) * chunk]
    meta = pd.read_csv("manifests/pr_folds.csv").set_index(["dataset", "clip_id"])
    print(f"EXP=pr_perceptual version={VERSION} task={task} files={len(mine)} of {len(files)} "
          f"device={device}", flush=True)
    rows = []
    for i, path in enumerate(mine):
        ds, pipe, family = path.split(os.sep)[-4:-1]
        clip_id = os.path.basename(path)[:-4]
        clean = clips.load_clip(meta.loc[(ds, clip_id)].path)
        with np.load(path) as z:
            delta = z["delta"].astype(np.int16)
        adv = np.clip(clean.astype(np.int16) + delta, 0, 255).astype(np.uint8)
        m = perceptual.all_metrics(adv, clean, device=device)
        rows.append({"dataset": ds, "pipe": pipe, "family": family, "clip_id": clip_id,
                     "linf_levels": int(np.abs(delta).max()), "changed_frac": float((delta != 0).mean()), **m})
        if (i + 1) % 20 == 0:
            print(f"progress {i + 1}/{len(mine)} files", flush=True)
    tmp = private_tmp(out)
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows or [{"dataset": "", "clip_id": "empty"}])
    os.replace(tmp, out)
    print(f"RESULT exp=pr_perceptual task={task} rows={len(rows)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
