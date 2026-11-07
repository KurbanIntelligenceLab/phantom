#!/usr/bin/env python3
"""Experiment harness, Fig. 2 (bottom) and Fig. S-slices: the middle frame of every clip whose score slice is
shown (experiments/pr_landscape.py), so each slice carries a thumbnail of the real clip.

The clips are re-derived with the landscape job's rule (first 40 attack-set clips of GVB fold 0, the
one at each margin quantile, per pipeline); each is loaded once. Frames go to thumbs.npz next to the
shard (key "<pipe>_<quantile>"); one CSV row per clip (pipe, quantile, clip, generator, frame index,
size) to $OUT.
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np
import pandas as pd

from phantom import clips
from phantom.io import private_tmp

VERSION = "1.1"   # 1.1: SKIP_CLIPS, as in pr_landscape.py
PIPES = ("clip_lp", "codec_mv", "mv_cnn")          # same order and rule as pr_landscape.py
QUANTS = (0.5, 0.1, 0.3, 0.7, 0.9)
COLUMNS = ["pipe", "quantile", "dataset", "fold", "clip_id", "generator", "margin", "t", "n_frames", "height", "width"]


def main() -> int:
    out = os.environ["OUT"]
    ds, fold = "gvb", 0
    meta = pd.read_csv("manifests/pr_folds.csv").set_index(["dataset", "clip_id"])
    print(f"EXP=pr_thumbs version={VERSION} dataset={ds} fold={fold} pipes={','.join(PIPES)} "
          f"quantiles={','.join(map(str, QUANTS))}", flush=True)
    rows, frames, cache = [], {}, {}
    skip = [c for c in os.environ.get("SKIP_CLIPS", "").split(",") if c]
    for name in PIPES:
        with open(f"results/pr_readouts_{name}/sh_0000.json") as f:
            r = json.load(f)["datasets"][ds]["folds"][str(fold)]
        ids, scores, tau = r["attack_set"][:40], np.asarray(r["attack_scores"][:40], float), float(r["tau"])
        order = np.argsort(scores - tau)
        for q in QUANTS:
            pos = int(round(q * (len(ids) - 1)))
            while ids[int(order[pos])] in skip:                  # same rule as pr_landscape.py
                pos += 1
            k = int(order[pos])
            cid = ids[k]
            if cid not in cache:
                cache[cid] = clips.load_clip(meta.loc[(ds, cid)].path)
            x = cache[cid]
            t = len(x) // 2
            frames[f"{name}_{q:g}"] = x[t]
            rows.append({"pipe": name, "quantile": q, "dataset": ds, "fold": fold, "clip_id": cid,
                         "generator": meta.loc[(ds, cid)].generator, "margin": round(scores[k] - tau, 4), "t": t,
                         "n_frames": len(x), "height": x.shape[1], "width": x.shape[2]})
            print("RESULT " + " ".join(f"{c}={rows[-1][c]}" for c in COLUMNS), flush=True)
    path = os.path.join(os.path.dirname(out), "thumbs.npz")
    tmp = private_tmp(path, ".npz")
    np.savez_compressed(tmp, **frames)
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
