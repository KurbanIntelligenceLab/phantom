#!/usr/bin/env python3
"""Experiment harness, proxy sanity check (review 8b.1): does a pixel-domain motion proxy agree in SIGN and
scale with the codec motion field that MV-CNN reads?

On the first N_CLIPS (env, default 20) attack-set clips of GVB fold 0, compares the codec's block
displacements (dx, dy) = temporalspec.displacements(codec.motion_field(clip)) with the S3 soft
motion search fitted to the same clip, on the blocks the codec gave a vector (S3's support mask).
Reports per clip the Pearson correlation of dx and dy and the least-squares scale a in
codec ~ a * proxy (a < 0 means the proxy's sign convention is opposite). One CSV row per clip to $OUT.
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np
import pandas as pd

from phantom import clips, codec, temporalspec
from phantom.io import private_tmp
from phantom.surrogates import S3

VERSION = "1.0"
COLUMNS = ["pipe_ref", "dataset", "clip_id", "n_blocks", "corr_dx", "corr_dy", "scale_dx", "scale_dy"]


def main() -> int:
    import torch
    out = os.environ["OUT"]
    n = int(os.environ.get("N_CLIPS", "20"))
    with open("results/pr_readouts_mv_cnn/sh_0000.json") as f:
        r = json.load(f)["datasets"]["gvb"]["folds"]["0"]
    ids = r["attack_set"][:n]
    meta = pd.read_csv("manifests/pr_folds.csv").set_index(["dataset", "clip_id"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"EXP=pr_proxy_check version={VERSION} dataset=gvb fold=0 n_clips={len(ids)} device={dev}", flush=True)
    rows = []
    for cid in ids:
        x_u8 = clips.load_clip(meta.loc[("gvb", cid)].path)
        mv = codec.motion_field(x_u8)
        cdx, cdy = temporalspec.displacements(mv)
        s3 = S3(device=dev).fit(x_u8, mv)
        with torch.no_grad():
            sdx, sdy = (v.cpu().numpy() for v in s3.displacements(clips.to_tensor(x_u8).to(dev)))
        m = (np.sqrt(cdx ** 2 + cdy ** 2) > 0) & (np.abs(sdx) + np.abs(sdy) > 0)
        rec = {"pipe_ref": "s3", "dataset": "gvb", "clip_id": cid, "n_blocks": int(m.sum())}
        for k, c, s in (("dx", cdx, sdx), ("dy", cdy, sdy)):
            c, s = c[m], s[m]
            rec[f"corr_{k}"] = float(np.corrcoef(c, s)[0, 1]) if m.sum() > 2 and s.std() > 0 and c.std() > 0 else float("nan")
            rec[f"scale_{k}"] = float(np.dot(c, s) / max(np.dot(s, s), 1e-12))
        rows.append(rec)
        print("RESULT " + " ".join(f"{k}={v}" for k, v in rec.items()), flush=True)
    tmp = private_tmp(out)
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
