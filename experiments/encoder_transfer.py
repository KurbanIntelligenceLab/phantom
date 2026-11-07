#!/usr/bin/env python3
"""Do evasions found at the canonical encoder settings survive other settings? (review R1-W2, 2026-10-11)

For one H.264 pipeline (env PIPE: codec_mv or mv_cnn) and the fold-0 attack sets of both benchmarks, every stored
evasion of the families in env FAMILIES (default square,simba) at $DATA_DIR/phantom/adv/<ds>/<pipe>/<family>/<clip>.npz
(int8 delta = realized evading clip - clean clip) is rebuilt, re-verified at the canonical settings with the fold-0
readout and threshold (stored deltas can come from other runs), and re-scored, together with its clean clip, under each
of the 30 encoder settings of the invariance-radius study (experiments/pr_radius.py SWEEP: CRF {18,23,28,33,38} x
motion-search range {16,32} x preset {ultrafast,medium,veryslow}). One CSV row per (clip, family, setting) to $OUT;
task k takes clips [k * CHUNK, (k + 1) * CHUNK) of the work list (first N_CLIPS attack-set clips per benchmark).

    PIPE=codec_mv FAMILIES=square,simba N_CLIPS=200 CHUNK=4 python experiments/encoder_transfer.py
"""
from __future__ import annotations

import csv
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from phantom import clips, codec, config, pipelines
from phantom.io import private_tmp
from phantom.readout import load_readout

VERSION = "1.1"
CANONICAL = {"crf": 23, "merange": 16, "preset": "medium"}
SWEEP = [{"crf": c, "merange": m, "preset": p} for c, m, p in
         itertools.product((18, 23, 28, 33, 38), (16, 32), ("ultrafast", "medium", "veryslow"))]
COLUMNS = ["status", "dataset", "fold", "clip_id", "generator", "pipe", "family", "tau", "canonical_clean",
           "canonical_adv", "verified", "crf", "merange", "preset", "clean_score", "adv_score", "seconds"]


def work_list(pipe: str, n_clips) -> list:
    with open(f"results/pr_readouts_{pipe}/sh_0000.json") as f:
        doc = json.load(f)
    items = []
    for ds in sorted(doc["datasets"]):
        r = doc["datasets"][ds]["folds"]["0"]
        items += [(ds, cid, r) for cid in r["attack_set"][:n_clips]]
    return items


def score_at(pipe, readout, u8, setting) -> float:
    try:
        mv = codec.motion_field(u8, crf=setting["crf"], preset=setting["preset"], merange=setting["merange"])
    except codec.EncodeError as e:                 # rare, input-specific; the setting is skipped for this clip
        print(f"WARNING encode failed at {setting}: {e}", flush=True)
        return float("nan")
    f = pipe.from_prepared(mv)
    return float(readout.score(f)[0]) if f is not None else float("nan")


def main() -> int:
    name, out = os.environ["PIPE"], os.environ["OUT"]
    if name not in ("codec_mv", "mv_cnn"):
        raise ValueError("encoder transfer needs an H.264 motion-vector pipeline (codec_mv or mv_cnn)")
    task, chunk = int(os.environ.get("TASK_ID", "0")), int(os.environ.get("CHUNK", "4"))
    n_clips = int(os.environ["N_CLIPS"]) if os.environ.get("N_CLIPS") else None
    families = os.environ.get("FAMILIES", "square,simba").split(",")
    pipe = pipelines.get(name)
    items = work_list(name, n_clips)[task * chunk:(task + 1) * chunk]
    print(f"EXP=encoder_transfer version={VERSION} pipe={name} task={task} clips={len(items)} families={families} "
          f"settings={len(SWEEP)}", flush=True)
    meta = pd.read_csv("manifests/pr_folds.csv").set_index(["dataset", "clip_id"])
    part = private_tmp(out)
    with open(part, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        if not items:
            w.writerow({"status": "empty", "pipe": name})
        for i, (ds, cid, r) in enumerate(items):
            t0 = time.perf_counter()
            readout, tau = load_readout(r["readout"]), float(r["tau"])
            if hasattr(pipe, "use"):
                pipe.use(ds, 0)
            row = meta.loc[(ds, cid)]
            x0 = clips.load_clip(row.path)
            clean = {tuple(s.values()): score_at(pipe, readout, x0, s) for s in SWEEP}
            canon_clean = clean[tuple(CANONICAL.values())]
            for fam in families:
                path = os.path.join(config.data_dir(), "phantom", "adv", ds, name, fam, f"{cid}.npz")
                base = {"dataset": ds, "fold": 0, "clip_id": cid, "generator": row.generator, "pipe": name,
                        "family": fam, "tau": tau, "canonical_clean": canon_clean}
                if not os.path.exists(path):
                    w.writerow({**base, "status": "no_delta"})
                    continue
                delta = np.load(path)["delta"].astype(np.int16)
                if delta.shape != x0.shape:
                    w.writerow({**base, "status": "shape_mismatch"})
                    continue
                xa = np.clip(x0.astype(np.int16) + delta, 0, 255).astype(np.uint8)
                canon_adv = score_at(pipe, readout, xa, CANONICAL)
                verified = int(canon_clean >= tau > canon_adv)       # an evasion of the main condition
                for s in SWEEP:
                    w.writerow({**base, "status": "ok", "canonical_adv": canon_adv, "verified": verified, **s,
                                "clean_score": clean[tuple(s.values())], "adv_score": score_at(pipe, readout, xa, s),
                                "seconds": round(time.perf_counter() - t0, 1)})
                fh.flush()
                print(f"RESULT pipe={name} dataset={ds} clip={cid} family={fam} verified={verified} "
                      f"canonical_adv={canon_adv:.4g} tau={tau:.4g}", flush=True)
            print(f"progress {i + 1}/{len(items)} clips", flush=True)
    os.replace(part, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
