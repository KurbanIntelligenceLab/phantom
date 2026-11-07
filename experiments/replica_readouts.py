#!/usr/bin/env python3
"""Readouts of the attacker's replica of a network detector (USENIX plan U6, E1: transfer from a replica).

The replica is the same network trained on the same folds with other seeds (experiments/pr_mvcnn.py,
mvmobile_train.py or pr_stream_train.py with env SEED_OFFSET and MODEL_TAG). The attacker scores clips with it
through the detector's own one-dimensional readout, which is monotone in the network's score, and sets the replica's
threshold for the same 5% false-positive rate on the fold's real calibration clips, scored by the replica. The attack
set is the detector's own, so the replica is attacked on the clips the detector flags (a paired design).

Env PIPE (mv_cnn, mv_mobile or stream_mv), FEAT_JOB (the replica's training job, whose shards hold the held-out
scores), FOLDS (default 0). Writes one JSON document in the layout of pr_readouts to $OUT.

    PIPE=mv_cnn FEAT_JOB=ph_train_mv_cnn_replica python experiments/replica_readouts.py
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

from phantom import config
from phantom.io import job_json, private_tmp
from phantom.readout import load_readout, threshold_at_fpr

VERSION = "1.0"


def main() -> int:
    pipe, out, feat_job = os.environ["PIPE"], os.environ["OUT"], os.environ["FEAT_JOB"]
    folds = [int(f) for f in os.environ.get("FOLDS", "0").split(",")]
    with open(job_json(f"pr_readouts_{pipe}")) as f:
        victim = json.load(f)
    feats = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"results/{feat_job}/sh_*.csv")) if os.path.getsize(f)],
                      ignore_index=True)
    col = next(c for c in feats.columns if c.endswith("_0"))
    feats = feats[feats.valid == 1].drop_duplicates(["dataset", "clip_id"]).set_index(["dataset", "clip_id"])[col]
    man = pd.read_csv("manifests/pr_folds.csv")
    doc = {"version": VERSION, "pipe": pipe, "replica_of": f"pr_readouts_{pipe}", "feat_job": feat_job, "datasets": {}}
    for ds, v in victim["datasets"].items():
        for fold in folds:
            r = dict(v["folds"][str(fold)])
            readout = load_readout(r["readout"])
            calib = man[(man.dataset == ds) & (man.fold == fold) & (man.role == "calib") & (man.label == 0)].clip_id
            s = [feats.get((ds, c), np.nan) for c in calib]
            s = np.asarray([x for x in s if np.isfinite(x)], float)
            real = readout.score(s[:, None])
            r["tau"] = float(threshold_at_fpr(real, config.FPR))
            r["tau_strict"] = float(threshold_at_fpr(real, config.FPR_STRICT))
            r["n_calib"] = int(len(s))
            r["replica_scores"] = [float(readout.score(np.array([[feats.get((ds, c), np.nan)]]))[0])
                                   if (ds, c) in feats.index else None for c in r["attack_set"]]
            doc["datasets"].setdefault(ds, {"folds": {}})["folds"][str(fold)] = r
            flagged = np.mean([x is not None and x >= r["tau"] for x in r["replica_scores"]])
            print(f"RESULT exp=replica_readouts pipe={pipe} dataset={ds} fold={fold} n_calib={len(s)} "
                  f"tau={r['tau']:.4g} replica_flags_attack_set={flagged:.3f}", flush=True)
    tmp = private_tmp(out)
    with open(tmp, "w") as f:
        json.dump(doc, f)
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
