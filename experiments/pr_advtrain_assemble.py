#!/usr/bin/env python3
"""Experiment harness, X11(c): merge the per-fold shards of pr_advtrain_<pipe> into a readouts document
(the format of pr_readouts), written to $OUT. The hardened detector is then attacked by
pr_attack.py with READOUTS=<this job>. Refuses unless every (dataset, fold) shard is present."""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

from phantom import config
from phantom.io import private_tmp


def main() -> int:
    name, out = os.environ.get("PIPE", "codec_mv"), os.environ["OUT"]
    shards = [json.load(open(p)) for p in sorted(glob.glob(f"results/pr_advtrain_{name}/sh_*.json"))]
    doc = {"pipe": name, "version": "advtrain-1.0", "fpr": config.FPR, "fpr_strict": config.FPR_STRICT, "datasets": {}}
    for s in shards:
        doc["datasets"].setdefault(s["dataset"], {"folds": {}})["folds"][str(s["fold"])] = s
    for ds, v in doc["datasets"].items():
        if len(v["folds"]) != config.N_FOLDS:
            raise AssertionError(f"{ds}: {len(v['folds'])} of {config.N_FOLDS} fold shards")
        aucs = [v["folds"][str(f)]["auc"] for f in range(config.N_FOLDS)]
        v["auc_mean"], v["auc_sd"] = float(np.mean(aucs)), float(np.std(aucs, ddof=1))
        print(f"RESULT pipe={name}_adv dataset={ds} auc_mean={v['auc_mean']:.4f} auc_sd={v['auc_sd']:.4f}", flush=True)
    tmp = private_tmp(out)
    with open(tmp, "w") as f:
        json.dump(doc, f)
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
