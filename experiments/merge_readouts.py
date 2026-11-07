#!/usr/bin/env python3
"""Merge the readout shards of several training jobs into one readouts document (one detector, several benchmarks).

MERGE_FROM = comma-separated job names whose results/<job>/sh_*.json shards hold disjoint (dataset, fold) entries
(e.g. one job per benchmark). Writes one JSON document to $OUT with every dataset and fold, so a downstream job can use
FARE_PROBE=<this job> / READOUTS=<this job> for all benchmarks. One RESULT line per (dataset, fold).
"""
from __future__ import annotations

import glob
import json
import os

VERSION = "1.0"


def main() -> int:
    out = os.environ["OUT"]
    jobs = os.environ["MERGE_FROM"].split(",")
    doc = None
    for job in jobs:
        for p in sorted(glob.glob(f"results/{job}/sh_*.json")):
            d = json.load(open(p))
            if doc is None:
                doc = {k: v for k, v in d.items() if k != "datasets"}
                doc["datasets"] = {}
            for ds, v in d["datasets"].items():
                doc["datasets"].setdefault(ds, {"folds": {}})["folds"].update(v["folds"])
    doc["merged_from"] = jobs
    print(f"EXP=merge_readouts version={VERSION} from={jobs}", flush=True)
    for ds, v in doc["datasets"].items():
        for f, r in sorted(v["folds"].items()):
            print(f"RESULT dataset={ds} fold={f} auc={r.get('auc')} tpr={r.get('tpr')}", flush=True)
    with open(out, "w") as fh:
        json.dump(doc, fh)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
