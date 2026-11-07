#!/usr/bin/env python3
"""Extract a registered VidAudit detector's features (or native score) over a shard
of the matched Pair1 manifest, into the audit table schema.

Reuses vidaudit's own extract_table (checkpointed, schema-correct) and the detector
registry, so any detector (clip, d3, restrav, waverep, fvmd, temporalspec, …) plugs in
identically. Array job: task k processes the strided shard rows[k::NSHARDS] of the
manifest, so GPU tasks parallelise across the cluster and load-balance across sources.

Env (set in the job --command):
    DETECTOR   registered name, e.g. "clip"        (required)
    NSHARDS    number of array tasks                (default: from $SLURM/derived)
    KIND       auto|features|score                  (default auto)
    WEIGHTS    local checkpoint path                (optional; for pretrained detectors)
    MANIFEST   clips CSV                            (default results/manifests/pair1_matched.csv)
Plus slurmboard's $TASK_ID, $OUT. Writes the feature CSV shard to $OUT.
"""
from __future__ import annotations
import os, sys, time
import pandas as pd

sys.path.insert(0, os.path.join(os.getcwd(), "src"))
sys.path.insert(0, os.path.join(os.getcwd(), "third_party", "vidaudit"))

from vidaudit.detectors import get                              # noqa: E402
from vidaudit.detectors._extract import extract_table           # noqa: E402
from vidaudit.detectors.base import Clip                        # noqa: E402

DETECTOR = os.environ["DETECTOR"]
KIND = os.environ.get("KIND", "auto")
WEIGHTS = os.environ.get("WEIGHTS", "") or None
MANIFEST = os.environ.get("MANIFEST", "manifests/pair1_matched.csv")
OUT = os.environ["OUT"]
TASK_ID = int(os.environ.get("TASK_ID", "0"))
NSHARDS = int(os.environ.get("NSHARDS", "1"))

print(f"EXP=extract_detector version=1.0 detector={DETECTOR} kind={KIND} "
      f"task={TASK_ID}/{NSHARDS} manifest={MANIFEST} weights={WEIGHTS}", flush=True)

df = pd.read_csv(MANIFEST)
shard = df.iloc[TASK_ID::NSHARDS].reset_index(drop=True)
print(f"manifest_rows={len(df)} shard_rows={len(shard)}", flush=True)

clips = [Clip(video_id=str(r["video_id"]), path=str(r["mp4_path"]),
              source=str(r["generator"]), is_real=int(r["is_real"]),
              dataset="genvidbench", meta={"label": r.get("label", "")})
         for _, r in shard.iterrows()]

det = get(DETECTOR)
if WEIGHTS:
    det.load_weights(WEIGHTS)

import importlib.util
try:
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
except Exception:
    dev = "cpu(no-torch)"
print(f"device={dev}", flush=True)

t0 = time.time()
out_df = extract_table(det, clips, kind=KIND, out=OUT, checkpoint_every=100, verbose=True)
print(f"RESULT detector={DETECTOR} task={TASK_ID} rows={len(out_df)} "
      f"elapsed_s={time.time()-t0:.1f} out={OUT}", flush=True)
