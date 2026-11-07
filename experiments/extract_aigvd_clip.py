#!/usr/bin/env python3
"""E7 deep leg: extract CLIP features over the CANONICAL AIGVDBench clips, so pilot_e7 can
run the deep-detector PGD cost-to-evade and complete the codec-MV >> deep ORDERING check.

Self-contained: reads the canonical mp4 paths straight from the extract_aigvd_mv shards
(results/extract_aigvd_mv/sh_*.csv carry video_id/generator/is_real/canonical_mp4_path), so
it needs NO separate manifest stage — it just consumes what the codec-MV prep already wrote.
Array job: task k processes clips[TASK_ID::NSHARDS], decodes each canonical mp4 and runs the
registered `clip` detector via vidaudit's extract_table (checkpointed, schema-correct ->
clip_0..clip_511), writing the feature CSV shard to $OUT. GPU job.

Env: NSHARDS (array size, MUST match --count), plus slurmboard's $TASK_ID, $OUT.
"""
from __future__ import annotations
import os, sys, glob, time
import pandas as pd

sys.path.insert(0, os.path.join(os.getcwd(), "src"))
sys.path.insert(0, os.path.join(os.getcwd(), "third_party", "vidaudit"))

from vidaudit.detectors import get                              # noqa: E402
from vidaudit.detectors._extract import extract_table           # noqa: E402
from vidaudit.detectors.base import Clip                        # noqa: E402

DETECTOR = os.environ.get("DETECTOR", "clip")
MV_DIR = os.environ.get("MV_DIR", "results/extract_aigvd_mv")
OUT = os.environ["OUT"]
TASK_ID = int(os.environ.get("TASK_ID", "0"))
NSHARDS = int(os.environ.get("NSHARDS", "1"))


def main():
    shards = [f for f in sorted(glob.glob(os.path.join(MV_DIR, "sh_*.csv"))) if os.path.getsize(f) > 2]
    if not shards:
        print(f"ERROR: {MV_DIR}/sh_*.csv absent — run extract_aigvd_mv first", flush=True)
        sys.exit(1)
    df = pd.concat([pd.read_csv(f) for f in shards], ignore_index=True).drop_duplicates(["video_id", "generator"])
    df = df[df["canonical_mp4_path"].apply(lambda p: isinstance(p, str) and os.path.exists(p))].reset_index(drop=True)
    # E7's deep leg only needs a few thousand CLIP features (readout fit + held eval), NOT all ~140k
    # AIGVDBench clips. Take a DETERMINISTIC stratified subset (balanced per generator) so all NSHARDS
    # tasks compute the identical universe and stride it disjointly, and CLIP stays inside the walltime.
    MAX_CLIPS = int(os.environ.get("MAX_CLIPS", "6000"))
    if len(df) > MAX_CLIPS:
        per = max(1, MAX_CLIPS // max(df["generator"].nunique(), 1))
        df = (df.sort_values(["generator", "video_id"])
                .groupby("generator", group_keys=False).head(per).reset_index(drop=True))
    shard = df.iloc[TASK_ID::NSHARDS].reset_index(drop=True)
    print(f"EXP=extract_aigvd_clip version=1.0 detector={DETECTOR} task={TASK_ID}/{NSHARDS} "
          f"total_clips={len(df)} shard_rows={len(shard)}", flush=True)

    clips = [Clip(video_id=str(r["video_id"]), path=str(r["canonical_mp4_path"]),
                  source=str(r["generator"]), is_real=int(r["is_real"]),
                  dataset="aigvdbench", meta={})
             for _, r in shard.iterrows()]

    det = get(DETECTOR)
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        dev = "cpu(no-torch)"
    print(f"device={dev}", flush=True)

    t0 = time.time()
    out_df = extract_table(det, clips, kind="features", out=OUT, checkpoint_every=100, verbose=True)
    print(f"RESULT detector={DETECTOR} task={TASK_ID} rows={len(out_df)} "
          f"elapsed_s={time.time()-t0:.1f} out={OUT}", flush=True)


if __name__ == "__main__":
    main()
