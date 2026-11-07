#!/usr/bin/env python3
"""E7 data prep: canonicalize AIGVDBench clips + extract 13-d codec-MV features, in one
sharded job (no inter-stage manifest juggling).

AIGVDBench layout: $DATA_DIR/aigvdbench/extracted/<generator>/videos/*.mp4 (generator 'Real'
is the real class). Task k processes clips[TASK_ID::NSHARDS]: canonical re-encode (same v2
recipe: crf23/gop250/fps0/scale512, glibc-safe static ffmpeg) -> $DATA_DIR/aigvd_canonical,
then mv-extractor + vidaudit.features (tf=7). Writes a CSV shard ($OUT):
[video_id, generator, is_real, canonical_mp4_path, n_frames_analyzed, <13 FEATURE_NAMES>].
Aggregate the shards for results/extract_aigvd_mv (the E7 driver reads these).
"""
from __future__ import annotations
import os, sys, csv, glob, time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.getcwd(), "src"))
sys.path.insert(0, os.path.join(os.getcwd(), "third_party", "mv-extractor"))
sys.path.insert(0, os.path.join(os.getcwd(), "third_party", "vidaudit"))
from mv_extractor.reencode import reencode                      # noqa: E402
from mv_extractor.parse import extract_motion_vectors           # noqa: E402
from vidaudit.features import FEATURE_NAMES, feature_vector     # noqa: E402

DATA = os.environ["DATA_DIR"]
OUT = os.environ["OUT"]
TASK_ID = int(os.environ.get("TASK_ID", "0"))
NSHARDS = int(os.environ.get("NSHARDS", "1"))
N_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
TF = int(os.environ.get("TARGET_FRAMES", "7"))
CANON = os.path.join(DATA, "aigvd_canonical")
REAL = {"Real"}


def _one(args):
    vid, gen, is_real, src = args
    dst = os.path.join(CANON, gen, f"{vid}.mp4")
    try:
        if not (os.path.exists(dst) and os.path.getsize(dst) > 0):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            reencode(src, dst, resolution=(512, 512), crf=23, gop=250, fps=0, profile="main")
        mv = extract_motion_vectors(dst, mb=16)
        d = None
        from vidaudit.features import extract_features
        d = extract_features(mv, target_frames=TF)
        if d is None:
            return (vid, gen, is_real, dst, None, None)
        return (vid, gen, is_real, dst, int(d.get("n_frames_analyzed", 0)), [float(d[k]) for k in FEATURE_NAMES])
    except Exception as e:
        return (vid, gen, is_real, dst, "ERR", str(e)[:120])


def main():
    root = os.path.join(DATA, "aigvdbench", "extracted")
    clips = []
    for gen in sorted(os.listdir(root)):
        vids = os.path.join(root, gen, "videos")
        if not os.path.isdir(vids):
            continue
        is_real = int(gen in REAL)
        for p in sorted(glob.glob(os.path.join(vids, "*.mp4"))):
            # AIGVDBench is prompt-keyed: every generator renders the same prompt set, so bare
            # basenames COLLIDE across generators. Prefix with the generator (GenVidBench's own
            # convention) so video_id is globally UNIQUE -> the downstream video_id-keyed lookups
            # (pilot_e7._path_lookup, vidaudit extract_table's resume set) are correct, not
            # silently mapping a clip to the wrong generator's mp4.
            base = os.path.splitext(os.path.basename(p))[0]
            clips.append((f"{gen}__{base}", gen, is_real, p))
    shard = clips[TASK_ID::NSHARDS]
    print(f"EXP=prep_aigvd version=1.0 task={TASK_ID}/{NSHARDS} total_clips={len(clips)} "
          f"shard={len(shard)} workers={N_WORKERS}", flush=True)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    header = ["video_id", "generator", "is_real", "canonical_mp4_path", "n_frames_analyzed"] + FEATURE_NAMES
    t0 = time.time(); n_ok = n_none = n_err = 0
    tmp = OUT + ".part"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header)
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            for vid, gen, isr, dst, na, vec in ex.map(_one, shard, chunksize=4):
                if na == "ERR":
                    n_err += 1
                    if n_err <= 3:
                        print(f"ERR {vid}: {vec}", flush=True)
                    continue
                if na is None:
                    n_none += 1; continue
                w.writerow([vid, gen, isr, dst, na] + vec); n_ok += 1
                if n_ok % 200 == 0:
                    f.flush(); print(f"progress ok={n_ok}/{len(shard)} none={n_none} err={n_err}", flush=True)
    os.replace(tmp, OUT)
    print(f"RESULT task={TASK_ID} shard={len(shard)} ok={n_ok} none={n_none} err={n_err} "
          f"elapsed_s={time.time()-t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
