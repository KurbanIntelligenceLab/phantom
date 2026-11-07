#!/usr/bin/env python3
"""Extract 13-d codec-MV features for a SHARD of one source's clips.

Same authentic extractor as experiments/extract_mv_features.py, but shards a single
source across an array so a large/I-O-heavy source (vript: 20k clips x ~15 MB, T=148)
reads in parallel across many nodes instead of one slow task. Task k processes the
strided shard clips[TASK_ID::NSHARDS].

Env: SRC (source dir rel to $DATA_DIR, e.g. GenVidBench/Pair1_mv/vript), NSHARDS
(=array size), plus slurmboard's $TASK_ID, $OUT, $DATA_DIR. Writes one CSV shard ($OUT)
with the same columns as extract_mv_features.
"""
from __future__ import annotations
import os, sys, csv, time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.getcwd(), "src"))
sys.path.insert(0, os.path.join(os.getcwd(), "third_party", "vidaudit"))

from vidaudit.features import FEATURE_NAMES, extract_features  # noqa: E402
from auditrobust.mv_io import iter_clip_npys, load_mv, is_real_source  # noqa: E402


# Equalise the temporal window across sources to remove frame-count leakage
# (vript ~296 non-I frames vs generators ~15). None = all frames (LEAKS length).
_TF = os.environ.get("TARGET_FRAMES", "")
TARGET_FRAMES = int(_TF) if _TF.strip() else None


def _process_one(npy_path):
    try:
        mv = load_mv(npy_path)
    except Exception as e:
        return ("ERR", f"load: {e}")
    try:
        d = extract_features(mv, target_frames=TARGET_FRAMES)
    except Exception as e:
        return ("ERR", f"feat: {e}")
    if d is None:
        return (None, None)
    return (int(d.get("n_frames_analyzed", 0)), [float(d[k]) for k in FEATURE_NAMES])


def main():
    DATA = os.environ["DATA_DIR"]
    SRC = os.environ["SRC"].strip()
    OUT = os.environ["OUT"]
    TASK_ID = int(os.environ.get("TASK_ID", "0"))
    NSHARDS = int(os.environ.get("NSHARDS", "1"))
    n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))

    source = os.path.basename(SRC.rstrip("/"))
    is_real = is_real_source(source)
    src_dir = os.path.join(DATA, SRC)

    print(f"EXP=extract_mv_shard version=1.0 task={TASK_ID}/{NSHARDS} src={SRC} "
          f"generator={source} is_real={is_real} workers={n_workers}", flush=True)

    all_clips = list(iter_clip_npys(src_dir))
    shard = all_clips[TASK_ID::NSHARDS]
    print(f"total_clips={len(all_clips)} shard_clips={len(shard)}", flush=True)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    header = ["video_id", "generator", "is_real", "n_frames_analyzed"] + FEATURE_NAMES
    vids = [c[0] for c in shard]
    paths = [c[1] for c in shard]

    t0 = time.time()
    n_ok = n_none = n_err = 0
    tmp = OUT + ".part"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for vid, (a, b) in zip(vids, ex.map(_process_one, paths, chunksize=8)):
                if a == "ERR":
                    n_err += 1
                    if n_err <= 3:
                        print(f"ERR {vid}: {b}", flush=True)
                    continue
                if a is None:
                    n_none += 1
                    continue
                w.writerow([vid, source, is_real, a] + b)
                n_ok += 1
                if n_ok % 500 == 0:
                    f.flush()  # periodic flush so a walltime kill keeps partial progress
                    rate = n_ok / max(time.time() - t0, 1e-6)
                    print(f"progress task={TASK_ID} ok={n_ok}/{len(shard)} "
                          f"skip_none={n_none} err={n_err} rate={rate:.1f}clip/s", flush=True)
    os.replace(tmp, OUT)
    elapsed = time.time() - t0
    print(f"RESULT task={TASK_ID} shard={len(shard)} n_ok={n_ok} n_skip_none={n_none} "
          f"n_err={n_err} elapsed_s={elapsed:.1f} out={OUT}", flush=True)


if __name__ == "__main__":
    main()
