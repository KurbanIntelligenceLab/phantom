#!/usr/bin/env python3
"""Extract the authentic 13-d TemporalSpec (codec-MV) features for one source.

One array task per source (via --each-file experiments/pair1_sources.txt); $ITEM is
a source directory relative to $DATA_DIR, e.g. "GenVidBench/Pair1_mv/ms". Loads each
clip's pre-extracted MV array and runs vidaudit.features.extract_features (the shared
13-d spectral extractor). Feature computation is Burg-PSD-heavy (~6 clip/s serial), so
this parallelises over clips with a process pool sized to $SLURM_CPUS_PER_TASK — same
authentic features, ~Ncpu faster. Writes one CSV shard ($OUT): columns
[video_id, generator, is_real, n_frames_analyzed, <13 feature cols>].

Feature semantics and the 13-d order are VidAudit's, so the audited AUC reproduces the
leaderboard's TemporalSpec number (matched-27k LOGO-OOD = 0.832).
"""
from __future__ import annotations
import os, sys, csv, time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.getcwd(), "src"))
sys.path.insert(0, os.path.join(os.getcwd(), "third_party", "vidaudit"))

from vidaudit.features import FEATURE_NAMES, extract_features  # noqa: E402
from auditrobust.mv_io import iter_clip_npys, load_mv, is_real_source  # noqa: E402


# Equalise the temporal window across sources (target_frames) to remove
# frame-count leakage; None = all non-I frames (LEAKS clip length -> inflated AUC).
_TF = os.environ.get("TARGET_FRAMES", "")
TARGET_FRAMES = int(_TF) if _TF.strip() else None


def _process_one(npy_path):
    """Worker: load MV array + extract the 13-d feature dict. Returns
    (n_frames_analyzed, [13 floats]) or (None, None) if too-few-frames, or
    ('ERR', message) on failure. Catches internally so one bad clip cannot
    kill the pool."""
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
    ITEM = os.environ["ITEM"].strip()          # e.g. GenVidBench/Pair1_mv/ms
    OUT = os.environ["OUT"]
    TASK_ID = os.environ.get("TASK_ID", "0")
    n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))

    source = os.path.basename(ITEM.rstrip("/"))
    is_real = is_real_source(source)
    src_dir = os.path.join(DATA, ITEM)

    import importlib.util
    has_spectrum = importlib.util.find_spec("spectrum") is not None
    print(f"EXP=extract_mv_features version=1.1 task={TASK_ID} src={ITEM} "
          f"generator={source} is_real={is_real} has_spectrum={has_spectrum} "
          f"workers={n_workers}", flush=True)
    if not has_spectrum:
        print("WARN spectrum missing -> Welch fallback (features will not match "
              "the reference harness at T<32)", flush=True)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    header = ["video_id", "generator", "is_real", "n_frames_analyzed"] + FEATURE_NAMES

    clips = list(iter_clip_npys(src_dir))
    n_clips = len(clips)
    print(f"found {n_clips} clip dirs under {src_dir}", flush=True)
    vids = [c[0] for c in clips]
    paths = [c[1] for c in clips]

    t0 = time.time()
    n_ok = n_none = n_err = 0
    tmp = OUT + ".part"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for vid, (a, b) in zip(vids, ex.map(_process_one, paths, chunksize=16)):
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
                if n_ok % 2500 == 0:
                    rate = n_ok / max(time.time() - t0, 1e-6)
                    print(f"progress src={source} ok={n_ok}/{n_clips} "
                          f"skip_none={n_none} err={n_err} rate={rate:.0f}clip/s", flush=True)
    os.replace(tmp, OUT)
    elapsed = time.time() - t0
    print(f"RESULT src={source} n_total={n_clips} n_ok={n_ok} n_skip_none={n_none} "
          f"n_err={n_err} elapsed_s={elapsed:.1f} rate={n_ok/max(elapsed,1e-6):.0f}clip/s "
          f"out={OUT}", flush=True)


if __name__ == "__main__":
    main()
