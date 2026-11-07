#!/usr/bin/env python3
"""Re-extract 13-d codec-MV features from the CANONICAL clips (matched cell).

The clean-baseline codec-MV was validated on the pre-extracted MVs (LOGO-OOD 0.818);
this re-extracts MVs from OUR canonical_v1 clips (mv-extractor / PyAV export_mvs) so the
codec-MV channel reads the byte-identical canonical clips the deep detectors and the
attack re-encode use. target_frames=7 (the equalized temporal window). Array job:
task k does rows[TASK_ID::NSHARDS] of $MANIFEST (canonical_manifest.csv).

Writes a CSV shard ($OUT): [video_id, generator, is_real, n_frames_analyzed, <13 feats>].
"""
from __future__ import annotations
import os, sys, csv, time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.getcwd(), "src"))
sys.path.insert(0, os.path.join(os.getcwd(), "third_party", "mv-extractor"))
sys.path.insert(0, os.path.join(os.getcwd(), "third_party", "vidaudit"))

from mv_extractor.parse import extract_motion_vectors  # noqa: E402
from vidaudit.features import FEATURE_NAMES, extract_features  # noqa: E402

_TF = os.environ.get("TARGET_FRAMES", "7")
TARGET_FRAMES = int(_TF) if _TF.strip() else None


def _process_one(args):
    vid, gen, is_real, mp4 = args
    try:
        mv = extract_motion_vectors(mp4, mb=16)
    except Exception as e:
        return (vid, gen, is_real, "ERR", f"extract: {e}")
    try:
        d = extract_features(mv, target_frames=TARGET_FRAMES)
    except Exception as e:
        return (vid, gen, is_real, "ERR", f"feat: {e}")
    if d is None:
        return (vid, gen, is_real, None, None)
    return (vid, gen, is_real, int(d.get("n_frames_analyzed", 0)),
            [float(d[k]) for k in FEATURE_NAMES])


def main():
    import pandas as pd
    MANIFEST = os.environ.get("MANIFEST", "manifests/canonical_manifest.csv")
    OUT = os.environ["OUT"]
    TASK_ID = int(os.environ.get("TASK_ID", "0"))
    NSHARDS = int(os.environ.get("NSHARDS", "1"))
    N_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))

    df = pd.read_csv(MANIFEST)
    # accept either column name for the canonical clip path
    path_col = "canonical_mp4_path" if "canonical_mp4_path" in df.columns else "mp4_path"
    shard = df.iloc[TASK_ID::NSHARDS].reset_index(drop=True)
    print(f"EXP=extract_mv_canonical version=1.1 task={TASK_ID}/{NSHARDS} "
          f"shard_rows={len(shard)} path_col={path_col} target_frames={TARGET_FRAMES} "
          f"workers={N_WORKERS}", flush=True)
    items = [(str(r["video_id"]), str(r["generator"]), int(r["is_real"]), str(r[path_col]))
             for _, r in shard.iterrows()]

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    header = ["video_id", "generator", "is_real", "n_frames_analyzed"] + FEATURE_NAMES
    t0 = time.time(); n_ok = n_none = n_err = 0; errs = []
    tmp = OUT + ".part"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            for vid, gen, isr, a, b in ex.map(_process_one, items, chunksize=8):
                if a == "ERR":
                    n_err += 1
                    if len(errs) < 5:
                        errs.append(f"{vid}: {b}")
                    continue
                if a is None:
                    n_none += 1
                    continue
                w.writerow([vid, gen, isr, a] + b)
                n_ok += 1
                if n_ok % 1000 == 0:
                    f.flush()
                    print(f"progress task={TASK_ID} ok={n_ok}/{len(shard)} none={n_none} "
                          f"err={n_err} rate={n_ok/max(time.time()-t0,1e-6):.1f}/s", flush=True)
    os.replace(tmp, OUT)
    for e in errs:
        print(f"ERR {e}", flush=True)
    print(f"RESULT task={TASK_ID} shard={len(shard)} ok={n_ok} none={n_none} err={n_err} "
          f"elapsed_s={time.time()-t0:.1f} out={OUT}", flush=True)


if __name__ == "__main__":
    main()
