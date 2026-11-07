#!/usr/bin/env python3
"""P1 canonical re-encode of the matched cell (the paper's C1 control + the attack
threat model's defender transform).

Every clip (real and generated) is pushed through ONE fixed H.264 recipe so codec
fingerprints are normalized away before any feature is extracted, and so the codec-MV,
deep, and attack pipelines all read byte-identical canonical clips. Recipe = the
mv-extractor "reference pipeline": libx264 CRF23, GOP12, 8 fps, main profile,
scale=512:512 (the square the reference uses). Output lives in $DATA_DIR/canonical_v1
(data stays remote). Resumable (skips existing); process-pool parallel over clips.

Array job: task k re-encodes rows[TASK_ID::NSHARDS] of $MANIFEST. Writes a shard CSV
($OUT) of [video_id, generator, is_real, canonical_mp4_path] for building the canonical
manifest.
"""
from __future__ import annotations
import os, sys, csv, time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.getcwd(), "third_party", "mv-extractor"))
from mv_extractor.reencode import reencode  # noqa: E402

DATA = os.environ["DATA_DIR"]
MANIFEST = os.environ.get("MANIFEST", "manifests/matched_cell.csv")
OUT = os.environ["OUT"]
TASK_ID = int(os.environ.get("TASK_ID", "0"))
NSHARDS = int(os.environ.get("NSHARDS", "1"))
N_WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
CANON = os.path.join(DATA, os.environ.get("CANON_DIR", "canonical_v1"))
# Recipe knobs (env-overridable). Default v2 = scale-only normalization: rescale to
# 512x512 but KEEP source fps (FPS=0) and use a large GOP (no forced keyframes), so the
# native frame count / GOP structure is preserved. v1's FPS=8 resampling created
# static/duplicate frames on short clips (t2vz 8->16) -> fewer motion frames -> 60% rejected.
GOP = int(os.environ.get("GOP", "250"))
FPS = float(os.environ.get("FPS", "0"))
PROFILE = os.environ.get("PROFILE", "main")


def _canon_one(args):
    vid, gen, is_real, src = args
    dst = os.path.join(CANON, gen, f"{vid}.mp4")
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return (vid, gen, is_real, dst, "cached")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        reencode(src, dst, resolution=(512, 512), crf=23, gop=GOP, fps=FPS, profile=PROFILE)
        return (vid, gen, is_real, dst, "ok")
    except Exception as e:
        return (vid, gen, is_real, dst, f"ERR:{e}")


def main():
    import pandas as pd
    df = pd.read_csv(MANIFEST)
    shard = df.iloc[TASK_ID::NSHARDS].reset_index(drop=True)
    print(f"EXP=canonicalize version=1.0 task={TASK_ID}/{NSHARDS} manifest={MANIFEST} "
          f"shard_rows={len(shard)} workers={N_WORKERS} out_dir={CANON}", flush=True)
    items = [(str(r.video_id), str(r.generator), int(r.is_real), str(r.mp4_path))
             for r in shard.itertuples()]

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    t0 = time.time(); n_ok = n_cache = n_err = 0
    err_samples = []
    tmp = OUT + ".part"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "generator", "is_real", "canonical_mp4_path", "status"])
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            for i, (vid, gen, isr, dst, status) in enumerate(ex.map(_canon_one, items, chunksize=4)):
                if status == "ok":
                    n_ok += 1
                elif status == "cached":
                    n_cache += 1
                else:
                    n_err += 1
                    if len(err_samples) < 5:
                        err_samples.append(f"{vid}: {status}")
                # write EVERY row with its status (so errors are visible after a pull)
                w.writerow([vid, gen, isr, dst, status])
                if (n_ok + n_cache) % 200 == 0:
                    f.flush()
                    rate = (n_ok + n_cache) / max(time.time() - t0, 1e-6)
                    print(f"progress task={TASK_ID} done={n_ok+n_cache}/{len(shard)} "
                          f"ok={n_ok} cache={n_cache} err={n_err} rate={rate:.1f}/s", flush=True)
    os.replace(tmp, OUT)
    for e in err_samples:
        print(f"ERR {e}", flush=True)
    print(f"RESULT task={TASK_ID} shard={len(shard)} ok={n_ok} cached={n_cache} "
          f"err={n_err} elapsed_s={time.time()-t0:.1f} out={OUT}", flush=True)


if __name__ == "__main__":
    main()
