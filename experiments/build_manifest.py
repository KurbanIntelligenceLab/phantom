#!/usr/bin/env python3
"""Build a matched clip manifest for GenVidBench Pair1: each clip's mp4 (for the
deep/appearance/motion detectors and the pixel-space attacks) paired with its
pre-extracted MV .npy (codec-MV channel). Single cluster task; discovers the mp4
layout itself (single- or double-nested under <src>), so no layout assumption.

Writes results/manifests/pair1_matched.csv with columns:
    video_id, generator, label, is_real, mp4_path, mv_path
(the schema vidaudit's `run.py extract --manifest` consumes, plus mv_path).
Only clips present in BOTH modalities are kept, so every substrate is compared on
the identical clip set (needed for a fair cost-to-evade comparison, E2).

Prints per-source matched / mp4-only / mv-only counts (the machine-readable record
is the CSV; $OUT gets a small summary CSV too).
"""
from __future__ import annotations
import os, sys, csv, glob, json

sys.path.insert(0, os.path.join(os.getcwd(), "src"))
from auditrobust.mv_io import iter_clip_npys, is_real_source  # noqa: E402

DATA = os.environ["DATA_DIR"]
OUT = os.environ["OUT"]                      # summary shard
SOURCES = ["ms", "pika", "t2vz", "vc2", "vript"]
MANIFEST = "results/manifests/pair1_matched.csv"


def find_mp4s(src_video_dir):
    """video_id -> mp4_path under <src> (handles <src>/*.mp4 and <src>/<src>/*.mp4
    and any deeper nesting)."""
    out = {}
    for p in glob.glob(os.path.join(src_video_dir, "**", "*.mp4"), recursive=True):
        vid = os.path.splitext(os.path.basename(p))[0]
        out.setdefault(vid, p)
    return out


os.makedirs(os.path.dirname(MANIFEST), exist_ok=True)
os.makedirs(os.path.dirname(OUT), exist_ok=True)

print("EXP=build_manifest version=1.0", flush=True)
rows = []
summary = []
for src in SOURCES:
    is_real = is_real_source(src)
    mv_dir = os.path.join(DATA, "GenVidBench", "Pair1_mv", src)
    vid_dir = os.path.join(DATA, "GenVidBench", "Pair1", src)
    mvs = {vid: p for vid, p in iter_clip_npys(mv_dir)}
    mp4s = find_mp4s(vid_dir)
    matched = sorted(set(mvs) & set(mp4s))
    for vid in matched:
        rows.append([vid, src, 1 - is_real, is_real, mp4s[vid], mvs[vid]])
    rec = dict(source=src, is_real=is_real, n_mv=len(mvs), n_mp4=len(mp4s),
               n_matched=len(matched), mv_only=len(set(mvs) - set(mp4s)),
               mp4_only=len(set(mp4s) - set(mvs)))
    summary.append(rec)
    print(f"src={src} n_mv={rec['n_mv']} n_mp4={rec['n_mp4']} matched={rec['n_matched']} "
          f"mv_only={rec['mv_only']} mp4_only={rec['mp4_only']}", flush=True)

with open(MANIFEST, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["video_id", "generator", "label", "is_real", "mp4_path", "mv_path"])
    w.writerows(rows)

with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["source", "is_real", "n_mv", "n_mp4", "n_matched", "mv_only", "mp4_only"])
    for r in summary:
        w.writerow([r["source"], r["is_real"], r["n_mv"], r["n_mp4"], r["n_matched"],
                    r["mv_only"], r["mp4_only"]])

total = len(rows)
print(f"RESULT total_matched={total} manifest={MANIFEST}", flush=True)
print("SUMMARY " + json.dumps(summary), flush=True)
