#!/usr/bin/env python3
"""Experiment harness, stage 0: inventory of every canonical clip of both benchmarks.

Reads container metadata only (no decoding) so the split builder can decide which clips cover
T frames at 8 fps. Task k of NSHARDS probes rows[k::NSHARDS] of the union of
  * GenVidBench Pair1 canonical clips (manifests/canonical_manifest.csv, 8 fps, 512^2)
  * AIGVDBench canonical clips ($DATA_DIR/aigvd_canonical/<generator>/<generator>__<base>.mp4)
and writes one CSV shard to $OUT with columns COLUMNS.

prompt_key groups clips rendered from the same prompt: the UUID part of a GenVidBench id
(shared across its generators) and the base name of an AIGVDBench file (shared across all of
its generators). Splits are grouped by it to prevent prompt leakage.
"""
from __future__ import annotations

import csv
import glob
import os
import sys
import time

import pandas as pd

from phantom import clips, config
from phantom.io import private_tmp

COLUMNS = ["dataset", "clip_id", "generator", "label", "path", "prompt_key",
           "n_frames", "fps", "duration", "width", "height", "covers_t", "error"]
AIGVD_REAL = "Real"
VERSION = "1.0"


def gvb_rows():
    man = pd.read_csv("manifests/canonical_manifest.csv")
    for r in man.itertuples(index=False):
        yield ("gvb", r.video_id, r.generator, int(1 - int(r.is_real)), r.canonical_mp4_path,
               r.video_id.split("-", 1)[1])


def aigvd_rows(data_dir: str):
    """One row per distinct (generator, base name). The directory holds files named
    `<gen>__<base>.mp4` and, from a first run that predates the generator prefix, some bare
    `<base>.mp4`; both encode the same source clip with the same recipe. Prefer the prefixed file,
    keep a bare file only when it has no prefixed twin, and report the counts."""
    root = os.path.join(data_dir, "aigvd_canonical")
    gens = sorted(os.listdir(root))
    for gen in gens:
        prefixed, bare = {}, {}
        for p in sorted(glob.glob(os.path.join(root, gen, "*.mp4"))):
            stem = os.path.splitext(os.path.basename(p))[0]
            if stem.startswith(gen + "__"):
                prefixed[stem[len(gen) + 2:]] = p
            elif any(stem.startswith(o + "__") for o in gens if o != gen):
                raise AssertionError(f"{p} carries another generator's prefix")
            else:  # base names may themselves contain "__" (e.g. "A__Yx4TTJTg_1_0to503")
                bare[stem] = p
        orphans = {b: p for b, p in bare.items() if b not in prefixed}
        print(f"aigvd {gen}: prefixed={len(prefixed)} bare={len(bare)} "
              f"bare_without_twin={len(orphans)}", flush=True)
        for base, p in sorted({**orphans, **prefixed}.items()):
            yield ("aigvd", f"{gen}__{base}", gen, int(gen != AIGVD_REAL), p, base)


def main() -> None:
    task, nshards = int(os.environ["TASK_ID"]), int(os.environ["NSHARDS"])
    out = os.environ["OUT"]
    rows = list(gvb_rows()) + list(aigvd_rows(config.data_dir()))
    shard = rows[task::nshards]
    print(f"EXP=pr_inventory version={VERSION} task={task}/{nshards} total={len(rows)} "
          f"shard={len(shard)} T={config.T} fps={config.FPS}", flush=True)
    t0, n_err, n_cover = time.time(), 0, 0
    tmp = private_tmp(out)
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for i, (ds, cid, gen, label, path, key) in enumerate(shard):
            try:
                m = clips.probe(path)
                cover = clips.frames_at_fps(m["n_frames"], m["fps"])
                w.writerow([ds, cid, gen, label, path, key, m["n_frames"], m["fps"], m["duration"],
                            m["width"], m["height"], int(cover), ""])
                n_cover += int(cover)
            except Exception as e:  # recorded, never silently dropped
                n_err += 1
                w.writerow([ds, cid, gen, label, path, key, 0, "", "", "", "", 0,
                            f"{type(e).__name__}: {str(e)[:100]}"])
            if (i + 1) % 2000 == 0:
                print(f"progress {i + 1}/{len(shard)} covers_t={n_cover} errors={n_err}", flush=True)
    os.replace(tmp, out)
    print(f"RESULT exp=pr_inventory task={task} rows={len(shard)} covers_t={n_cover} "
          f"errors={n_err} elapsed_s={time.time() - t0:.1f}", flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
