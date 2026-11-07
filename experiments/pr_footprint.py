#!/usr/bin/env python3
"""Experiment harness, X17: the footprint of one small perturbation on the H.264 motion field (strategy R4).

For the first N_CLIPS fold-0 attack-set clips per dataset of PIPE's readouts (task k handles items
[k * CHUNK, (k + 1) * CHUNK)), N_PATCH patches per clip (one frame, a SIDE x SIDE square at a random
position, every pixel moved by +-1 gray level with one sign per channel, as Square's proposals) are
encoded under each encoder configuration of CONFIGS: the canonical recipe C1 and variants that remove
one coupling of x264's decisions at a time (B-frames; macroblock-tree rate control and lookahead;
adaptive quantization and psycho-visual RD; CRF vs constant QP) and all of them. Per (clip, patch,
configuration): the macroblocks whose motion-field entry changed against the clean clip under the
same configuration, split into the patch's own frame (inside / upstream in raster order / downstream),
earlier and later frames, and their Chebyshev distance (in macroblocks) from the patch. One CSV row
per (clip, patch, configuration) to $OUT.

CODEC=mpeg4 measures the same footprint on STREAM's stage instead (MPEG-4 Part 2, q:v 1, one 12-frame
GOP of P-frames; phantom.stream): configuration "mpeg4_raw" compares each frame's decoded motion
vectors, "mpeg4_acc" the vectors accumulated back to the I-frame that STREAM-MV reads (CoViAR), both
on the 16 x 16 macroblock grid.
"""
from __future__ import annotations

import csv
import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from phantom import clips, codec, config
from phantom.io import private_tmp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pr_attack import work_list  # noqa: E402

VERSION = "1.1"
CONFIGS = {"c1": "", "no_bframes": "bframes=0", "no_mbtree": "no-mbtree=1:rc-lookahead=0",
           "no_aq_psy": "aq-mode=0:psy=0", "cqp": "qp=23",
           "decoupled": "bframes=0:no-mbtree=1:rc-lookahead=0:aq-mode=0:psy=0:qp=23"}
N_PATCH, SIDE = 40, 32
COLUMNS = ["dataset", "fold", "clip_id", "config", "patch", "frame", "row", "col", "n_changed", "n_inside",
           "n_upstream", "n_downstream", "n_earlier_frames", "n_later_frames", "n_far", "max_dist_same_frame",
           "frames_touched"]


def seed_for(*parts) -> int:
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def footprint(mv0: np.ndarray, mv: np.ndarray, t: int, r: int, c: int) -> dict:
    mb = config.MB
    changed = np.any(mv != mv0, axis=-1)                       # [T, G, G]
    g = changed.shape[1]
    rows, cols = range(r // mb, (r + SIDE - 1) // mb + 1), range(c // mb, (c + SIDE - 1) // mb + 1)
    first = min(rows) * g + min(cols)
    last = max(rows) * g + max(cols)
    tt, yy, xx = np.nonzero(changed)
    inside = (tt == t) & np.isin(yy, list(rows)) & np.isin(xx, list(cols))
    raster = yy * g + xx
    dy = np.maximum(0, np.maximum(min(rows) - yy, yy - max(rows)))
    dx = np.maximum(0, np.maximum(min(cols) - xx, xx - max(cols)))
    dist = np.maximum(dy, dx)
    same = tt == t
    return {"n_changed": int(changed.sum()), "n_inside": int(inside.sum()),
            "n_upstream": int((same & ~inside & (raster < first)).sum()),
            "n_downstream": int((same & ~inside & (raster > last)).sum()),
            "n_earlier_frames": int((tt < t).sum()), "n_later_frames": int((tt > t).sum()),
            "n_far": int(((same & (dist > 4)) | ~same).sum()),
            "max_dist_same_frame": int(dist[same].max()) if same.any() else 0,
            "frames_touched": int(len(np.unique(tt)))}


def mpeg4_fields(x: np.ndarray) -> dict:
    """STREAM's MPEG-4 stage: raw and accumulated motion vectors per pixel, grouped by macroblock
    into [T, G, G, MB * MB * 2] so that footprint() marks a macroblock changed when any of its
    pixels' vectors changed."""
    from phantom import stream
    bgr, motion, types = stream._bitstream(x)
    t_len, h, w = bgr.shape[:3]
    raw = np.zeros((t_len, h, w, 2), np.int32)
    for t, mvs in enumerate(motion):
        if mvs is None or not len(mvs):
            continue
        for bw, bh in sorted(set(zip(mvs["w"].tolist(), mvs["h"].tolist()))):
            m = mvs[(mvs["w"] == bw) & (mvs["h"] == bh)]
            oy, ox = np.mgrid[-(bh // 2):bh // 2, -(bw // 2):bw // 2]
            dx = m["dst_x"].astype(np.int64)[:, None, None] + ox
            dy = m["dst_y"].astype(np.int64)[:, None, None] + oy
            vx = np.broadcast_to((m["dst_x"].astype(np.int32) - m["src_x"])[:, None, None], dx.shape)
            vy = np.broadcast_to((m["dst_y"].astype(np.int32) - m["src_y"])[:, None, None], dx.shape)
            k = (dx >= 0) & (dx < w) & (dy >= 0) & (dy < h)
            raw[t, dy[k], dx[k], 0], raw[t, dy[k], dx[k], 1] = vx[k], vy[k]
    src = stream.accumulate(motion, types, h, w)
    yy, xx = np.mgrid[0:h, 0:w]
    acc = np.stack([xx - src[..., 0], yy - src[..., 1]], -1).astype(np.int32)
    g, mb = h // config.MB, config.MB

    def grid(a):
        return a.reshape(t_len, g, mb, g, mb, 2).transpose(0, 1, 3, 2, 4, 5).reshape(t_len, g, g, -1)
    return {"mpeg4_raw": grid(raw), "mpeg4_acc": grid(acc)}


def main() -> int:
    name, out = os.environ.get("PIPE", "mv_cnn"), os.environ["OUT"]
    task, chunk = int(os.environ.get("TASK_ID", "0")), int(os.environ.get("CHUNK", "5"))
    workers = int(os.environ.get("WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    n_clips = int(os.environ.get("N_CLIPS", "25"))
    items = work_list(name, [0], n_clips)[task * chunk:(task + 1) * chunk]
    mpeg4 = os.environ.get("CODEC", "h264") == "mpeg4"
    configs = ("mpeg4_raw", "mpeg4_acc") if mpeg4 else tuple(CONFIGS)
    print(f"EXP=pr_footprint version={VERSION} codec={'mpeg4' if mpeg4 else 'h264'} readouts={name} task={task} "
          f"clips={len(items)} patches={N_PATCH} side={SIDE} configs={list(configs)} workers={workers}", flush=True)
    meta = pd.read_csv("manifests/pr_folds.csv").set_index(["dataset", "clip_id"])
    pool = ThreadPoolExecutor(workers)
    rows = []
    for ds, fold, cid, _ in items:
        x0 = clips.load_clip(meta.loc[(ds, cid)].path)
        t_len, h, w, ch = x0.shape
        rng = np.random.default_rng(seed_for(ds, cid, "footprint"))
        patches = []
        for p in range(N_PATCH):
            t, r, c = int(rng.integers(t_len)), int(rng.integers(0, h - SIDE)), int(rng.integers(0, w - SIDE))
            sign = rng.choice([-1, 1], size=(1, 1, ch))
            x = x0.copy()
            x[t, r:r + SIDE, c:c + SIDE] = np.clip(x0[t, r:r + SIDE, c:c + SIDE].astype(np.int16) + sign, 0, 255)
            patches.append((t, r, c, x))
        if mpeg4:
            f0 = mpeg4_fields(x0)
            fp = list(pool.map(lambda pt: mpeg4_fields(pt[3]), patches))
        for cfg in configs:
            if mpeg4:
                mv0, fields = f0[cfg], [f[cfg] for f in fp]
            else:
                mv0 = codec.motion_field(x0, x264_extra=CONFIGS[cfg])
                fields = list(pool.map(lambda pt: codec.motion_field(pt[3], x264_extra=CONFIGS[cfg]), patches))
            for p, ((t, r, c, _), mv) in enumerate(zip(patches, fields)):
                rows.append({"dataset": ds, "fold": fold, "clip_id": cid, "config": cfg, "patch": p, "frame": t,
                             "row": r, "col": c, **footprint(mv0, mv, t, r, c)})
            sub = [x for x in rows if x["clip_id"] == cid and x["config"] == cfg]
            print(f"RESULT clip={cid} config={cfg} median_changed={np.median([x['n_changed'] for x in sub]):.0f} "
                  f"share_upstream_or_earlier={np.mean([x['n_upstream'] + x['n_earlier_frames'] > 0 for x in sub]):.2f} "
                  f"median_far={np.median([x['n_far'] for x in sub]):.0f}", flush=True)
    pool.shutdown()
    tmp = private_tmp(out)
    with open(tmp, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=COLUMNS)
        wr.writeheader()
        wr.writerows(rows or [{"dataset": "empty"}])
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
