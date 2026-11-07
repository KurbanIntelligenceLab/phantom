#!/usr/bin/env python3
"""STREAM-MV's own input for a figure: the MPEG-4 Part 2 motion vectors of a clip and of its saved Square
evasion. ROW picks a row of experiments/render_list.csv (pipe, dataset, clip); the evasion is
$DATA_DIR/phantom/adv/<dataset>/<pipe>/square/<clip>.npz. Both clips are encoded and decoded exactly as STREAM's
loader does (phantom.stream). Saved next to $OUT as mv_field.npz: per version (clean, zo) the per-frame block
vectors on an 8 px grid (blk_*: T x H/8 x W/8 x 3 float32 = dx, dy in pixels, 1 where the block has a vector) and
the accumulated vectors the network reads (acc_*: T x H x W x 2 int16, x - src); also the pixels the evasion
changed per frame (touched) and the 8 test positions. One CSV row per frame to $OUT."""
from __future__ import annotations

import csv
import os
import sys

import numpy as np
import pandas as pd

from phantom import clips, config, stream
from phantom.io import private_tmp

VERSION = "1.0"
COLUMNS = ["clip_id", "frame", "type", "test_position", "touched_px", "blocks", "blocks_changed", "acc_px_changed"]


def blocks(mvs, h, w, cell=8):
    """dx, dy (pixels, dst minus src) and presence, on a grid of cell x cell blocks."""
    g = np.zeros((h // cell, w // cell, 3), np.float32)
    if mvs is None:
        return g
    for m in mvs:
        bw, bh = int(m["w"]), int(m["h"])
        x0, y0 = int(m["dst_x"]) - bw // 2, int(m["dst_y"]) - bh // 2
        sc = float(m["motion_scale"]) or 1.0
        dx, dy = -float(m["motion_x"]) / sc, -float(m["motion_y"]) / sc   # motion_* points from dst to src
        c0, c1 = max(x0 // cell, 0), min((x0 + bw) // cell, w // cell)
        r0, r1 = max(y0 // cell, 0), min((y0 + bh) // cell, h // cell)
        g[r0:r1, c0:c1] = (dx, dy, 1.0)
    return g


def main() -> int:
    out, row_k = os.environ["OUT"], int(os.environ["ROW"])
    row = pd.read_csv("experiments/render_list.csv").iloc[row_k]
    meta = pd.read_csv("manifests/pr_folds.csv").set_index(["dataset", "clip_id"])
    x0 = clips.load_clip(meta.loc[(row.dataset, row.clip_id)].path)
    delta = np.load(os.path.join(config.data_dir(), "phantom", "adv", row.dataset, row["pipe"], "square",
                                 f"{row.clip_id}.npz"))["delta"].astype(np.int16)
    x_zo = np.clip(x0.astype(np.int16) + delta, 0, 255).astype(np.uint8)
    T, H, W = x0.shape[:3]
    print(f"EXP=stream_mv_field version={VERSION} row={row_k} pipe={row['pipe']} dataset={row.dataset} "
          f"clip={row.clip_id} frames={T} size={H}x{W}", flush=True)
    res = {}
    for k, u in (("clean", x0), ("zo", x_zo)):
        bgr, motion, types = stream._bitstream(u)
        src = stream.accumulate(motion, types, *bgr.shape[1:3])
        yy, xx = np.mgrid[0:H, 0:W]
        acc = np.stack([xx[None] - src[..., 0], yy[None] - src[..., 1]], -1).astype(np.int16)
        has = stream.has_motion(motion)
        acc[~has] = 0                                            # the loader leaves these frames at zero
        res[k] = dict(blk=np.stack([blocks(m, H, W) for m in motion]), acc=acc, types=types)
    touched = (delta != 0).any(-1).reshape(T, -1).sum(1)
    tests = set(stream.test_positions(T))
    rows = []
    for t in range(T):
        a, b = res["clean"]["blk"][t], res["zo"]["blk"][t]
        rows.append({"clip_id": row.clip_id, "frame": t, "type": res["clean"]["types"][t],
                     "test_position": int(t in tests), "touched_px": int(touched[t]),
                     "blocks": int(a[..., 2].sum()), "blocks_changed": int((a != b).any(-1).sum()),
                     "acc_px_changed": int((res["clean"]["acc"][t] != res["zo"]["acc"][t]).any(-1).sum())})
        print("RESULT " + " ".join(f"{k}={v}" for k, v in rows[-1].items() if k != "clip_id"), flush=True)
    path = os.path.join(os.path.dirname(out), "mv_field.npz")
    tmp = private_tmp(path, ".npz")
    np.savez_compressed(tmp, blk_clean=res["clean"]["blk"], blk_zo=res["zo"]["blk"], acc_clean=res["clean"]["acc"],
                        acc_zo=res["zo"]["acc"], touched=touched, test_positions=np.array(sorted(tests)),
                        types=np.array(res["clean"]["types"]))
    os.replace(tmp, path)
    tmp = private_tmp(out)
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
