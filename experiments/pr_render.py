#!/usr/bin/env python3
"""Experiment harness, qualitative figures (Fig. 1 a-c, Fig. S3): render clean / first-order / zeroth-order
versions of the clips listed in experiments/render_list.csv (chosen by rule in the analysis: Square
evades, PGD through S3 does not at 8/255; median Square query count; teaser clips also have p = 0).

Task k renders row k: the clean clip; PGD through S3 at 8/255, recomputed (fixed seed); the saved
fold-0 Square evasion ($DATA_DIR/phantom/adv/...). Each version is realized, scored, and its canonical
motion field parsed. Saved next to the shard as render_<k>.npz: the frame carrying the largest Square
change and a frame the perturbation did not touch (if its motion field changed anyway), for all three
versions, plus the three motion fields; one CSV row (scores, distances, changed blocks) to $OUT.
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np
import pandas as pd

from phantom import clips, codec, config, pipelines
from phantom.attacks import FAMILIES, Target
from phantom.io import private_tmp
from phantom.readout import load_readout
from phantom.surrogates import attach_s3, attach_s3cal, attach_stream_flow

VERSION = "1.2"   # 1.2: STREAM-MV through its RAFT proxy; also PGD at 1/255 (fo1); no H.264 field for MPEG-4 pipes
COLUMNS = ["task", "role", "pipe", "dataset", "fold", "clip_id", "generator", "tau", "score_clean", "score_fo",
           "score_zo", "linf_fo", "linf_zo", "t_show", "t_untouched", "blocks_changed_zo", "blocks_changed_untouched"]


def main() -> int:
    out, task = os.environ["OUT"], int(os.environ.get("TASK_ID", "0"))
    row = pd.read_csv("experiments/render_list.csv").iloc[task]
    pipe = pipelines.get(row["pipe"])
    if hasattr(pipe, "use"):
        pipe.use(row.dataset, int(row.fold))
    with open(f"results/pr_readouts_{row["pipe"]}/sh_0000.json") as f:
        r = json.load(f)["datasets"][row.dataset]["folds"][str(int(row.fold))]
    readout, tau = load_readout(r["readout"]), float(r["tau"])
    meta = pd.read_csv("manifests/pr_folds.csv").set_index(["dataset", "clip_id"])
    x0_u8 = clips.load_clip(meta.loc[(row.dataset, row.clip_id)].path)
    print(f"EXP=pr_render version={VERSION} task={task} role={row.role} pipe={row["pipe"]} clip={row.clip_id}", flush=True)
    delta = np.load(os.path.join(config.data_dir(), "phantom", "adv", row.dataset, row["pipe"], "square",
                                 f"{row.clip_id}.npz"))["delta"].astype(np.int16)
    x_zo = np.clip(x0_u8.astype(np.int16) + delta, 0, 255).astype(np.uint8)
    if pipe.kind == "domain_changing":                  # MV-CNN reads signed vectors: the corrected proxy
        {"mv_cnn": attach_s3cal, "stream_mv": attach_stream_flow}.get(row["pipe"], attach_s3)(pipe, x0_u8)
    target = Target(pipe, readout, tau, x0_u8)
    res = FAMILIES["pgd"](target, 8 / 255, rng=np.random.default_rng(0))
    x_fo = clips.realize(res.x if res.x is not None else target.x0)
    res1 = FAMILIES["pgd"](target, 1 / 255, rng=np.random.default_rng(0))       # 1.2: the same attack at 1/255
    x_fo1 = clips.realize(res1.x if res1.x is not None else target.x0)
    scores = {k: target.verify(clips.to_tensor(u).to(target.x0))
              for k, u in (("clean", x0_u8), ("fo", x_fo), ("zo", x_zo), ("fo1", x_fo1))}
    target.close()
    h264 = row["pipe"] not in ("stream", "stream_mv")     # the H.264 field means nothing for MPEG-4 Part 2 pipes
    mv = {k: (codec.motion_field(u) if h264 else np.zeros((len(x0_u8), 1, 1, 5), np.int16))
          for k, u in (("clean", x0_u8), ("fo", x_fo), ("zo", x_zo))}
    touched = np.abs(delta).reshape(len(delta), -1).sum(1)
    t_show = int(np.argmax(touched))
    changed = [bool((mv["zo"][t] != mv["clean"][t]).any()) for t in range(len(mv["clean"]))]
    untouched = [t for t in range(len(touched)) if touched[t] == 0 and changed[t]]
    t_un = untouched[0] if untouched else -1
    frames = [t_show] + ([t_un] if t_un >= 0 else [])
    path = os.path.join(os.path.dirname(out), f"render_{task:02d}.npz")
    tmp = private_tmp(path, ".npz")
    np.savez_compressed(tmp, frames=np.array(frames), clean=x0_u8[frames], fo=x_fo[frames], zo=x_zo[frames],
                        fo1=x_fo1[frames], mv_clean=mv["clean"], mv_fo=mv["fo"], mv_zo=mv["zo"], tau=tau,
                        scores=np.array([scores[k][0] for k in ("clean", "fo", "zo")]), score_fo1=scores["fo1"][0])
    os.replace(tmp, path)
    blocks = lambda t: int((mv["zo"][t][..., :2] != mv["clean"][t][..., :2]).any(-1).sum())
    rec = {"task": task, "role": row.role, "pipe": row["pipe"], "dataset": row.dataset, "fold": int(row.fold),
           "clip_id": row.clip_id, "generator": row.generator, "tau": tau, "score_clean": scores["clean"][0],
           "score_fo": scores["fo"][0], "score_zo": scores["zo"][0], "linf_fo": scores["fo"][1],
           "linf_zo": scores["zo"][1], "t_show": t_show, "t_untouched": t_un,
           "blocks_changed_zo": sum(blocks(t) for t in range(len(mv["clean"]))),
           "blocks_changed_untouched": blocks(t_un) if t_un >= 0 else 0}
    print("RESULT " + " ".join(f"{k}={v}" for k, v in rec.items()), flush=True)
    tmp = private_tmp(out)
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerow(rec)
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
