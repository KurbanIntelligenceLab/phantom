#!/usr/bin/env python3
"""Encoder settings outside the canonical stage, for the four motion-vector pipelines (USENIX plan U6: E1, E3).

Two modes (env MODE), one CSV row per (clip, family, setting) to $OUT; task k takes clips [k * CHUNK, (k + 1) * CHUNK)
of the work list (the first N_CLIPS fold-0 attack-set clips per benchmark).

  transfer  The platform's settings are unknown to the attacker. Every stored fold-0 evasion of the families in env
            FAMILIES (default square,simba; int8 deltas at $DATA_DIR/phantom/adv/<ds>/<pipe>/<family>/<clip>.npz) is
            rebuilt, re-verified at the canonical settings, and re-scored with its clean clip under the platform grid:
            for H.264 the 30 settings of experiments/encoder_transfer.py, for MPEG-4 Part 2 (STREAM-MV) quantizer
            {1, 2, 4, 8} x motion-search range {auto, 16, 32} x macroblock decision {default, rd}.
  choice    The platform parses the uploaded stream instead of re-encoding it, so the attacker picks the encoder's
            settings (bitstream forgery with a standard encoder). Each clean flagged clip is scored under the attacker
            grid, and each setting's decoded clip is compared with the source (PSNR, size in bytes): for H.264 the
            motion search {dia, hex, umh, esa} x sub-pixel refinement {0, 7} x range {4, 16, 64} x CRF {18, 28}; for
            MPEG-4 Part 2 the motion search {zero, epzs, xone} x quantizer {1, 2, 4} x range {auto, 4, 64} x
            macroblock decision {default, rd}. "zero" writes all-zero motion vectors.

Env GRID=canonical keeps only the canonical row of transfer mode: with FAMILIES=square@replica it scores, on the
detector itself, the evasions that the attack found on the attacker's replica (transfer from a replica).

    MODE=choice PIPE=stream_mv N_CLIPS=200 CHUNK=4 python experiments/encoder_settings.py
"""
from __future__ import annotations

import csv
import itertools
import json
import os
import sys
import tempfile
import time

import numpy as np
import pandas as pd

from phantom import clips, codec, config, pipelines, stream
from phantom.io import job_json, private_tmp
from phantom.readout import load_readout

VERSION = "1.1"
H264 = ("codec_mv", "mv_cnn", "mv_mobile")
H264_CANON = {"crf": 23, "preset": "medium", "merange": 16}
H264_PLATFORM = [{"crf": c, "merange": m, "preset": p} for c, m, p in
                 itertools.product((18, 23, 28, 33, 38), (16, 32), ("ultrafast", "medium", "veryslow"))]
H264_CHOICE = [{"crf": c, "preset": "medium", "merange": r, "x264_extra": f"me={me}:subme={sm}"} for me, sm, r, c in
               itertools.product(("dia", "hex", "umh", "esa"), (0, 7), (4, 16, 64), (18, 28))]
MPEG4_CANON = {"q": 1}
MPEG4_PLATFORM = [{"q": q, **({"me_range": r} if r else {}), **({"mbd": m} if m else {})} for q, r, m in
                  itertools.product((1, 2, 4, 8), (None, 16, 32), (None, "rd"))]
MPEG4_CHOICE = [{"motion_est": me, "q": q, **({"me_range": r} if r else {}), **({"mbd": m} if m else {})}
                for me, q, r, m in itertools.product(("zero", "epzs", "xone"), (1, 2, 4), (None, 4, 64), (None, "rd"))]
COLUMNS = ["status", "dataset", "fold", "clip_id", "generator", "pipe", "mode", "family", "tau", "canonical_score",
           "verified", "setting", "score", "clean_score", "psnr", "bytes", "seconds"]


def work_list(pipe: str, n_clips) -> list:
    with open(job_json(f"pr_readouts_{pipe}")) as f:
        doc = json.load(f)
    items = []
    for ds in sorted(doc["datasets"]):
        r = doc["datasets"][ds]["folds"]["0"]
        items += [(ds, cid, r) for cid in r["attack_set"][:n_clips]]
    return items


def score_at(pipe, readout, u8, setting) -> float:
    """The detector's score when it parses the stream encoded with `setting` (canonical when empty)."""
    try:
        rep = stream.realize(u8, **setting) if pipe.name == "stream_mv" else codec.motion_field(u8, **setting)
    except (codec.EncodeError, RuntimeError) as e:     # rare, input-specific; the setting is skipped for this clip
        print(f"WARNING encode failed at {setting}: {e}", flush=True)
        return float("nan")
    f = pipe.from_prepared(rep)
    return float(readout.score(f)[0]) if f is not None else float("nan")


def quality_at(pipe_name, u8, setting) -> tuple:
    """(PSNR of the decoded stream against the source in dB, stream size in bytes) for `setting`."""
    import av
    with tempfile.TemporaryDirectory(prefix="phantom_settings_", dir=os.environ.get("TMPDIR")) as d:
        try:
            if pipe_name == "stream_mv":
                path = stream.encode(u8, os.path.join(d, "c.m4v"), **setting)
                bgr, _, _ = stream.decode(path)
                dec = bgr[..., ::-1]
            else:
                path = codec.encode(u8, os.path.join(d, "c.mp4"), **setting)
                with av.open(path) as c:
                    dec = np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
        except (codec.EncodeError, RuntimeError, OSError) as e:
            print(f"WARNING quality failed at {setting}: {e}", flush=True)
            return float("nan"), float("nan")
        size = os.path.getsize(path)
    if dec.shape != u8.shape:
        return float("nan"), float(size)
    mse = float(((dec.astype(np.float64) - u8.astype(np.float64)) ** 2).mean())
    return (float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)), float(size)


def main() -> int:
    name, out, mode = os.environ["PIPE"], os.environ["OUT"], os.environ.get("MODE", "transfer")
    if name not in H264 + ("stream_mv",) or mode not in ("transfer", "choice"):
        raise ValueError("PIPE must be a motion-vector pipeline and MODE transfer or choice")
    task, chunk = int(os.environ.get("TASK_ID", "0")), int(os.environ.get("CHUNK", "4"))
    n_clips = int(os.environ["N_CLIPS"]) if os.environ.get("N_CLIPS") else None
    families = os.environ.get("FAMILIES", "square,simba").split(",") if mode == "transfer" else ["clean"]
    mpeg4 = name == "stream_mv"
    canon = MPEG4_CANON if mpeg4 else H264_CANON
    grid = (MPEG4_PLATFORM if mpeg4 else H264_PLATFORM) if mode == "transfer" else (MPEG4_CHOICE if mpeg4 else H264_CHOICE)
    if os.environ.get("GRID") == "canonical":      # only the canonical row: transfer from the replica (E1, 2026-11-03)
        grid = []
    pipe = pipelines.get(name)
    items = work_list(name, n_clips)[task * chunk:(task + 1) * chunk]
    print(f"EXP=encoder_settings version={VERSION} mode={mode} pipe={name} task={task} clips={len(items)} "
          f"families={families} settings={len(grid)}", flush=True)
    meta = pd.read_csv("manifests/pr_folds.csv").set_index(["dataset", "clip_id"])
    part = private_tmp(out)
    with open(part, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        if not items:
            w.writerow({"status": "empty", "pipe": name, "mode": mode})
        for i, (ds, cid, r) in enumerate(items):
            t0 = time.perf_counter()
            readout, tau = load_readout(r["readout"]), float(r["tau"])
            if hasattr(pipe, "use"):
                pipe.use(ds, 0)
            row = meta.loc[(ds, cid)]
            x0 = clips.load_clip(row.path)
            base = {"dataset": ds, "fold": 0, "clip_id": cid, "generator": row.generator, "pipe": name, "mode": mode,
                    "tau": tau}
            if mode == "choice":
                canon_clean = score_at(pipe, readout, x0, {})
                for s in grid:
                    psnr, size = quality_at(name, x0, s)
                    w.writerow({**base, "status": "ok", "family": "clean", "canonical_score": canon_clean,
                                "setting": json.dumps(s, sort_keys=True), "score": score_at(pipe, readout, x0, s),
                                "psnr": psnr, "bytes": size, "seconds": round(time.perf_counter() - t0, 1)})
                fh.flush()
                print(f"RESULT mode=choice pipe={name} dataset={ds} clip={cid} canonical={canon_clean:.4g} tau={tau:.4g}",
                      flush=True)
            else:
                clean = {json.dumps(s, sort_keys=True): score_at(pipe, readout, x0, s) for s in grid}
                canon_clean = clean.get(json.dumps(canon, sort_keys=True), score_at(pipe, readout, x0, {}))
                for fam in families:
                    path = os.path.join(config.data_dir(), "phantom", "adv", ds, name, fam, f"{cid}.npz")
                    b = {**base, "family": fam}
                    if not os.path.exists(path):
                        w.writerow({**b, "status": "no_delta"})
                        continue
                    delta = np.load(path)["delta"].astype(np.int16)
                    if delta.shape != x0.shape:
                        w.writerow({**b, "status": "shape_mismatch"})
                        continue
                    xa = np.clip(x0.astype(np.int16) + delta, 0, 255).astype(np.uint8)
                    canon_adv = score_at(pipe, readout, xa, {})
                    verified = int(canon_clean >= tau > canon_adv)       # an evasion at the canonical settings
                    w.writerow({**b, "status": "ok", "setting": "canonical", "canonical_score": canon_clean,
                                "verified": verified, "score": canon_adv, "clean_score": canon_clean})
                    for key, s in ((json.dumps(s, sort_keys=True), s) for s in grid):
                        w.writerow({**b, "status": "ok", "canonical_score": canon_clean, "verified": verified,
                                    "setting": key, "score": score_at(pipe, readout, xa, s),
                                    "clean_score": clean[key], "seconds": round(time.perf_counter() - t0, 1)})
                    fh.flush()
                    print(f"RESULT mode=transfer pipe={name} dataset={ds} clip={cid} family={fam} verified={verified}",
                          flush=True)
            print(f"progress {i + 1}/{len(items)} clips", flush=True)
    os.replace(part, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
