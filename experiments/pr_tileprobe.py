#!/usr/bin/env python3
"""Experiment harness, X18: a proxy-free tile-level steepest-descent probe with step scaling (strategy R3).

The realized detector's own first-order direction at a fixed resolution, independent of any proxy.
The clip is tiled into TILE x TILE pixel tiles x frame x channel; tile i carries a fixed random +-1
pixel pattern P_i (seeded per clip). Two-sided finite differences at one gray level give the odd part
D_i = (f(x0 + P_i/255) - f(x0 - P_i/255)) / 2 (the directional derivative along P_i, per level) and the
even part E_i. The l_inf steepest-descent step of that linearization, c_i = -sign(D_i) on the tiles of a
selection (every tile with D_i != 0, or the top 25 / 5 / 1% by |D_i|), is realized at amplitudes
t in STEPS gray levels; its additive prediction is f(x0) - t * sum |D_i|, and a control applies random
signs on the same tiles. A slope makes the realized gain grow with t and track the prediction; a fresh
draw stays flat in t. Clips come from manifests/tileprobe_<PIPE>.csv (dataset, clip_id, z, group);
task k handles rows [k * CHUNK, (k + 1) * CHUNK). Rows go to a private part file per clip
(resumable); one CSV row per clip to $OUT.
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from phantom import clips, pipelines
from phantom.attacks import Target
from phantom.io import private_tmp
from phantom.readout import load_readout

VERSION = "1.0"
TILE, STEPS, FRACS = 64, (1, 2, 4, 8), ("all", 0.25, 0.05, 0.01)
COLUMNS = ["dataset", "fold", "clip_id", "group", "z", "pipe", "clean_score", "tau", "margin", "n_tiles",
           "n_nonzero", "sum_abs_d", "median_abs_d", "median_even", "steps", "fracs", "step_score", "step_pred",
           "rand_score", "evaded_any", "seconds"]


def seed_for(*parts) -> int:
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def tiles(shape):
    t_len, ch, h, w = shape
    return [(t, c, r, q) for t in range(t_len) for c in range(ch) for r in range(0, h, TILE) for q in range(0, w, TILE)]


def main() -> int:
    import torch
    name, out = os.environ["PIPE"], os.environ["OUT"]
    task, chunk = int(os.environ.get("TASK_ID", "0")), int(os.environ.get("CHUNK", "2"))
    workers = int(os.environ.get("WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    plan = pd.read_csv(f"manifests/tileprobe_{name}.csv").iloc[task * chunk:(task + 1) * chunk]
    pipe = pipelines.get(name)
    with open(f"results/pr_readouts_{name}/sh_0000.json") as f:
        doc = json.load(f)
    meta = pd.read_csv("manifests/pr_folds.csv").set_index(["dataset", "clip_id"])
    print(f"EXP=pr_tileprobe version={VERSION} pipe={name} task={task} clips={len(plan)} tile={TILE} "
          f"steps={list(STEPS)} fracs={list(FRACS)} workers={workers} device={pipe.device}", flush=True)
    prev = []
    for f in glob.glob(out + ".part.*"):
        try:
            prev.append(pd.read_csv(f, dtype=str, keep_default_na=False))
        except (ValueError, pd.errors.EmptyDataError):
            continue
    prev = pd.concat(prev, ignore_index=True) if prev else pd.DataFrame(columns=COLUMNS)
    done = set(zip(prev.get("dataset", []), prev.get("clip_id", [])))
    part = private_tmp(out)
    fh = open(part, "w", newline="")
    writer = csv.DictWriter(fh, fieldnames=COLUMNS)
    writer.writeheader()
    for row in plan.itertuples(index=False):
        ds, cid = row.dataset, row.clip_id
        if (ds, cid) in done:
            continue
        t0 = time.time()
        r = doc["datasets"][ds]["folds"]["0"]
        readout, tau = load_readout(r["readout"]), float(r["tau"])
        if hasattr(pipe, "use"):
            pipe.use(ds, 0)
        target = Target(pipe, readout, tau, clips.load_clip(meta.loc[(ds, cid)].path), workers=workers)
        x0 = target.x0
        s0 = target.score(x0)
        tl = tiles(tuple(x0.shape))
        gen = torch.Generator(device="cpu").manual_seed(seed_for(ds, cid, "tileprobe"))
        pats = (torch.randint(0, 2, (len(tl), TILE, TILE), generator=gen) * 2 - 1).to(x0)

        def place(x, i, amp):
            t, c, rr, q = tl[i]
            hh, ww = min(TILE, x.shape[2] - rr), min(TILE, x.shape[3] - q)
            x[t, c, rr:rr + hh, q:q + ww] = (x0[t, c, rr:rr + hh, q:q + ww] + amp * pats[i, :hh, :ww]).clamp(0, 1)
            return x

        plus, minus = [], []
        for sign, acc in ((1, plus), (-1, minus)):
            for j in range(0, len(tl), 16):
                acc.append(target.scores([place(x0.clone(), i, sign / 255) for i in range(j, min(j + 16, len(tl)))]))
        fp, fm = np.concatenate(plus), np.concatenate(minus)
        d, e = (fp - fm) / 2, (fp + fm) / 2 - s0
        ok = np.isfinite(d)
        d = np.where(ok, d, 0.0)
        nz = np.nonzero(d != 0)[0]
        order = nz[np.argsort(-np.abs(d[nz]))]
        sel = {fr: (order if fr == "all" else order[:max(1, int(round(fr * len(order))))]) for fr in FRACS} if len(order) else {}
        rng = np.random.default_rng(seed_for(ds, cid, "tileprobe-rand"))
        step_score, step_pred, rand_score = [], [], []
        for fr in FRACS:
            idx = sel.get(fr, np.array([], int))
            rs = rng.choice([-1.0, 1.0], size=len(idx))
            xs_s, xs_r, preds = [], [], []
            for t in STEPS:
                xs, xr = x0.clone(), x0.clone()
                for i, sr in zip(idx, rs):
                    place(xs, int(i), -np.sign(d[i]) * t / 255)
                    place(xr, int(i), sr * t / 255)
                xs_s.append(xs)
                xs_r.append(xr)
                preds.append(float(s0 - t * np.abs(d[idx]).sum()))
            sc = target.scores(xs_s + xs_r)
            step_score.append([float(v) for v in sc[:len(STEPS)]])
            rand_score.append([float(v) for v in sc[len(STEPS):]])
            step_pred.append(preds)
        evaded = any(v < tau for row_ in step_score for v in row_)
        rec = {"dataset": ds, "fold": 0, "clip_id": cid, "group": row.group, "z": row.z, "pipe": name,
               "clean_score": s0, "tau": tau, "margin": s0 - tau, "n_tiles": len(tl), "n_nonzero": int(len(nz)),
               "sum_abs_d": float(np.abs(d).sum()), "median_abs_d": float(np.median(np.abs(d[nz]))) if len(nz) else 0.0,
               "median_even": float(np.median(e[np.isfinite(e)])) if np.isfinite(e).any() else "",
               "steps": json.dumps(list(STEPS)), "fracs": json.dumps([str(f) for f in FRACS]),
               "step_score": json.dumps(step_score), "step_pred": json.dumps(step_pred),
               "rand_score": json.dumps(rand_score), "evaded_any": int(evaded), "seconds": round(time.time() - t0, 1)}
        writer.writerow(rec)
        fh.flush()
        target.close()
        print(f"RESULT pipe={name} dataset={ds} clip={cid} z={row.z:.2f} margin={s0 - tau:.4g} nonzero={len(nz)}/{len(tl)} "
              f"sum_abs_d={rec['sum_abs_d']:.4g} step_all={[round(v - s0, 3) for v in step_score[0]]} "
              f"rand_all={[round(v - s0, 3) for v in rand_score[0]]} evaded={int(evaded)} seconds={time.time() - t0:.0f}",
              flush=True)
    fh.close()
    rows = pd.concat([prev, pd.read_csv(part, dtype=str, keep_default_na=False)], ignore_index=True)
    rows = rows.drop_duplicates(["dataset", "clip_id"]) if len(rows) else rows
    tmp = private_tmp(out, ".final")
    if len(rows):
        rows[COLUMNS].to_csv(tmp, index=False)
    else:
        pd.DataFrame([{"pipe": name, "dataset": "empty"}], columns=COLUMNS).to_csv(tmp, index=False)
    os.replace(tmp, out)
    os.remove(part)
    return 0


if __name__ == "__main__":
    sys.exit(main())
