#!/usr/bin/env python3
"""Experiment harness, X15: does random search win by accumulating? (review 8b.3, Prop. 4)

For each clip of the attack set of PIPE (fold 0; env N_CLIPS caps the clips per dataset; task k
handles items [k * CHUNK, (k + 1) * CHUNK)), at the 1/255 budget and 1,000 realized queries per arm:
  * accum   — Square's proposals (one patch of one frame set to x0 +/- eps, Square's patch-size
              schedule), each composed onto the best clip so far and kept if the score drops: the
              Square family of the main tables, run to the full budget instead of stopping at evasion;
  * noaccept — the SAME proposal sequence (same seed), each applied to the clean clip alone: identical
              proposals, no composition. Its best-so-far is best-of-n sampling;
  * dense   — the random_iid control: dense random signs, best-of-n.
Best-so-far score at query checkpoints, queries to the first evasion, and the statistics of the
single-proposal changes G = f(x0 + delta) - f(x0) (share that lower the score, mean decrease, sd).
Additivity (Prop. 4's assumption): 64 pairs of disjoint patch proposals (different frames, the
schedule's size at query 100); the realized change of the pair against the sum of the single changes.
Rows go to a part file private to the process as each clip finishes; a re-run skips the clips of
earlier part files, so a walltime kill costs at most one clip. The batched arms run in a side thread
while the composed arm queries sequentially. Writes one CSV row per clip to $OUT.
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from phantom import clips, config, pipelines
from phantom.attacks import Target
from phantom.attacks.zeroth_order import square_schedule
from phantom.io import private_tmp
from phantom.readout import load_readout

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pr_attack import seed_for, work_list  # noqa: E402

VERSION = "1.2"
N_QUERIES, P_INIT, N_PAIRS = 1000, 0.2, 64
CHECKS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
COLUMNS = ["dataset", "fold", "clip_id", "generator", "pipe", "clean_score", "tau", "margin",
           "accum", "noaccept", "dense", "q_accum", "q_noaccept", "q_dense",
           "g_frac_down", "g_mean_down", "g_sd", "add_n", "add_r2", "add_corr", "add_slope", "seconds"]


def proposals(rng, n, shape, at=None):
    """Square's proposal sequence: (frame, row, col, side, channel signs) for queries 0..n-1."""
    t_len, ch, h, w = shape
    out = []
    for i in range(n):
        side = int(round(math.sqrt(square_schedule(P_INIT, i if at is None else at, N_QUERIES) * h * w)))
        side = min(max(side, 1), h - 1, w - 1)
        t = int(rng.integers(t_len))
        r, c = int(rng.integers(0, h - side)), int(rng.integers(0, w - side))
        out.append((t, r, c, side, rng.choice([-1.0, 1.0], size=(ch, 1, 1))))
    return out


def apply(x, x0, prop, eps):
    import torch
    t, r, c, side, s = prop
    y = x.clone()
    y[t, :, r:r + side, c:c + side] = (x0[t, :, r:r + side, c:c + side] + eps * torch.from_numpy(s).to(x0)).clamp(0, 1)
    return y


def curve(best_by_query):
    return json.dumps([float(best_by_query[q - 1]) for q in CHECKS if q <= len(best_by_query)])


def first_below(best_by_query, tau):
    hit = np.nonzero(np.asarray(best_by_query) < tau)[0]
    return int(hit[0]) + 1 if len(hit) else ""


def main() -> int:
    import torch
    name, out = os.environ["PIPE"], os.environ["OUT"]
    task, chunk = int(os.environ.get("TASK_ID", "0")), int(os.environ.get("CHUNK", "5"))
    workers = int(os.environ.get("WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    n_clips = int(os.environ["N_CLIPS"]) if os.environ.get("N_CLIPS") else None
    pipe = pipelines.get(name)
    items = work_list(name, [0], n_clips)[task * chunk:(task + 1) * chunk]
    eps = 1 / 255
    print(f"EXP=pr_accum version={VERSION} pipe={name} task={task} chunk={chunk} clips={len(items)} "
          f"queries={N_QUERIES} pairs={N_PAIRS} eps_levels=1 workers={workers} device={pipe.device}", flush=True)
    meta = pd.read_csv("manifests/pr_folds.csv").set_index(["dataset", "clip_id"])
    prev = []                                                   # rows of earlier (killed) attempts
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
    rows = []
    for ds, fold, cid, r in items:
        if (ds, cid) in done:
            continue
        t0 = time.time()
        readout, tau = load_readout(r["readout"]), float(r["tau"])
        if hasattr(pipe, "use"):
            pipe.use(ds, fold)
        row = meta.loc[(ds, cid)]
        target = Target(pipe, readout, tau, clips.load_clip(row.path), workers=workers)
        x0 = target.x0
        s0 = target.score(x0)
        rng = np.random.default_rng(seed_for(ds, fold, cid, "accum"))
        props = proposals(rng, N_QUERIES, tuple(x0.shape))
        # draws for the batched arms, fixed before any thread starts (deterministic in the seed)
        dense_seeds = [int(rng.integers(2**31)) for _ in range(N_QUERIES)]
        pa = proposals(rng, N_PAIRS, tuple(x0.shape), at=100)
        pb = []
        for p in pa:
            q = proposals(rng, 1, tuple(x0.shape), at=100)[0]
            while q[0] == p[0]:
                q = proposals(rng, 1, tuple(x0.shape), at=100)[0]
            pb.append(q)

        def batched():
            # noaccept: the same proposals on the clean clip
            g = np.concatenate([target.scores([apply(x0, x0, p, eps) for p in props[i:i + 16]])
                                for i in range(0, N_QUERIES, 16)])
            # dense: random signs, best-of-n
            dense = []
            for i in range(0, N_QUERIES, 16):
                xs = [(x0 + eps * (torch.randint(0, 2, tuple(x0.shape), generator=torch.Generator(device="cpu")
                                                 .manual_seed(sd)) * 2 - 1).to(x0)).clamp(0, 1)
                      for sd in dense_seeds[i:i + 16]]
                dense.append(target.scores(xs))
            # additivity of disjoint proposals (different frames)
            make = ([lambda p=p: apply(x0, x0, p, eps) for p in pa] + [lambda q=q: apply(x0, x0, q, eps) for q in pb]
                    + [lambda p=p, q=q: apply(apply(x0, x0, p, eps), x0, q, eps) for p, q in zip(pa, pb)])
            pairs = np.concatenate([target.scores([m() for m in make[i:i + 16]])     # 16 clips in memory at a time
                                    for i in range(0, len(make), 16)]) - s0
            return g, np.concatenate(dense), pairs

        with ThreadPoolExecutor(1) as side:                   # batched arms alongside the sequential one
            fut = side.submit(batched)
            # accum: Square, composed, to the full budget
            xb, sb, acc = x0.clone(), s0, []
            for p in props:
                xn = apply(xb, x0, p, eps)
                sn = target.score(xn)
                if sn < sb:
                    xb, sb = xn, sn
                acc.append(sb)
            g, dense, s = fut.result()
        noacc = np.minimum.accumulate(np.minimum(g, s0))
        dense = np.minimum.accumulate(np.minimum(dense, s0))
        da, db, dab = s[:N_PAIRS], s[N_PAIRS:2 * N_PAIRS], s[2 * N_PAIRS:]
        ok = np.isfinite(da) & np.isfinite(db) & np.isfinite(dab)
        pred, real = (da + db)[ok], dab[ok]
        ss = float(((real - real.mean()) ** 2).sum())
        r2 = 1 - float(((real - pred) ** 2).sum()) / ss if ss > 0 else float("nan")
        corr = float(np.corrcoef(pred, real)[0, 1]) if ok.sum() > 2 and pred.std() > 0 and real.std() > 0 else float("nan")
        slope = float(np.dot(pred, real) / np.dot(pred, pred)) if np.dot(pred, pred) > 0 else float("nan")
        gd = g[np.isfinite(g)] - s0
        rows.append({"dataset": ds, "fold": fold, "clip_id": cid, "generator": row.generator, "pipe": name,
                     "clean_score": s0, "tau": tau, "margin": s0 - tau,
                     "accum": curve(acc), "noaccept": curve(noacc), "dense": curve(dense),
                     "q_accum": first_below(acc, tau), "q_noaccept": first_below(noacc, tau),
                     "q_dense": first_below(dense, tau),
                     "g_frac_down": float((gd < 0).mean()), "g_mean_down": float(-gd[gd < 0].mean()) if (gd < 0).any() else 0.0,
                     "g_sd": float(gd.std()), "add_n": int(ok.sum()), "add_r2": r2, "add_corr": corr,
                     "add_slope": slope, "seconds": round(time.time() - t0, 1)})
        writer.writerow(rows[-1])
        fh.flush()
        target.close()
        print(f"RESULT pipe={name} dataset={ds} clip={cid} margin={s0 - tau:.4g} q_accum={rows[-1]['q_accum']} "
              f"q_noaccept={rows[-1]['q_noaccept']} q_dense={rows[-1]['q_dense']} best_accum={acc[-1]:.4g} "
              f"best_noaccept={noacc[-1]:.4g} best_dense={dense[-1]:.4g} add_r2={r2:.3f} seconds={time.time() - t0:.0f}",
              flush=True)
    fh.close()
    allrows = pd.concat([prev, pd.read_csv(part, dtype=str, keep_default_na=False)], ignore_index=True)
    allrows = allrows.drop_duplicates(["dataset", "clip_id"]) if len(allrows) else allrows
    tmp = private_tmp(out, ".final")
    if len(allrows):
        allrows[COLUMNS].to_csv(tmp, index=False)
    else:
        pd.DataFrame([{"pipe": name, "dataset": "empty"}], columns=COLUMNS).to_csv(tmp, index=False)
    os.replace(tmp, out)
    os.remove(part)
    return 0


if __name__ == "__main__":
    sys.exit(main())
