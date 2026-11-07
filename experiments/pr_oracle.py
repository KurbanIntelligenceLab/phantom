#!/usr/bin/env python3
"""Experiment harness, X16: the oracle first-order step (strategy S4). Can even the realized detector's own
block-wise response give a one-step descent at 1/255?

For each clip of X15's work list (PIPE, fold 0, N_CLIPS per dataset; task k handles items
[k * CHUNK, (k + 1) * CHUNK)), the 1,000 Square proposals of X15 are regenerated from the same seed
and each is scored on the clean clip, G_i = f(x0 + delta_i) - f(x0): a finite-difference measurement
of the realized response of every proposal. The individually improving proposals (G_i < 0) are
ranked by G_i, and the disjoint ones (no two overlapping in the same frame) are applied jointly in
ONE step, for the top k in K = (1, 3, 10, 30, 100, all). Each joint step is realized and scored once.
This is a first-order step along the best block-wise direction the detector itself reveals; X15's
composed arm re-queries after every proposal instead. Per k: realized score, the additive prediction
f(x0) + sum of G_i, and evasion. Rows go to a private part file per clip (resumable); one CSV row per
clip to $OUT. EPS_LEVELS (default "1") lists the proposal budgets in gray levels; each budget is one
row per clip (the positive controls run at 1 and 4).
"""
from __future__ import annotations

import csv
import glob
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pr_accum import N_QUERIES, apply, proposals  # noqa: E402
from pr_attack import seed_for, work_list  # noqa: E402

VERSION = "1.1"
KS = (1, 3, 10, 30, 100, None)                       # None = every disjoint improving proposal
COLUMNS = ["dataset", "fold", "clip_id", "generator", "pipe", "clean_score", "tau", "margin", "n_improving",
           "n_disjoint", "ks", "joint_score", "joint_pred", "evaded_k", "oracle_evaded", "best_single", "seconds",
           "eps_levels"]


def disjoint(order, props):
    """Greedy: keep a proposal unless it overlaps a kept one in the same frame."""
    kept = []
    for i in order:
        t, r, c, side, _ = props[i]
        if all(t != tj or r + side <= rj or rj + sj <= r or c + side <= cj or cj + sj <= c
               for tj, rj, cj, sj in ((props[j][0], props[j][1], props[j][2], props[j][3]) for j in kept)):
            kept.append(i)
    return kept


def main() -> int:
    name, out = os.environ["PIPE"], os.environ["OUT"]
    task, chunk = int(os.environ.get("TASK_ID", "0")), int(os.environ.get("CHUNK", "5"))
    workers = int(os.environ.get("WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    n_clips = int(os.environ["N_CLIPS"]) if os.environ.get("N_CLIPS") else None
    pipe = pipelines.get(name)
    items = work_list(name, [0], n_clips)[task * chunk:(task + 1) * chunk]
    levels = [int(v) for v in os.environ.get("EPS_LEVELS", "1").split(",")]
    print(f"EXP=pr_oracle version={VERSION} pipe={name} task={task} chunk={chunk} clips={len(items)} "
          f"proposals={N_QUERIES} ks={list(KS)} eps_levels={levels} workers={workers} device={pipe.device}", flush=True)
    meta = pd.read_csv("manifests/pr_folds.csv").set_index(["dataset", "clip_id"])
    prev = []
    for f in glob.glob(out + ".part.*"):
        try:
            prev.append(pd.read_csv(f, dtype=str, keep_default_na=False))
        except (ValueError, pd.errors.EmptyDataError):
            continue
    prev = pd.concat(prev, ignore_index=True) if prev else pd.DataFrame(columns=COLUMNS)
    if len(prev) and "eps_levels" not in prev:
        prev["eps_levels"] = "1"
    done = set(zip(prev.get("dataset", []), prev.get("clip_id", []), prev.get("eps_levels", [])))
    part = private_tmp(out)
    fh = open(part, "w", newline="")
    writer = csv.DictWriter(fh, fieldnames=COLUMNS)
    writer.writeheader()
    for (ds, fold, cid, r), lv in ((it, lv) for it in items for lv in levels):
        if (ds, cid, str(lv)) in done:
            continue
        eps = lv / 255
        t0 = time.time()
        readout, tau = load_readout(r["readout"]), float(r["tau"])
        if hasattr(pipe, "use"):
            pipe.use(ds, fold)
        row = meta.loc[(ds, cid)]
        target = Target(pipe, readout, tau, clips.load_clip(row.path), workers=workers)
        x0 = target.x0
        s0 = target.score(x0)
        rng = np.random.default_rng(seed_for(ds, fold, cid, "accum"))          # X15's seed: same proposals
        props = proposals(rng, N_QUERIES, tuple(x0.shape))
        g = np.concatenate([target.scores([apply(x0, x0, p, eps) for p in props[i:i + 16]])
                            for i in range(0, N_QUERIES, 16)]) - s0
        improving = [int(i) for i in np.argsort(g) if np.isfinite(g[i]) and g[i] < 0]
        dis = disjoint(improving, props)
        ks = sorted({len(dis) if k is None else min(k, len(dis)) for k in KS} - {0})
        joint, pred = [], []
        for k in ks:
            x = x0.clone()
            for i in dis[:k]:
                x = apply(x, x0, props[i], eps)
            joint.append(float(target.score(x)))
            pred.append(float(s0 + g[dis[:k]].sum()))
        evaded = [s < tau for s in joint]
        rec = {"dataset": ds, "fold": fold, "clip_id": cid, "generator": row.generator, "pipe": name,
               "clean_score": s0, "tau": tau, "margin": s0 - tau, "n_improving": len(improving),
               "n_disjoint": len(dis), "ks": json.dumps(ks), "joint_score": json.dumps(joint),
               "joint_pred": json.dumps(pred), "evaded_k": json.dumps(evaded), "oracle_evaded": int(any(evaded)),
               "best_single": float(s0 + np.nanmin(g)) if np.isfinite(g).any() else "",
               "seconds": round(time.time() - t0, 1), "eps_levels": lv}
        writer.writerow(rec)
        fh.flush()
        target.close()
        print(f"RESULT pipe={name} dataset={ds} clip={cid} eps_levels={lv} margin={s0 - tau:.4g} improving={len(improving)} "
              f"disjoint={len(dis)} ks={ks} joint={[round(v, 3) for v in joint]} pred={[round(v, 3) for v in pred]} "
              f"oracle_evaded={int(any(evaded))} seconds={time.time() - t0:.0f}", flush=True)
    fh.close()
    rows = pd.concat([prev, pd.read_csv(part, dtype=str, keep_default_na=False)], ignore_index=True)
    rows = rows.drop_duplicates(["dataset", "clip_id", "eps_levels"]) if len(rows) else rows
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
