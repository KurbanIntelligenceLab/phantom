#!/usr/bin/env python3
"""Experiment harness, X11: do hardening recipes survive family-complete evaluation?

Env PIPE (default codec_mv), MODE, FOLDS (default all five: the seeds), N_CLIPS flagged clips per
dataset and fold, K transforms per EOT query, Q queries per budget for the zeroth-order runs.
MODE=platform (do evasions survive a platform transcode? phantom.transforms.platform):
  square      plain Square on the canonical detector; survival = share of 16 fresh transcodes
              under which its adversarial still evades;
  square_eot  Square on the EOT target over transcodes (K per query); survival likewise;
  clean_flip  share of 16 transcodes under which the CLEAN clip evades (transcoding alone).
MODE=canon (randomized canonicalization as a defense: random CRF and scale per query):
  the defended detector scores the mean over K random canonicalizations; its threshold is set at
  5% FPR on CALIB_N real clips of the fold under the same randomization. Attacks: square (EOT, K
  per query) and apgd_s3 (BPDA through the randomization: S3 gradient, EOT-scored checks);
  survival = share of 16 fresh randomizations under which the adversarial evades.
One CSV row per (clip, family) to $OUT; task k handles clips [k * CHUNK, (k + 1) * CHUNK).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys

import numpy as np
import pandas as pd

from phantom import clips, config, pipelines
from phantom.attacks import FAMILIES, Target, cost_to_evade
from phantom.attacks.zeroth_order import square
from phantom.io import private_tmp
from phantom.readout import load_readout, threshold_at_fpr
from phantom.surrogates import attach_s3
from phantom.transforms import EotTarget

VERSION = "1.0"
COLUMNS = ["mode", "dataset", "fold", "clip_id", "pipe", "family", "tau", "clean_score", "cte",
           "queries", "survival", "clean_flip"]


def seed_for(*parts) -> int:
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def main() -> int:
    name, mode, out = os.environ.get("PIPE", "codec_mv"), os.environ["MODE"], os.environ["OUT"]
    task, chunk = int(os.environ.get("TASK_ID", "0")), int(os.environ.get("CHUNK", "2"))
    n, k, q = int(os.environ.get("N_CLIPS", "4")), int(os.environ.get("K", "4")), int(os.environ.get("Q", "300"))
    calib_n = int(os.environ.get("CALIB_N", "300"))
    folds = [int(f) for f in os.environ.get("FOLDS", "0,1,2,3,4").split(",")]
    pipe = pipelines.get(name)
    with open(f"results/pr_readouts_{name}/sh_0000.json") as f:
        doc = json.load(f)
    items = [(ds, fold, cid, doc["datasets"][ds]["folds"][str(fold)]) for ds in sorted(doc["datasets"])
             for fold in folds for cid in doc["datasets"][ds]["folds"][str(fold)]["attack_set"][:n]]
    items = items[task * chunk:(task + 1) * chunk]
    folds_df = pd.read_csv("manifests/pr_folds.csv")
    meta = folds_df.set_index(["dataset", "clip_id"])
    print(f"EXP=pr_harden version={VERSION} mode={mode} pipe={name} task={task} clips={len(items)} "
          f"k={k} q={q} calib_n={calib_n}", flush=True)
    sq = lambda t, eps, rng: square(t, eps, n_queries=q, rng=rng)
    taus, rows = {}, []
    for i, (ds, fold, cid, r) in enumerate(items):
        if hasattr(pipe, "use"):
            pipe.use(ds, fold)
        readout, tau = load_readout(r["readout"]), float(r["tau"])
        x0_u8 = clips.load_clip(meta.loc[(ds, cid)].path)
        rng = lambda fam: np.random.default_rng(seed_for(ds, fold, cid, fam))
        base = dict(mode=mode, dataset=ds, fold=fold, clip_id=cid, pipe=name)
        if mode == "platform":
            t = Target(pipe, readout, tau, x0_u8)
            probe = EotTarget(t, "platform", k=k, seed=seed_for(cid, "probe"))
            clean_flip = probe.evasion_rate(t.x0, 16)
            res = cost_to_evade(lambda tt, eps: sq(tt, eps, rng("square")), t)
            surv = probe.evasion_rate(res["x"], 16) if res["x"] is not None else math.nan
            rows.append({**base, "family": "square", "tau": tau, "cte": res["cte"], "queries": res["queries"],
                         "survival": surv, "clean_flip": clean_flip})
            eot = EotTarget(Target(pipe, readout, tau, x0_u8), "platform", k=k, seed=seed_for(cid, "eot"))
            res = cost_to_evade(lambda tt, eps: sq(tt, eps, rng("square_eot")), eot)
            surv = probe.evasion_rate(res["x"], 16) if res["x"] is not None else math.nan
            rows.append({**base, "family": "square_eot", "tau": tau, "cte": res["cte"], "queries": res["queries"],
                         "survival": surv, "clean_flip": clean_flip})
        elif mode == "canon":
            if (ds, fold) not in taus:
                reals = folds_df[(folds_df.dataset == ds) & (folds_df.fold == fold) & (folds_df.role == "calib")]
                s = []
                for row in reals.head(calib_n).itertuples():
                    u8 = clips.load_clip(row.path)
                    s.append(EotTarget(Target(pipe, readout, tau, u8), "canon", k=k, seed=seed_for(row.clip_id))
                             ._expected(u8))
                taus[(ds, fold)] = threshold_at_fpr(np.asarray([v for v in s if np.isfinite(v)]), config.FPR)
                print(f"RESULT calib dataset={ds} fold={fold} tau_canon={taus[(ds, fold)]:.4f} n={len(s)}", flush=True)
            tau_c = taus[(ds, fold)]
            for family in ("square", "apgd_s3"):
                t = Target(pipe, readout, tau_c, x0_u8)
                eot = EotTarget(t, "canon", k=k, seed=seed_for(cid, family))
                clean = eot._expected(x0_u8)
                if clean < tau_c:
                    rows.append({**base, "family": "none", "tau": tau_c, "clean_score": clean, "cte": 0})
                    break
                if family == "apgd_s3":
                    attach_s3(pipe, x0_u8)
                    run = lambda tt, eps: FAMILIES["apgd"](tt, eps, rng=rng(family))
                else:
                    run = lambda tt, eps: sq(tt, eps, rng(family))
                res = cost_to_evade(run, eot)
                surv = eot.evasion_rate(res["x"], 16) if res["x"] is not None else math.nan
                rows.append({**base, "family": family, "tau": tau_c, "clean_score": clean, "cte": res["cte"],
                             "queries": res["queries"], "survival": surv})
        else:
            raise ValueError(f"unknown MODE {mode}")
        print(f"progress {i + 1}/{len(items)} clips", flush=True)
    tmp = private_tmp(out)
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows or [{"mode": mode, "clip_id": "empty"}])
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
