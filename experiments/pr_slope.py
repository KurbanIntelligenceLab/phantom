#!/usr/bin/env python3
"""Experiment harness, X5 (mechanism I, slope): does the attacker's gradient predict the realized score?

For one pipeline (env PIPE) and the first N_CLIPS attack-set clips of every dataset and fold in
FOLDS (env, default all five; the folds are the seeds), with g the
gradient the attack would use (exact for differentiable pipelines, BPDA-identity for the
near-identity one, S3 fitted to the clip for domain-changing ones), and per step t in STEPS (gray
levels, eps = t / 255):
  realized change along the attack step  d_g = f(x0 - eps sign g) - f(x0), and its first-order
            prediction -eps |g|_1; and along the opposite step, d_-g = f(x0 + eps sign g) - f(x0):
            (d_-g - d_g) / 2 is the part of the step's effect that is odd in g (direction, slope),
            (d_g + d_-g) / 2 - mean_k d_k^+ the even part beyond random steps (spatial structure);
  K Rademacher directions r_k, both signs: realized d_k^+- = f(x0 +- eps r_k) - f(x0) and predicted
            +-eps g.r_k: their Pearson correlation and sign agreement;
  descent advantage  d_g - mean_k d_k^+ (negative = the gradient step helps more than chance);
  alignment rho      cos(g, NES estimate sum_k (d_k^+ - d_k^-) r_k) of the realized smoothed gradient;
  frac_identical     (motion-field pipelines) share of the 2K + 1 perturbed clips whose motion
                     field is bit-identical to the clean one.
One CSV row per (clip, t) to $OUT; task k handles clips [k * CHUNK, (k + 1) * CHUNK).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from phantom import clips, pipelines
from phantom.attacks import Target, project
from phantom.io import Resume, job_json
from phantom.readout import load_readout
from phantom.surrogates import (attach_djpeg, attach_flow, attach_learned, attach_s3, attach_s3cal, attach_sscore,
                                attach_stream_bm, attach_stream_flow)

VERSION = "1.4"
STEPS = tuple(int(t) for t in os.environ["STEPS"].split(",")) if os.environ.get("STEPS") else (1, 2, 4, 8)
COLUMNS = ["dataset", "fold", "clip_id", "generator", "pipe", "proxy", "t_levels", "k", "clean_score", "tau",
           "d_grad", "pred_grad", "corr", "sign_agree", "descent_adv", "rho", "frac_identical", "d_grad_neg"]


def seed_for(*parts) -> int:
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def motion_of(pipe, prepared):
    if pipe.name in ("codec_mv", "mv_cnn", "mv_mobile"):
        return prepared
    if isinstance(prepared, tuple):          # concatenated pipelines: the codec member comes first
        return prepared[0]
    return None


def main() -> int:
    import torch
    name, out = os.environ["PIPE"], os.environ["OUT"]
    task, chunk = int(os.environ.get("TASK_ID", "0")), int(os.environ.get("CHUNK", "5"))
    n, k = int(os.environ.get("N_CLIPS", "10")), int(os.environ.get("K", "32"))
    folds = [int(f) for f in os.environ.get("FOLDS", "0,1,2,3,4").split(",")]
    workers = int(os.environ.get("WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    pipe = pipelines.get(name)
    proxy = os.environ.get("PROXY") or {"differentiable": "exact", "near_identity": "bpda_identity",
                                        "domain_changing": "sflow" if name == "stream_mv" else "s3"}[pipe.kind]
    mix = float(os.environ["MIX"]) if os.environ.get("MIX") else None
    label = f"{proxy}_mix{100 * mix:g}".replace(".", "p") if mix is not None else proxy   # 0.03 -> mix3, 0.002 -> mix0p2
    keep_ds = set(os.environ["DATASETS"].split(",")) if os.environ.get("DATASETS") else None
    with open(job_json(os.environ.get("READOUTS", f"pr_readouts_{name}"))) as f:   # env READOUTS: another readouts job
        doc = json.load(f)
    items = [(ds, fold, cid, doc["datasets"][ds]["folds"][str(fold)]) for ds in sorted(doc["datasets"]) if keep_ds is None or ds in keep_ds
             for fold in folds for cid in doc["datasets"][ds]["folds"][str(fold)]["attack_set"][:n]]
    items = items[task * chunk:(task + 1) * chunk]
    meta = pd.read_csv("manifests/pr_folds.csv").set_index(["dataset", "clip_id"])
    print(f"EXP=pr_slope version={VERSION} pipe={name} proxy={proxy} task={task} clips={len(items)} "
          f"steps={list(STEPS)} k={k}", flush=True)
    pool = ThreadPoolExecutor(workers)
    sink = Resume(out, COLUMNS)                # a re-run resumes after the clips an earlier run finished
    for i, (ds, fold, cid, r) in enumerate(items):
        if sink.count(dataset=ds, fold=fold, clip_id=cid, proxy=label) >= len(STEPS):
            print(f"progress {i + 1}/{len(items)} clips (done earlier)", flush=True)
            continue
        readout, tau = load_readout(r["readout"]), float(r["tau"])
        if hasattr(pipe, "use"):
            pipe.use(ds, fold)
        row = meta.loc[(ds, cid)]
        x0_u8 = clips.load_clip(row.path)
        if proxy == "s3":
            attach_s3(pipe, x0_u8)
        elif proxy == "s3cal":
            attach_s3cal(pipe, x0_u8)
        elif proxy == "flow":
            attach_flow(pipe, x0_u8)
        elif proxy == "sflow":
            attach_stream_flow(pipe, x0_u8)
        elif proxy == "sbm":
            attach_stream_bm(pipe, x0_u8)
        elif proxy == "sscore":
            attach_sscore(pipe, x0_u8, dataset=ds, fold=fold)
        elif proxy in ("s1", "s2"):
            attach_learned(proxy)(pipe, x0_u8, dataset=ds, fold=fold)
        elif proxy == "djpeg":                   # the differentiable JPEG of the held-out pipeline (2026-10-28)
            attach_djpeg(pipe, x0_u8)
        target = Target(pipe, readout, tau, x0_u8)
        x0 = target.x0
        g = target.grad(x0).double()
        if mix is not None:                    # MIX: probe the mixed direction w sign(g) + (1 - w) n (dose-response)
            gen_m = torch.Generator().manual_seed(seed_for(ds, cid) ^ 0x5EED)
            g = mix * torch.sign(g) + (1 - mix) * torch.randn(tuple(g.shape), generator=gen_m, dtype=g.dtype).to(g.device)

        def realized(xs):
            prepared = list(pool.map(pipe.prepare, [clips.realize(x) for x in xs]))
            scores = []
            for p in prepared:
                f = pipe.from_prepared(p)
                scores.append(float(readout.score(f)[0]) if f is not None else math.inf)
            return np.array(scores), [motion_of(pipe, p) for p in prepared]

        (s0,), (mv0,) = realized([x0])
        gen = torch.Generator().manual_seed(seed_for(ds, cid))
        dirs = torch.randint(0, 2, (k,) + tuple(x0.shape), generator=gen).to(x0) * 2 - 1
        for t in STEPS:
            eps = t / 255
            x_g = project(x0 - eps * g.sign().to(x0), x0, eps)
            s_g, mv_g = realized([x_g])
            s_ng, _ = realized([project(x0 + eps * g.sign().to(x0), x0, eps)])
            s_p, mv_p = realized([project(x0 + eps * d, x0, eps) for d in dirs])
            s_m, mv_m = realized([project(x0 - eps * d, x0, eps) for d in dirs])
            d_p, d_m = s_p - s0, s_m - s0
            pred = np.array([float(eps * (g * d.double()).sum()) for d in dirs])
            real = np.concatenate([d_p, d_m])
            predicted = np.concatenate([pred, -pred])
            ok = np.isfinite(real)
            corr = float(np.corrcoef(predicted[ok], real[ok])[0, 1]) if ok.sum() > 2 and real[ok].std() > 0 else math.nan
            nes = sum(float(a - b) * d.double() for a, b, d in zip(d_p, d_m, dirs) if np.isfinite(a) and np.isfinite(b))
            rho = float((g * nes).sum() / (g.norm() * nes.norm())) if torch.is_tensor(nes) and nes.norm() > 0 and g.norm() > 0 else math.nan
            frac_id = math.nan
            if mv0 is not None:
                mvs = mv_g + mv_p + mv_m
                frac_id = float(np.mean([np.array_equal(m, mv0) for m in mvs]))
            res = {"dataset": ds, "fold": fold, "clip_id": cid, "generator": row.generator, "pipe": name,
                   "proxy": label, "t_levels": t, "k": k, "clean_score": s0, "tau": tau,
                   "d_grad": float(s_g[0] - s0), "pred_grad": float(-eps * g.abs().sum()),
                   "corr": corr, "sign_agree": float(np.mean(np.sign(predicted[ok]) == np.sign(real[ok]))),
                   "descent_adv": float(s_g[0] - s0 - np.nanmean(d_p)), "rho": rho,
                   "frac_identical": frac_id, "d_grad_neg": float(s_ng[0] - s0)}
            sink.write(res)
            print(f"RESULT pipe={name} clip={cid} t={t} d_grad={res['d_grad']:.4g} corr={corr:.3f} "
                  f"rho={rho:.3f} descent_adv={res['descent_adv']:.4g} frac_identical={frac_id:.3f}", flush=True)
        target.close()
        print(f"progress {i + 1}/{len(items)} clips", flush=True)
    pool.shutdown()
    sink.finish(empty_row={"dataset": "", "clip_id": "empty"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
