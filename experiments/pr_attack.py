#!/usr/bin/env python3
"""Experiment harness, stage 4 (X1): cost-to-evade of every attack family on every flagged clip.

One job per pipeline (env PIPE). The work list is every (dataset, fold, clip) of the attack sets
in results/pr_readouts_<PIPE>/sh_0000.json for the folds in env FOLDS (default all), in that
order; task k handles items [k * CHUNK, (k + 1) * CHUNK). For each clip and each family in env
ATTACKS (default: by pipeline class) it runs the cost-to-evade sweep over config.BUDGETS, or one
5,000-query HopSkipJump run started from a real clip below the threshold and mapped to the grid (likewise
rays / rays_5k: RayS with 1,000 / 5,000 decisions from the clean clip).
First-order families on a domain-changing pipeline go through a surrogate fitted to each clean
clip: pgd_s3 / apgd_s3 use S3, the soft motion search of phantom.surrogates (BPDA); *_s1 / *_s2 use
the learned regressors of the clip's fold (training-set size env SURROGATE_N), and apgd_eot_*
averages each gradient over 8 noisy copies (X7). Env N_CLIPS caps the clips per attack set, env DATASETS
(comma list) keeps only those benchmarks; env CLIP_START (default 0) skips the first clips of each attack set, so
CLIP_START=100 N_CLIPS=200 attacks clips 100-199 (the uniform evaluation of 2026-10-28 extends 100-clip runs); env
FAMILY_SUFFIX (e.g. "@n1000" for the surrogate-size ablation) is appended to the family labels; env
READOUTS names the readouts job to attack (default pr_readouts_<PIPE>; X11 uses the hardened one);
env MANIFEST (default manifests/pr_folds.csv) names the clip manifest; env USE_AS=<dataset>:<fold> applies the models
trained on that fold to another test set (2026-10-24);
env READOUTS may also be a .json path (cross-benchmark
readouts from experiments/xbench_readouts.py, with FARE_USE_AS naming the trained model); env ATTACK_SET_FROM=<readouts job> attacks that job's attack set instead (same clips for two models, a paired
comparison; clips this model does not flag get status=unflagged rows); env OPERATING_POINT=strict attacks at the 1% FPR threshold the clips it still flags (X13); env BUDGETS
restricts the budget sweep (controls; cte = inf means not evaded up to the largest listed budget).
env FALSE_ALARM=1 (review 2026-10-20) attacks REAL clips instead: the clips listed in env FA_CLIPS (dataset, fold,
clip_id) are pushed UP toward the readout's strict (1%) threshold through a negated readout, so the per-budget
trace (scores reported un-negated) answers every looser threshold too; a listed clip already at or above the 5%
threshold gets status=flagged_real and is not attacked.
square_prior_s3 is Square guided by the S3 gradient (X12; Square with prior_p = 0.5).
pgd_rand is PGD's loop along random directions, the control for BPDA; pgd_final / pgd_s3_final check
the realized detector only on the final iterate, as common tooling does (X14).
pgd_st_<proxy> / apgd_st_<proxy> (proxy s3, s3cal, flow: Codec-MV, MV-CNN, MV-MobileNet; sflow, sbm: STREAM-MV) are
standard BPDA (review, 2026-11-03): the forward pass reads the realized motion field of the 8-bit iterate, the backward
pass the proxy's Jacobian (surrogates.attach_straight_through); one extra encode per step.

Output: one CSV row per (clip, family), appended to a part file private to the process
($OUT.part.<host>.<pid>, flushed per row) and written to $OUT (via a private temp file and an
atomic rename) when the task finishes, so a killed task never looks complete, a re-run resumes
after the rows of every earlier part file, and two copies of one task cannot corrupt each other.
A task past the end of the work list writes one row with status=empty; a clip whose
recomputed clean score falls below tau (numerical drift across devices) gets one row with
status=unflagged and is not attacked. Every evading row also carries the perceptual cost of its
realized adversarial clip (PSNR, LPIPS, SSIM, VMAF; phantom.perceptual), on every fold. Fold-0
adversarial clips are kept as realized int8 deltas in
$DATA_DIR/phantom/adv/<dataset>/<PIPE>/<family label>/<clip_id>.npz for the perceptual metrics; the label
carries FAMILY_SUFFIX (1.11; before, deltas of detectors sharing a pipeline overwrote each other).
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

from phantom import clips, config, perceptual, pipelines
from phantom.attacks import FAMILIES, Target, cost_from_distance, cost_to_evade, hsja, rays
from phantom.io import job_json, private_tmp, read_manifest
from phantom.readout import load_readout
from phantom.surrogates import (attach_s3cal, attach_flow, attach_sscore, attach_learned, attach_s3, attach_stream_flow,
                                 attach_stream_bm, attach_djpeg, attach_straight_through)

VERSION = "1.13"
DEFAULT_ATTACKS = {
    "differentiable": ("pgd", "apgd", "square", "simba", "nes", "hsja"),
    "near_identity": ("pgd", "apgd", "square", "simba", "nes", "hsja"),
    "domain_changing": ("square", "simba", "nes", "hsja"),
}
SURROGATE_FAMILIES = {
    "pgd_s3": ("pgd", attach_s3), "apgd_s3": ("apgd", attach_s3), "apgd_eot_s3": ("apgd_eot", attach_s3),
    "square_prior_s3": ("square_prior", attach_s3), "pgd_s3_final": ("pgd_final", attach_s3),
    "pgd_s3_many": ("pgd_many", attach_s3),
    "pgd_neg_s3": ("pgd_neg", attach_s3),
    "pgd_s3cal": ("pgd", attach_s3cal), "pgd_s3cal_many": ("pgd_many", attach_s3cal),
    "apgd_s3cal": ("apgd", attach_s3cal),
    "pgd_sscore": ("pgd", attach_sscore), "pgd_sscore_many": ("pgd_many", attach_sscore),
    "apgd_sscore": ("apgd", attach_sscore),
    "pgd_flow": ("pgd", attach_flow), "pgd_flow_many": ("pgd_many", attach_flow), "apgd_flow": ("apgd", attach_flow),
    "pgd_sflow": ("pgd", attach_stream_flow), "pgd_sflow_many": ("pgd_many", attach_stream_flow),
    "apgd_sflow": ("apgd", attach_stream_flow),
    # direction vs structure controls (review 8b.7): negated and block-sign-randomized proxies
    "pgd_neg_s3cal": ("pgd_neg", attach_s3cal), "pgd_neg_flow": ("pgd_neg", attach_flow),
    "pgd_neg_sflow": ("pgd_neg", attach_stream_flow),
    # STREAM-MV proxy ladder (review, 2026-10-04): MPEG-4 soft block matching to the I-frame, calibrated
    "pgd_sbm": ("pgd", attach_stream_bm), "apgd_sbm": ("apgd", attach_stream_bm),
    "pgd_sbm_many": ("pgd_many", attach_stream_bm), "pgd_neg_sbm": ("pgd_neg", attach_stream_bm),
    "pgd_blockrand_s3cal": ("pgd_blockrand", attach_s3cal), "pgd_blockrand_sflow": ("pgd_blockrand", attach_stream_flow),
    **{f"pgd_mix{k}_s3cal": (f"pgd_mix{k}", attach_s3cal) for k in (0, 10, 20, 30, 40)},   # dose-response (review R2)
    **{f"{base}_{k}": (base, attach_learned(k)) for k in ("s1", "s2") for base in ("pgd", "apgd", "apgd_eot")},
    # held-out JPEG/DCT detector through the differentiable JPEG (USENIX plan E4, 2026-10-28)
    "pgd_djpeg": ("pgd", attach_djpeg), "apgd_djpeg": ("apgd", attach_djpeg),
    "pgd_djpeg_many": ("pgd_many", attach_djpeg), "pgd_neg_djpeg": ("pgd_neg", attach_djpeg),
    # standard BPDA (review, 2026-11-03): realized field forward, proxy backward
    **{f"{base}_st_{k}": (base, attach_straight_through(a)) for base in ("pgd", "apgd")
       for k, a in (("s3", attach_s3), ("s3cal", attach_s3cal), ("flow", attach_flow), ("sflow", attach_stream_flow),
                    ("sbm", attach_stream_bm))},
}
# env BUDGETS (e.g. "1,4") restricts the cost-to-evade sweep for expensive controls; a clip not
# evaded at the largest listed budget gets cte = inf (read: above that budget).
BUDGETS = tuple(int(b) for b in os.environ["BUDGETS"].split(",")) if os.environ.get("BUDGETS") else config.BUDGETS
CLIP_START = int(os.environ.get("CLIP_START", "0"))
RAYS = {"rays": 1000, "rays_5k": 5000}       # RayS (labels only) at its query budget; cte from its realized distance
N_INIT_POOL = 32          # real clips scored per (dataset, fold) to start HopSkipJump from
COLUMNS = ["status", "dataset", "fold", "clip_id", "generator", "pipe", "family", "clean_score",
           "tau", "cte", "queries", "total_queries", "seconds", "final_score", "linf_levels",
           "rmse_levels", "changed_frac", "psnr", "lpips", "ssim", "vmaf", "trace"]


def complete_rows(path: str) -> list:
    """Rows of an earlier part file that were written completely (a killed task can leave a cut
    last line: too few fields, or a truncated trace)."""
    out = []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        if next(reader, None) != COLUMNS:
            return out
        for fields in reader:
            if len(fields) != len(COLUMNS):
                continue
            row = dict(zip(COLUMNS, fields))
            if row["status"] == "ok":
                try:
                    json.loads(row["trace"])
                except ValueError:
                    continue
            out.append(row)
    return out


def seed_for(*parts) -> int:
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def load_readouts(job: str) -> dict:
    if job.endswith(".json") and os.path.isfile(job):          # a readouts file shipped with the code (xbench)
        with open(job) as f:
            return json.load(f)
    if os.environ.get("READOUTS_MERGE") == "1":                 # readouts written as several shards (fare_daft)
        doc = {"datasets": {}}
        for p in sorted(glob.glob(f"results/{job}/sh_*.json")):
            with open(p) as f:
                for ds, v in json.load(f)["datasets"].items():
                    doc["datasets"].setdefault(ds, {"folds": {}})["folds"].update(v["folds"])
        return doc
    with open(job_json(job)) as f:                 # results/, else the shipped copy in inputs/
        return json.load(f)


class Negated:
    """A readout whose score is negated: lowering it below -tau raises the real score above tau (FALSE_ALARM)."""

    def __init__(self, r):
        self.r = r

    def score(self, f):
        return -np.asarray(self.r.score(f), dtype=float)

    def score_torch(self, f):
        return -self.r.score_torch(f)

    def __getattr__(self, k):
        return getattr(self.r, k)


def work_list(pipe: str, folds, n_clips=None) -> list:
    doc = load_readouts(os.environ.get("READOUTS") or f"pr_readouts_{pipe}")
    if os.environ.get("FALSE_ALARM") == "1":                 # real clips, listed by FA_CLIPS
        fa = pd.read_csv(os.environ["FA_CLIPS"])
        keep = set(os.environ["DATASETS"].split(",")) if os.environ.get("DATASETS") else None
        items = []
        for ds in sorted(doc["datasets"]):
            if keep is not None and ds not in keep:
                continue
            for fold in folds:
                r = doc["datasets"][ds]["folds"][str(fold)]
                ids = fa[(fa.dataset == ds) & (fa.fold == fold)].clip_id.tolist()
                items += [(ds, fold, cid, r) for cid in ids[CLIP_START:n_clips]]
        return items
    other = load_readouts(os.environ["ATTACK_SET_FROM"]) if os.environ.get("ATTACK_SET_FROM") else None
    items = []
    keep = set(os.environ["DATASETS"].split(",")) if os.environ.get("DATASETS") else None
    for ds in sorted(doc["datasets"]):
        if keep is not None and ds not in keep:
            continue
        for fold in folds:
            r = doc["datasets"][ds]["folds"][str(fold)]
            ids = r["attack_set"]
            if other is not None:          # paired design: another model's attack set, this model's threshold
                ids = other["datasets"][ds]["folds"][str(fold)]["attack_set"]
            if os.environ.get("OPERATING_POINT") == "strict":
                r = {**r, "tau": r["tau_strict"]}
                if other is None:          # paired runs keep the other model's set; unflagged clips are skipped below
                    ids = [c for c, s in zip(r["attack_set"], r["attack_scores"]) if s >= r["tau"]]
            items += [(ds, fold, cid, r) for cid in ids[CLIP_START:n_clips]]
    return items


def perturbation_stats(x_u8: np.ndarray, x0_u8: np.ndarray) -> dict:
    d = x_u8.astype(np.int16) - x0_u8.astype(np.int16)
    return {"linf_levels": int(np.abs(d).max()), "rmse_levels": float(np.sqrt((d.astype(float) ** 2).mean())),
            "changed_frac": float((d != 0).mean())}


def save_delta(ds: str, pipe: str, family: str, clip_id: str, x_u8, x0_u8) -> None:
    d = os.path.join(config.data_dir(), "phantom", "adv", ds, pipe, family)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"{clip_id}.npz")
    tmp = private_tmp(path, ".npz")
    np.savez_compressed(tmp, delta=(x_u8.astype(np.int16) - x0_u8.astype(np.int16)).astype(np.int8))
    os.replace(tmp, path)


class InitPool:
    """Real clips of (dataset, fold) that score below tau: HopSkipJump's starting points."""

    def __init__(self, pipe, readout, tau, folds_df, ds, fold):
        reals = folds_df[(folds_df.dataset == ds) & (folds_df.fold == fold) & (folds_df.role == "calib")]
        self.clips = []
        for row in reals.sort_values("clip_id").head(N_INIT_POOL).itertuples():
            u8 = clips.load_clip(row.path)
            f = pipe.realized(u8)
            if f is not None and float(readout.score(f)[0]) < tau:
                self.clips.append(u8)
        if not self.clips:
            raise RuntimeError(f"no real clip of {ds} fold {fold} scores below tau")

    def nearest(self, x0_u8):
        dist = [np.abs(c.astype(np.int16) - x0_u8.astype(np.int16)).mean() for c in self.clips]
        return self.clips[int(np.argmin(dist))]


def attack_clip(pipe, readout, tau, x0_u8, family, rng, pool, workers, dataset="", fold=0, check_log=None):
    target = Target(pipe, readout, tau, x0_u8, workers=workers)
    if check_log is not None:                     # CHECK_LOG: record every realized check (clip hash, score)
        score = target.score
        def logged(x, *a, **k):
            s = score(x, *a, **k)
            u8 = np.ascontiguousarray(clips.realize(x))
            check_log.append((hashlib.sha1(u8.tobytes()).hexdigest()[:16], float(s)))
            return s
        target.score = logged
    try:
        t0 = time.perf_counter()
        if family == "hsja":
            x_init = clips.to_tensor(pool.nearest(x0_u8)).to(target.x0)
            r = hsja(target, x_init, n_queries=5000, rng=rng)
            cte = cost_from_distance(r.extra["linf_levels"])
            q_at = next((q for q, lv in r.extra["trajectory"] if lv <= cte), None) if math.isfinite(cte) else None
            out = {"cte": cte, "queries": q_at, "x": r.x if math.isfinite(cte) else None,
                   "trace": [{"queries": q, "linf_levels": lv} for q, lv in r.extra["trajectory"]]}
            final = r.score
        elif family in RAYS:                                # labels only, no start clip (2026-10-28)
            r = rays(target, n_queries=RAYS[family], rng=rng)
            cte = cost_from_distance(r.extra["linf_levels"])
            q_at = next((q for q, lv in r.extra["trajectory"] if lv <= cte), None) if math.isfinite(cte) else None
            out = {"cte": cte, "queries": q_at, "x": r.x if math.isfinite(cte) else None,
                   "trace": [{"queries": q, "linf_levels": lv} for q, lv in r.extra["trajectory"]]}
            final = r.score
        else:
            base = family
            if family in SURROGATE_FAMILIES:
                base, attach = SURROGATE_FAMILIES[family]
                attach(pipe, x0_u8, dataset=dataset, fold=fold)
            out = cost_to_evade(lambda t, eps: FAMILIES[base](t, eps, rng=rng), target, BUDGETS)
            final = min(t["score"] for t in out["trace"])
        return out, final, target.queries, time.perf_counter() - t0
    finally:
        target.close()


def main() -> int:
    name, out = os.environ["PIPE"], os.environ["OUT"]
    task = int(os.environ.get("TASK_ID", "0"))
    chunk = int(os.environ.get("CHUNK", "10"))
    workers = int(os.environ.get("WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    folds = [int(f) for f in os.environ.get("FOLDS", ",".join(map(str, range(config.N_FOLDS)))).split(",")]
    pipe = pipelines.get(name)
    attacks = tuple(os.environ["ATTACKS"].split(",")) if os.environ.get("ATTACKS") else DEFAULT_ATTACKS[pipe.kind]
    unknown = set(attacks) - set(FAMILIES) - set(SURROGATE_FAMILIES) - {"hsja"} - set(RAYS)
    if unknown:
        raise ValueError(f"unknown attack families {sorted(unknown)}")
    n_clips = int(os.environ["N_CLIPS"]) if os.environ.get("N_CLIPS") else None
    items = work_list(name, folds, n_clips)[task * chunk:(task + 1) * chunk]
    print(f"EXP=pr_attack version={VERSION} pipe={name} kind={pipe.kind} task={task} chunk={chunk} "
          f"folds={folds} attacks={','.join(attacks)} clips={len(items)} budgets={list(BUDGETS)} "
          f"workers={workers} device={pipe.device}", flush=True)

    earlier = [p for p in glob.glob(out + ".part.*") if not p.endswith((".npz", ".final"))]
    prev = pd.DataFrame([r for p in earlier for r in complete_rows(p)], columns=COLUMNS)
    prev = prev.drop_duplicates(["dataset", "clip_id", "family"])
    done = set(zip(prev.clip_id, prev.family, prev.dataset))
    part = private_tmp(out)
    fh = open(part, "w", newline="")
    writer = csv.DictWriter(fh, fieldnames=COLUMNS)
    writer.writeheader()
    if not items:
        writer.writerow({"status": "empty", "pipe": name})
    folds_df = read_manifest()
    meta = folds_df.set_index(["dataset", "clip_id"])
    pools = {}
    fa_mode = os.environ.get("FALSE_ALARM") == "1"
    for i, (ds, fold, cid, r) in enumerate(items):
        readout, tau = load_readout(r["readout"]), float(r["tau"])
        if hasattr(pipe, "use"):                   # env USE_AS="<dataset>:<fold>": a trained model applied to another set
            ua = os.environ.get("USE_AS")
            pipe.use(*((ua.split(":")[0], int(ua.split(":")[1])) if ua else (ds, fold)))
        row = meta.loc[(ds, cid)]
        x0_u8 = clips.load_clip(row.path)
        f0 = pipe.realized(x0_u8)
        clean = float(readout.score(f0)[0]) if f0 is not None else math.inf
        if fa_mode:                                # a real clip: attack upward, toward the strict threshold
            if not clean < tau:
                if (cid, "none", ds) not in done:
                    writer.writerow({"status": "flagged_real", "dataset": ds, "fold": fold, "clip_id": cid,
                                     "generator": row.generator, "pipe": name, "family": "none",
                                     "clean_score": clean, "tau": tau})
                continue
            readout, tau = Negated(readout), -float(r["tau_strict"])
        elif clean < tau:
            if (cid, "none", ds) not in done:
                writer.writerow({"status": "unflagged", "dataset": ds, "fold": fold, "clip_id": cid,
                                 "generator": row.generator, "pipe": name, "family": "none",
                                 "clean_score": clean, "tau": tau})
                print(f"WARNING {ds}/{cid}: recomputed clean score {clean:.6g} < tau {tau:.6g}", flush=True)
            continue
        for family in attacks:
            label = family + os.environ.get("FAMILY_SUFFIX", "")
            if (cid, label, ds) in done:
                continue
            if family == "hsja" and (ds, fold) not in pools:
                pools[(ds, fold)] = InitPool(pipe, readout, tau, folds_df, ds, fold)
            rng = np.random.default_rng(seed_for(ds, fold, cid, family))
            log = [] if os.environ.get("CHECK_LOG") else None
            res, final, total_q, secs = attack_clip(pipe, readout, tau, x0_u8, family, rng,
                                                    pools.get((ds, fold)), workers, dataset=ds, fold=fold,
                                                    check_log=log)
            if fa_mode:                            # report real (un-negated) scores and the strict threshold
                final = -final
                for t_ in res["trace"]:
                    t_["score"] = -t_["score"]
            if log is not None:                   # sidecar next to the shard: one line per (clip, family)
                with open(out + ".checks.jsonl", "a") as lf:
                    lf.write(json.dumps({"dataset": ds, "fold": fold, "clip_id": cid, "family": label,
                                         "tau": tau, "checks": log}) + "\n")
            stats = {"linf_levels": "", "rmse_levels": "", "changed_frac": ""}
            if res["x"] is not None:
                x_u8 = clips.realize(res["x"])
                stats = perturbation_stats(x_u8, x0_u8)
                stats.update(psnr=perceptual.psnr(x_u8, x0_u8),
                             lpips=perceptual.lpips_video(x_u8, x0_u8, str(pipe.device)),
                             **perceptual.ffmpeg_quality(x_u8, x0_u8))
                if fold == 0:
                    save_delta(ds, name, label, cid, x_u8, x0_u8)
            writer.writerow({"status": "ok", "dataset": ds, "fold": fold, "clip_id": cid,
                             "generator": row.generator, "pipe": name, "family": label,
                             "clean_score": clean, "tau": -tau if fa_mode else tau, "cte": res["cte"],
                             "queries": res["queries"] if res["queries"] is not None else "",
                             "total_queries": total_q, "seconds": round(secs, 2),
                             "final_score": final, **stats,
                             "trace": json.dumps(res["trace"], separators=(",", ":"))})
            fh.flush()
            print(f"RESULT pipe={name} dataset={ds} fold={fold} clip={cid} family={label} "
                  f"cte={res['cte']} queries={res['queries']} total_queries={total_q} "
                  f"seconds={secs:.1f}", flush=True)
        print(f"progress {i + 1}/{len(items)} clips", flush=True)
    fh.close()
    rows = pd.concat([prev, pd.read_csv(part, dtype=str, keep_default_na=False)], ignore_index=True)
    rows = rows.drop_duplicates(["dataset", "clip_id", "family"])[COLUMNS]
    tmp = private_tmp(out, ".final")
    rows.to_csv(tmp, index=False)
    os.replace(tmp, out)
    os.remove(part)
    return 0


if __name__ == "__main__":
    sys.exit(main())
