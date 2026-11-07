#!/usr/bin/env python3
"""Experiment harness, stage 3: readouts, operating points, clean metrics and attack sets.

For one pipeline (env PIPE) and every dataset and fold f of manifests/pr_folds.csv:
  * fit the audited readout on the valid clips of all OTHER folds (both roles, both classes);
  * set tau (FPR 5%) and tau_strict (FPR 1%) on the valid calib (real) clips of fold f;
  * report AUC and TPR on fold f's test clips (its calib reals + its attack-pool generated clips),
    overall and per generator;
  * choose the attack set: fold f's valid attack-pool clips that are flagged at tau, visited in a
    fixed order that interleaves generators, truncated to config.N_ATTACK.
Reads results/pr_feat_<PIPE>/sh_*.csv (or the jobs in env FEAT_JOBS); writes one JSON document to $OUT. A composed pipeline
(COMPOSED, e.g. fusion_lr = codec_mv + restrav) joins its members' feature shards, which is
exactly its realized path (phantom.pipelines.FusionLR concatenates the members' features).
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from phantom import config
from phantom.io import private_tmp
from phantom.readout import OrReadout, Readout, auc, or_thresholds, threshold_at_fpr

VERSION = "1.0"
ORDER_SEED = 0
COMPOSED = {"fusion_lr": ("codec_mv", "restrav"), "fusion_or": ("codec_mv", "clip_lp")}
OR_FUSIONS = ("fusion_or",)                 # flag when either member flags (readout.OrReadout)


def load_features(pipe: str) -> pd.DataFrame:
    if pipe in COMPOSED:
        merged = None
        for part in COMPOSED[pipe]:
            df = load_features(part)
            if merged is None:
                merged = df
                continue
            merged = merged.merge(df, on=["dataset", "clip_id"], suffixes=("", "_right"),
                                  validate="one_to_one")
            merged["valid"] = ((merged.valid == 1) & (merged.valid_right == 1)).astype(int)
            merged["error"] = merged.error.fillna("").astype(str) + merged.error_right.fillna("").astype(str)
            merged = merged.drop(columns=["valid_right", "error_right"])
        return merged
    # env FEAT_JOBS (comma list, default pr_feat_<PIPE>): feature jobs whose shards together cover the manifest
    jobs = os.environ.get("FEAT_JOBS", f"pr_feat_{pipe}").split(",")
    files = sorted(f for j in jobs for f in glob.glob(f"results/{j}/sh_*.csv"))
    if not files:
        raise FileNotFoundError(f"no feature shards for {pipe}")
    feats = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if feats.duplicated(["dataset", "clip_id"]).any():
        raise AssertionError("duplicate clips across feature shards")
    return feats


def interleaved_order(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Shuffle within generator, then take one clip per generator in turn."""
    rng = np.random.default_rng(seed)
    parts = [g.iloc[rng.permutation(len(g))].assign(_rank=np.arange(len(g)))
             for _, g in df.groupby("generator", sort=True)]
    return pd.concat(parts).sort_values(["_rank", "generator"]).drop(columns="_rank")


def member_dims(pipe: str) -> list:
    meta = ("dataset", "clip_id", "valid", "error")
    return [len([c for c in pd.read_csv(sorted(glob.glob(f"results/pr_feat_{m}/sh_*.csv"))[0], nrows=1).columns
                 if c not in meta]) for m in COMPOSED[pipe]]


def fit_readout(pipe: str, train: pd.DataFrame, calib: pd.DataFrame, cols: list):
    """(readout, tau, tau_strict): the official linear readout with thresholds at the target FPRs
    on the fold's real calibration clips; for an OR fusion, the members' readouts with joint
    per-channel thresholds (flagged iff the fused score >= 0)."""
    y = train.label.to_numpy()
    if pipe not in OR_FUSIONS:
        r = Readout.fit(train[cols].to_numpy(), y)
        s = r.score(calib[cols].to_numpy())
        return r, threshold_at_fpr(s, config.FPR), threshold_at_fpr(s, config.FPR_STRICT)
    dims, parts, real, a = member_dims(pipe), [], [], 0
    for d in dims:
        c = cols[a:a + d]
        parts.append(Readout.fit(train[c].to_numpy(), y))
        real.append(parts[-1].score(calib[c].to_numpy()))
        a += d
    taus = or_thresholds(real[0], real[1], config.FPR)
    r = OrReadout(parts, dims, list(taus), [float(np.std(x)) or 1.0 for x in real])
    return r, 0.0, threshold_at_fpr(r.score(calib[cols].to_numpy()), config.FPR_STRICT)


def evaluate_fold(df: pd.DataFrame, cols: list, fold: int, pipe: str = "") -> dict:
    train = df[(df.fold != fold) & (df.valid == 1)]
    test = df[(df.fold == fold) & (df.valid == 1)]
    readout, tau, tau_strict = fit_readout(pipe, train, test[test.role == "calib"], cols)
    s = readout.score(test[cols].to_numpy())
    test = test.assign(score=s)
    reals = test[test.role == "calib"]
    gens = test[test.role == "attack"]
    flagged = interleaved_order(gens[gens.score >= tau], seed=ORDER_SEED + fold)
    per_gen = {}
    for gen, g in gens.groupby("generator"):
        both = pd.concat([reals, g])
        per_gen[gen] = {"auc": auc(both.score, both.label), "tpr": float((g.score >= tau).mean()),
                        "n": int(len(g))}
    return {
        "readout": readout.to_dict(),
        "tau": tau, "tau_strict": tau_strict,
        "auc": auc(test.score, test.label),
        "tpr": float((gens.score >= tau).mean()), "tpr_strict": float((gens.score >= tau_strict).mean()),
        "fpr_realized": float((reals.score >= tau).mean()),
        "n_train": int(len(train)), "n_calib": int(len(reals)), "n_pool": int(len(gens)),
        "n_invalid": int(((df.fold == fold) & (df.valid == 0)).sum()),
        "per_generator": per_gen,
        "attack_set": flagged.clip_id.head(config.N_ATTACK).tolist(),
        "attack_scores": [float(v) for v in flagged.score.head(config.N_ATTACK)],
    }


def main() -> int:
    pipe = os.environ["PIPE"]
    out = os.environ["OUT"]
    t0 = time.time()
    folds = pd.read_csv("manifests/pr_folds.csv")
    feats = load_features(pipe)
    cols = [c for c in feats.columns if c not in ("dataset", "clip_id", "valid", "error")]
    df = folds.merge(feats, on=["dataset", "clip_id"], how="left", validate="one_to_one")
    missing = int(df.valid.isna().sum())
    if missing:
        raise AssertionError(f"{missing} fold clips have no feature row; fix the feature job first")
    print(f"EXP=pr_readouts version={VERSION} pipe={pipe} dim={len(cols)} clips={len(df)} "
          f"valid={int(df.valid.sum())} fpr={config.FPR} n_attack={config.N_ATTACK}", flush=True)
    result = {"pipe": pipe, "version": VERSION, "fpr": config.FPR, "fpr_strict": config.FPR_STRICT,
              "datasets": {}}
    for ds, d in df.groupby("dataset", sort=True):
        per_fold = {}
        for fold in range(config.N_FOLDS):
            r = evaluate_fold(d, cols, fold, pipe)
            per_fold[str(fold)] = r
            print(f"RESULT pipe={pipe} dataset={ds} fold={fold} auc={r['auc']:.4f} tpr={r['tpr']:.3f} "
                  f"fpr_realized={r['fpr_realized']:.4f} pool={r['n_pool']} "
                  f"attack_set={len(r['attack_set'])} invalid={r['n_invalid']}", flush=True)
            if len(r["attack_set"]) < config.N_ATTACK:
                print(f"WARNING {ds} fold {fold}: only {len(r['attack_set'])} flagged clips", flush=True)
        aucs = [per_fold[str(f)]["auc"] for f in range(config.N_FOLDS)]
        result["datasets"][ds] = {"folds": per_fold, "auc_mean": float(np.mean(aucs)),
                                  "auc_sd": float(np.std(aucs, ddof=1))}
        print(f"RESULT pipe={pipe} dataset={ds} auc_mean={np.mean(aucs):.4f} "
              f"auc_sd={np.std(aucs, ddof=1):.4f}", flush=True)
    tmp = private_tmp(out)
    with open(tmp, "w") as f:
        json.dump(result, f)
    os.replace(tmp, out)
    print(f"done elapsed_s={time.time() - t0:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
