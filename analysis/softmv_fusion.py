#!/usr/bin/env python3
"""Fuse the soft-motion detector with a strong clean detector (OR rule) and report clean and robust detection.

Inputs: per-clip test scores of experiments/softmv_train.py (results/softmv_train/ and results/softmv_robust/
scores_*.csv: clean logit, and per budget e the certified lower bound (small arch) or the attacked logit (mobile arch);
pull them with `slurmboard sync pull <job>`), and the clean stream's per-clip features scored by its fold readout
(results_csv/merged/pr_feat_<pipe>.csv, results/pr_readouts_<pipe>/sh_0000.json).

Per dataset, variant, arch, training budget and fold: the OR detector flags a clip when either branch clears its
threshold, with both thresholds at a common per-branch FPR chosen so that the union FPR on the fold's real clips is 5%
(phantom.readout.or_thresholds). Reports the motion branch alone (AUC, TPR at its own 5% threshold, robust TPR), the
fused clean AUC (min per-branch p-value over the real clips) and TPR, and the robust floor: the share of generated
clips whose motion lower bound clears the motion branch's OR threshold, i.e. what the fused detector still catches when
the attacker fully evades the clean stream. Prints one key=value line per configuration (mean over the folds present)
and writes results_csv/softmv_fusion.csv.

    python analysis/softmv_fusion.py [CLEAN_PIPE=stream]
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from phantom.readout import load_readout, or_thresholds  # noqa: E402

EPS = (1, 2, 4)


def clean_scores(pipe: str) -> pd.DataFrame:
    f = pd.read_csv(f"results_csv/merged/pr_feat_{pipe}.csv")
    f = f[f.valid == 1]
    cols = [c for c in f.columns if c.startswith(f"{pipe}_")]
    doc = json.load(open(f"results/pr_readouts_{pipe}/sh_0000.json"))
    if not cols:                                     # some feature files store unprefixed columns (flow_ts, codec_mv)
        cols = [c for c in f.columns if c not in ("dataset", "clip_id", "valid", "error", "task_id")]
        n_w = len(next(iter(next(iter(doc["datasets"].values()))["folds"].values()))["readout"]["w"])
        if len(cols) != n_w:
            raise ValueError(f"{pipe}: {len(cols)} feature columns vs {n_w} readout weights")
    out = []
    for ds, d in doc["datasets"].items():
        g = f[f.dataset == ds]
        for fold, r in d["folds"].items():
            s = load_readout(r["readout"]).score(g[cols].to_numpy(float))
            out.append(pd.DataFrame({"dataset": ds, "fold": int(fold), "clip_id": g.clip_id.to_numpy(), "c": s}))
    return pd.concat(out, ignore_index=True)


def pvalue(real: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Share of real scores at or above each score (lower = more generated-looking)."""
    r = np.sort(real)
    return 1.0 - np.searchsorted(r, s, side="left") / len(r)


def main() -> int:
    pipe = dict(a.split("=") for a in sys.argv[1:]).get("CLEAN_PIPE", "stream")
    files = sorted(glob.glob("results/softmv_train/scores_*.csv") + glob.glob("results/softmv_robust/scores_*.csv"))
    if not files:
        print("no per-clip scores yet (sync pull softmv_train / softmv_robust)")
        return 1
    m = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    m = m.drop_duplicates(["dataset", "variant", "arch", "train_eps", "fold", "clip_id"], keep="last")
    c = clean_scores(pipe)
    rows = []
    for key, g in m.groupby(["dataset", "variant", "arch", "train_eps", "fold"]):
        ds, variant, arch, e_tr, fold = key
        g = g.merge(c[(c.dataset == ds) & (c.fold == fold)][["clip_id", "c"]], on="clip_id", how="inner")
        real, gen = g[g.label == 0], g[g.label == 1]
        if len(real) < 50 or len(gen) < 50:
            continue
        y = np.r_[np.zeros(len(real)), np.ones(len(gen))]
        tau_m = float(np.quantile(real.score, 0.95))
        tm, tc = or_thresholds(real.score.to_numpy(), real.c.to_numpy(), 0.05)
        pm = lambda s: pvalue(real.score.to_numpy(), s)
        pc = lambda s: pvalue(real.c.to_numpy(), s)
        fused = -np.minimum(np.r_[pm(real.score.to_numpy()), pm(gen.score.to_numpy())],
                            np.r_[pc(real.c.to_numpy()), pc(gen.c.to_numpy())])
        row = {"dataset": ds, "variant": variant, "arch": arch, "train_eps": e_tr, "fold": fold, "clean_pipe": pipe,
               "n_real": len(real), "n_gen": len(gen),
               "m_auc": roc_auc_score(y, np.r_[real.score, gen.score]), "m_tpr": float(np.mean(gen.score >= tau_m)),
               "c_auc": roc_auc_score(y, np.r_[real.c, gen.c]),
               "f_auc": roc_auc_score(y, fused), "f_fpr": float(np.mean((real.score >= tm) | (real.c >= tc))),
               "f_tpr": float(np.mean((gen.score >= tm) | (gen.c >= tc)))}
        for e in EPS:
            row[f"m_rob{e}"] = float(np.mean(gen[f"lb{e}"] >= tau_m))
            row[f"f_floor{e}"] = float(np.mean(gen[f"lb{e}"] >= tm))
        rows.append(row)
    r = pd.DataFrame(rows)
    os.makedirs("results_csv", exist_ok=True)
    r.to_csv("results_csv/softmv_fusion.csv", index=False)
    print(f"EXP=softmv_fusion clean_pipe={pipe} configs={len(r)} files={len(files)}")
    num = [k for k in r.columns if k.startswith(("m_", "c_", "f_"))]
    agg = r.groupby(["dataset", "variant", "arch", "train_eps"])[num].mean().round(3)
    agg["folds"] = r.groupby(["dataset", "variant", "arch", "train_eps"]).size()
    for k, row in agg.iterrows():
        print("ds={} variant={} arch={} train_eps={} ".format(*k) + " ".join(f"{c}={row[c]:g}" for c in agg.columns))
    return 0


if __name__ == "__main__":
    sys.exit(main())
