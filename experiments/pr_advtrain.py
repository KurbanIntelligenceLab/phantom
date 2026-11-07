#!/usr/bin/env python3
"""Experiment harness, X11(c): adversarial fine-tuning of a readout on zeroth-order adversarials.

Task k -> (dataset, fold) = k // 5, k % 5 over the sorted datasets. Against the fold's own
readout (trained on the other folds), Square (budget EPS levels, Q queries) attacks N_ADV flagged
clips drawn from the OTHER folds (never the test fold); the realized features of every evading
adversarial join the training set as generated (label 1). The official readout is refitted, its
thresholds reset at 5% / 1% FPR on the fold's real calibration clips (original features), clean
metrics recomputed, and the attack set redrawn (flagged under the hardened readout, generators
interleaved, as in pr_readouts). Writes one JSON shard (dataset, fold, readout, tau, ...) to
$OUT; pr_advtrain_assemble.py merges the shards into a readouts document.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

from phantom import clips, config, pipelines
from phantom.attacks import Target
from phantom.attacks.zeroth_order import square
from phantom.io import private_tmp
from phantom.readout import Readout, auc, load_readout, threshold_at_fpr

VERSION = "1.0"


def interleaved_order(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = [g.iloc[rng.permutation(len(g))].assign(_rank=np.arange(len(g)))
             for _, g in df.groupby("generator", sort=True)]
    return pd.concat(parts).sort_values(["_rank", "generator"]).drop(columns="_rank")


def main() -> int:
    name, out = os.environ.get("PIPE", "codec_mv"), os.environ["OUT"]
    task = int(os.environ["TASK_ID"])
    n_adv, eps_lv, q = int(os.environ.get("N_ADV", "300")), int(os.environ.get("EPS", "2")), int(os.environ.get("Q", "1000"))
    folds = pd.read_csv("manifests/pr_folds.csv")
    ds = sorted(folds.dataset.unique())[task // config.N_FOLDS]
    fold = task % config.N_FOLDS
    with open(f"results/pr_readouts_{name}/sh_0000.json") as f:
        base = json.load(f)["datasets"][ds]["folds"][str(fold)]
    readout0, tau0 = load_readout(base["readout"]), float(base["tau"])
    feats = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(f"results/pr_feat_{name}/sh_*.csv"))])
    cols = [c for c in feats.columns if c not in ("dataset", "clip_id", "valid", "error")]
    df = folds[folds.dataset == ds].merge(feats, on=["dataset", "clip_id"])
    df = df[df.valid == 1]
    train, test = df[df.fold != fold], df[df.fold == fold]
    flagged = train[(train.label == 1) & (readout0.score(train[cols].to_numpy()) >= tau0)]
    pick = flagged.sample(n=min(n_adv, len(flagged)), random_state=fold)
    pipe = pipelines.get(name)
    print(f"EXP=pr_advtrain version={VERSION} pipe={name} dataset={ds} fold={fold} n_adv={len(pick)} "
          f"eps_levels={eps_lv} q={q}", flush=True)
    adv = []
    for i, row in enumerate(pick.itertuples(index=False)):
        t = Target(pipe, readout0, tau0, clips.load_clip(row.path))
        res = square(t, eps_lv / 255, n_queries=q, rng=np.random.default_rng(i))
        if res.evaded:
            f = pipe.realized(clips.realize(res.x))
            if f is not None:
                adv.append(f)
        if (i + 1) % 25 == 0:
            print(f"progress {i + 1}/{len(pick)} evaded={len(adv)}", flush=True)
    x_tr = np.concatenate([train[cols].to_numpy(), np.asarray(adv).reshape(-1, len(cols))])
    y_tr = np.concatenate([train.label.to_numpy(), np.ones(len(adv), int)])
    r = Readout.fit(x_tr, y_tr)
    s = r.score(test[cols].to_numpy())
    test = test.assign(score=s)
    reals, gens = test[test.role == "calib"], test[test.role == "attack"]
    tau, tau_strict = threshold_at_fpr(reals.score.to_numpy(), config.FPR), threshold_at_fpr(reals.score.to_numpy(), config.FPR_STRICT)
    order = interleaved_order(gens[gens.score >= tau], seed=fold)
    doc = {"dataset": ds, "fold": fold, "readout": r.to_dict(), "tau": tau, "tau_strict": tau_strict,
           "auc": auc(test.score, test.label), "tpr": float((gens.score >= tau).mean()),
           "tpr_strict": float((gens.score >= tau_strict).mean()), "fpr_realized": float((reals.score >= tau).mean()),
           "n_adv_attempted": int(len(pick)), "n_adv_used": int(len(adv)),
           "attack_set": order.clip_id.head(config.N_ATTACK).tolist(),
           "attack_scores": [float(v) for v in order.score.head(config.N_ATTACK)],
           "per_generator": {}, "n_train": int(len(x_tr)), "n_calib": int(len(reals)), "n_pool": int(len(gens)),
           "n_invalid": 0, "auc_before": base["auc"], "tpr_before": base["tpr"]}
    tmp = private_tmp(out)
    with open(tmp, "w") as f:
        json.dump(doc, f)
    os.replace(tmp, out)
    print(f"RESULT exp=pr_advtrain dataset={ds} fold={fold} adv_used={len(adv)}/{len(pick)} "
          f"auc_before={base['auc']:.4f} auc_after={doc['auc']:.4f} tpr_before={base['tpr']:.3f} "
          f"tpr_after={doc['tpr']:.3f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
