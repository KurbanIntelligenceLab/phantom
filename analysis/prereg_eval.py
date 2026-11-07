#!/usr/bin/env python3
"""Score the pre-registered prediction for STREAM-MV on GenVidBench (paper/PLAN.md §8c; frozen in
results_csv/prereg/streammv_gvb_prediction.txt, 2026-10-04 16:05 UTC, before the attack shards were read).

Clips: the first 100 GVB attack-set clips of fold 0 (the X6 clips with a measured z; attack tasks 40-59).
For each predicted family: observed evasion at 1/255 on all clips and on z >= 3 clips, and z50 (probit over
clips, 300-sample bootstrap 90% interval), against the prediction; a family passes if |z50 - predicted| <= 0.8.
Square is predicted beyond z50 = 6. Sensitivity: the same on the clips of tasks 43-59 only (rows the cluster
could not have begun writing before the freeze).

    python analysis/prereg_eval.py       # prints a table, writes results_csv/prereg/streammv_gvb_outcome.csv
prereg_keys() returns the paper keys (prereg.*); pr_fill.py calls it.
"""
from __future__ import annotations

import json
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pr_law import probit_z50  # noqa: E402
from pr_spearhead import attacks  # noqa: E402
from pr_twin import zt  # noqa: E402
from pr_stats import keyed_rng  # noqa: E402

TOL = 0.8
PRED_FILE = os.path.join(ROOT, "results_csv", "prereg", "streammv_gvb_prediction.txt")


def predictions() -> dict:
    out = {}
    for line in open(PRED_FILE):
        m = re.match(r"PREDICT (\S+)\s+n=\s*(\d+) s=([+-][\d.]+): ASR@1 all X6 clips=([\d.]+)\s+z>=3 \((\d+) clips\)=([\d.]+)\s+z50=([\d.-]+)", line)
        if m:
            out[m.group(1)] = {"n": int(m.group(2)), "asr": float(m.group(4)), "asr_z3": float(m.group(6)),
                               "z50": float(m.group(7))}
    return out


def x6_clips():
    """GVB attack-set clips of fold 0 in work-list order; index i is handled by attack task 40 + i // 5."""
    doc = json.load(open(os.path.join(ROOT, "results", "pr_readouts_stream_mv", "sh_0000.json")))
    ids = doc["datasets"]["gvb"]["folds"]["0"]["attack_set"][:100]
    return pd.Series([40 + i // 5 for i in range(len(ids))], index=ids, name="task")


def evaluate():
    pred = predictions()
    tasks = x6_clips()
    z = zt("stream_mv").loc["gvb"].z
    d = attacks("stream_mv")
    d = d[(d.dataset == "gvb") & d.clip_id.isin(tasks.index)]
    w = d.pivot_table(index="clip_id", columns="family", values="cte", aggfunc="first").join(z, how="left")
    w = w.join(tasks)
    rng = np.random.default_rng(0)
    rows = []
    for subset, sel in (("all", w.index == w.index), ("tasks43to59", (w.task >= 43).to_numpy())):
        ws = w[sel]
        for fam in list(pred) + ["square"]:
            if fam not in ws:
                continue
            g = ws[[fam, "z"]].dropna()
            if len(g) < 15:
                continue
            zz, yy = g.z.to_numpy(), (g[fam] <= 1).to_numpy()
            z50 = probit_z50(zz, yy)
            r = keyed_rng("prereg", subset, fam)
            boots = [probit_z50(zz[i], yy[i]) for i in (r.integers(0, len(g), len(g)) for _ in range(300))]
            lo, hi = np.nanpercentile(np.clip(boots, -20, 30), [5, 95])
            p = pred.get(fam)
            ok = (abs(z50 - p["z50"]) <= TOL) if p else bool(z50 > 6)
            rows.append({"subset": subset, "family": fam, "clips": len(g), "asr": float(yy.mean()),
                         "asr_z3": float(yy[zz >= 3].mean()) if (zz >= 3).any() else np.nan, "n_z3": int((zz >= 3).sum()),
                         "z50": z50, "lo": lo, "hi": hi, "pred_asr": p["asr"] if p else np.nan,
                         "pred_asr_z3": p["asr_z3"] if p else np.nan, "pred_z50": p["z50"] if p else np.nan,
                         "passed": int(ok)})
    return pd.DataFrame(rows)


def prereg_keys(write: bool = False) -> dict:
    if not os.path.exists(PRED_FILE):
        return {}
    r = evaluate()
    if write:
        r.to_csv(os.path.join(ROOT, "results_csv", "prereg", "streammv_gvb_outcome.csv"), index=False)
    keys = {}
    pc = lambda v: "--" if not np.isfinite(v) else f"{100 * v:.0f}\\%"
    for x in r.itertuples():
        tag = "" if x.subset == "all" else ".s"
        keys[f"prereg.asr.{x.family}{tag}"] = pc(x.asr)
        keys[f"prereg.asrz3.{x.family}{tag}"] = pc(x.asr_z3)
        keys[f"prereg.z50.{x.family}{tag}"] = "$>$30" if x.z50 > 30 else f"{x.z50:.2f}"
        keys[f"prereg.pass.{x.family}{tag}"] = "yes" if x.passed else "no"
    for subset, tag in (("all", ""), ("tasks43to59", ".s")):
        g = r[(r.subset == subset) & r.family.isin(list(predictions()))]
        if len(g):
            keys[f"prereg.maxdev{tag}"] = f"{float((g.z50 - g.pred_z50).abs().max()):.2f}"
            keys[f"prereg.npass{tag}"] = str(int(g["passed"].sum()))
            keys[f"prereg.nfam{tag}"] = str(len(g))
            keys[f"prereg.clips{tag}"] = str(int(g.clips.max()))
    return keys



def prereg2_keys() -> dict:
    """Pre-registered prediction 2 (frozen 2026-10-07 19:45:54 UTC in results_csv/prereg/codecmv_neg_prediction.txt,
    before job attack_codec_mv_neg existed): on Codec-MV, PGD with 10 checks along the negated S3 proxy reaches
    s_neg beyond its random twin (dz50 against pgd_rand, analysis/pr_twin.py), to within 0.5 on each benchmark."""
    pred = {"gvb": 0.34, "aigvd": 0.27}
    f = os.path.join(ROOT, "results_csv", "pr_twin.csv")
    if not os.path.exists(f):
        return {}
    t = pd.read_csv(f)
    sg = lambda v: (f"$-${abs(v):.2f}" if v < 0 else f"{v:.2f}")
    keys, held = {}, 0
    for ds, s in pred.items():
        r = t[(t["pipe"] == "codec_mv") & (t["dataset"] == ds) & (t["family"] == "pgd_neg_s3")]
        if not len(r):
            return {}
        r = r.iloc[0]
        dev = abs(float(r.dz50) - s)
        ok = dev <= 0.5 and not int(r.saturated)
        held += int(ok)
        keys[f"prereg2.pred.{ds}"] = f"{s:.2f}"
        keys[f"prereg2.dz.{ds}"] = sg(float(r.dz50))
        keys[f"prereg2.lo.{ds}"] = sg(float(r.lo))
        keys[f"prereg2.hi.{ds}"] = sg(float(r.hi))
        keys[f"prereg2.dev.{ds}"] = f"{dev:.2f}"
        keys[f"prereg2.out.{ds}"] = f"{max(dev - 0.5, 0.0):.2f}"
        keys[f"prereg2.held.{ds}"] = "held" if ok else "missed"
    keys["prereg2.nheld"] = str(held)
    return keys

def main() -> int:
    r = evaluate()
    r.to_csv(os.path.join(ROOT, "results_csv", "prereg", "streammv_gvb_outcome.csv"), index=False)
    pd.set_option("display.width", 200)
    print(r.round(3).to_string(index=False))
    print(f"RESULT exp=prereg_eval rows={len(r)} -> results_csv/prereg/streammv_gvb_outcome.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
