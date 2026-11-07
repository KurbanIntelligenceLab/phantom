"""Frame-timing controls for the supplement's data section (review R1, 2026-10-11).

GVB clips were stored at a constant 8 fps (FFmpeg -r 8), which repeats every frame of the 4 fps Text2Video-Zero
(t2vz) clips; AIGVD keeps source rates, so its real clips run at 7.49-8.33 fps against 8.00 fps for every generator.
This module measures (1) robust accuracy of the motion-vector detectors on GVB without t2vz, (2) how well the
frame interval alone separates real from generated AIGVD clips and how much the detectors' clean AUC depends on it,
and (3) the share of clips with repeated frames per GVB source. Keys ft.*; pr_fill.py merges them.

    python analysis/frame_timing.py        # prints the keys
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))


def pct(v: float, nd: int = 0) -> str:
    return f"{100 * v:.{nd}f}\\%"


def excl_t2vz(keys: dict) -> None:
    """Robust accuracy at 1/255 on GVB fold 0 without t2vz, with Table 2's families and core rule."""
    from pr_spearhead import FO_1000, FO_STD, RAND, ZO, attacks, set_cost
    folds = pd.read_csv(os.path.join(ROOT, "manifests", "pr_folds.csv"))
    gen_of = dict(zip(zip(folds.dataset, folds.clip_id), folds.generator))
    every = FO_STD | FO_1000 | RAND | ZO | {"hsja"}
    for pipe in ("stream_mv", "codec_mv", "mv_cnn", "mv_mobile"):
        try:
            d = attacks(pipe)
        except ValueError:                      # no attack results yet
            continue
        w = d[d.dataset == "gvb"].pivot_table(index="clip_id", columns="family", values="cte", aggfunc="first")
        core = set_cost(w, FO_STD).notna() & w.get("square", pd.Series(np.nan, index=w.index)).notna()
        w = w[core]
        keep = pd.Series([gen_of[("gvb", c)] != "t2vz" for c in w.index], index=w.index)
        fo, al = set_cost(w[keep], FO_STD).dropna(), set_cost(w[keep], every).dropna()
        keys[f"ft.n.gvb.{pipe}.nott2vz"] = str(int(keep.sum()))
        keys[f"ft.racc1.fo.gvb.{pipe}.nott2vz"] = pct(float((fo > 1).mean()))
        keys[f"ft.racc1.all.gvb.{pipe}.nott2vz"] = pct(float((al > 1).mean()))
        keys[f"ft.gap1.gvb.{pipe}.nott2vz"] = f"{100 * (float((fo > 1).mean()) - float((al > 1).mean())):.0f}"


def interval(keys: dict) -> None:
    """AIGVD: source rates of the real clips, AUC of the frame interval alone, and each detector's fold-0 clean AUC
    against only the reals whose interval matches the generated clips (23.976/24 fps) vs against all reals."""
    from sklearn.metrics import roc_auc_score
    from phantom.readout import load_readout
    f = pd.read_csv(os.path.join(ROOT, "manifests", "pr_folds.csv"))
    a = f[f.dataset == "aigvd"].copy()
    a["dev"] = (a.fps / np.maximum(1, np.round(a.fps / 8)) - 8).abs()      # the harness keeps every round(r/8)-th frame
    real = a[a.label == 0]
    share = lambda lo, hi: float(((real.fps >= lo) & (real.fps <= hi)).mean())
    keys["ft.aigvd.real.30"] = pct(share(29.96, 30.001))
    keys["ft.aigvd.real.25"] = pct(share(24.999, 25.001))
    keys["ft.aigvd.real.24"] = pct(share(23.97, 24.001))
    keys["ft.aigvd.interval.auc"] = f"{roc_auc_score(a.label, -a.dev):.2f}"
    fprs = []
    for pipe in ("codec_mv", "stream_mv", "flow_ts", "mv_mobile"):
        files = sorted(glob.glob(os.path.join(ROOT, "results", f"pr_feat_{pipe}", "sh_*.csv")))
        if not files or not os.path.exists(os.path.join(ROOT, "results", f"pr_readouts_{pipe}", "sh_0000.json")):
            continue
        feats = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
        cols = [c for c in feats.columns if c not in ("dataset", "clip_id", "valid", "error")]
        r0 = json.load(open(os.path.join(ROOT, "results", f"pr_readouts_{pipe}", "sh_0000.json")))["datasets"]["aigvd"]["folds"]["0"]
        d = a[a.fold == 0].merge(feats, on=["dataset", "clip_id"], how="left", validate="one_to_one")
        d = d[d.valid == 1].copy()
        d["score"] = load_readout(r0["readout"]).score(d[cols].to_numpy())
        gen, rl = d[d.label == 1], d[d.label == 0]
        auc = lambda rr: roc_auc_score(pd.concat([rr, gen]).label, pd.concat([rr, gen]).score)
        keys[f"ft.aigvd.auc.all.{pipe}"] = f"{auc(rl):.2f}"
        keys[f"ft.aigvd.auc.24.{pipe}"] = f"{auc(rl[rl.dev <= 0.05]):.2f}"
        for lo, hi in ((29.96, 30.001), (24.999, 25.001), (23.97, 24.001)):
            sub = rl[(rl.fps >= lo) & (rl.fps <= hi)]
            fprs.append(float((sub.score >= r0["tau"]).mean()))
    if fprs:
        keys["ft.aigvd.fpr.lo"], keys["ft.aigvd.fpr.hi"] = pct(min(fprs)), pct(max(fprs))


def duplication(keys: dict) -> None:
    """Share of clips whose frames come in repeated pairs: the global RAFT flow of the 11-frame clip alternates
    between motion and none (mean |change| over mean flow > 1.5, autocorrelation first crossing zero at lag 1)."""
    folds = pd.read_csv(os.path.join(ROOT, "manifests", "pr_folds.csv"))[["dataset", "clip_id", "generator", "label"]]
    files = sorted(glob.glob(os.path.join(ROOT, "results", "pr_feat_flow_ts", "sh_*.csv")))
    if not files:
        return
    f = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    d = folds.merge(f, on=["dataset", "clip_id"], how="left")
    d["dup"] = (d.mv_temporal_diff / d.mean_mv_mag > 1.5) & (d.acf_first_zero_median == 1)
    g = d[d.dataset == "gvb"].groupby("generator").dup.mean()
    keys["ft.dup.gvb.t2vz"] = pct(float(g.get("t2vz", np.nan)), 1)
    others = g.drop("t2vz", errors="ignore")
    keys["ft.dup.gvb.other.max"] = pct(float(others.max()), 1) if len(others) else "--"


def frame_timing_keys() -> dict:
    keys: dict = {}
    for step in (excl_t2vz, interval, duplication):
        try:
            step(keys)
        except (FileNotFoundError, KeyError, ValueError) as e:
            print(f"WARNING frame_timing.{step.__name__}: {e}", flush=True)
    return keys


if __name__ == "__main__":
    k = frame_timing_keys()
    for key in sorted(k):
        print(key, k[key])
