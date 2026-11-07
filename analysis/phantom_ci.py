#!/usr/bin/env python3
"""Paired 95% intervals on each phantom (fold 0, 1/255), for paper Sec. 3.2 (review of 2026-11-03, item 6).

The phantom of a detector and benchmark is robust accuracy under the standard gradient evaluation (grad.) minus robust
accuracy under all attacks, on Table 2's clips (pr_spearhead's core rule). Per clip, d = 1[grad. leaves it flagged]
- 1[all attacks leave it flagged]; all attacks contain grad., so d is 0 or 1 and the phantom is the mean of d. The
interval is a 95% percentile bootstrap over clips of that mean (2,000 resamples), so it is paired by construction.
Also the interval of the pre-registered MV-CNN rule's statistic (S3Cal-1k evasion on GVB clips with z >= 3).

Keys
  sp.ph.<ds>.<pipe>                       phantom in percentage points (mean of d)
  sp.phci.lo.<ds>.<pipe>, sp.phci.hi.<ds>.<pipe>   its 95% paired bootstrap interval (percentage points)
  sp.phci.mvlo.min, sp.phci.mvlo.max      smallest and largest lower bound over the motion-vector detectors' pairs
  sp.phci.mvlo.minpair                    the pair with the smallest lower bound (for the text)
  sp.asrci1.pgd_s3cal_many.gvb.mv_cnn.z3.lo / .hi   95% bootstrap interval of the lead rule's statistic

    python analysis/phantom_ci.py      # prints the keys
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pr_spearhead import (ALL_ATT, FO_1000, FO_STD, MV_PIPES, PIPES, RAND, ZO, attacks, dispersion,  # noqa: E402
                            set_cost)
from pr_stats import keyed_rng  # noqa: E402

ALL = ALL_ATT
CONTROLS = ("clip_lp", "restrav", "flow_ts", "clip_h264", "stream")
N_BOOT = 2000


def _core(pipe: str, w: pd.DataFrame) -> pd.Series:
    """Table 2's clips: those on which the gradient evaluation and Square (controls: any score attack) finished."""
    fo = set_cost(w, FO_STD)
    if pipe in CONTROLS:
        return fo.notna() & set_cost(w, ZO).notna()
    return fo.notna() & w.get("square", pd.Series(np.nan, index=w.index)).notna()


def _boot(x: np.ndarray, *seed) -> tuple:
    b = keyed_rng(*seed).choice(x, size=(N_BOOT, len(x)), replace=True).mean(1)
    lo, hi = np.quantile(b, [0.025, 0.975])
    return float(lo), float(hi)


def phantom_ci_keys() -> dict:
    keys, mvlo = {}, {}
    for pipe in PIPES:
        try:
            d = attacks(pipe)
        except ValueError:
            continue
        for ds in ("gvb", "aigvd"):
            w = d[d.dataset == ds].pivot_table(index="clip_id", columns="family", values="cte", aggfunc="first")
            if w.empty:
                continue
            w = w[_core(pipe, w)]
            fo, al = set_cost(w, FO_STD), set_cost(w, ALL)
            ok = fo.notna() & al.notna()
            if not ok.sum():
                continue
            diff = ((fo[ok] > 1).astype(float) - (al[ok] > 1).astype(float)).to_numpy()
            lo, hi = _boot(diff, "phci", ds, pipe)
            keys[f"sp.ph.{ds}.{pipe}"] = f"{100 * diff.mean():.0f}"
            keys[f"sp.phci.lo.{ds}.{pipe}"] = f"{100 * lo:.0f}"
            keys[f"sp.phci.hi.{ds}.{pipe}"] = f"{100 * hi:.0f}"
            if pipe in MV_PIPES:
                mvlo[(ds, pipe)] = 100 * lo
    if mvlo:
        (ds_min, p_min), v_min = min(mvlo.items(), key=lambda kv: kv[1])
        keys["sp.phci.mvlo.min"] = f"{v_min:.0f}"
        keys["sp.phci.mvlo.max"] = f"{max(mvlo.values()):.0f}"
        keys["sp.phci.mvlo.minpair"] = f"{p_min}.{ds_min}"
        lo3 = [v for (ds, p), v in mvlo.items() if p != "codec_mv"]      # the three detectors with a clear phantom
        if lo3:
            keys["sp.phci.mv3lo.min"], keys["sp.phci.mv3lo.max"] = f"{min(lo3):.0f}", f"{max(lo3):.0f}"
    # the pre-registered rule for MV-CNN: S3Cal with 1,000 checks, share of GVB clips with z >= 3 evaded at 1/255
    try:
        d = attacks("mv_cnn")
        z, _ = dispersion("mv_cnn")
        w = d[d.dataset == "gvb"].pivot_table(index="clip_id", columns="family", values="cte", aggfunc="first")
        w = w[_core("mv_cnn", w)].join(z.loc["gvb"].rename("z"), how="left")
        c = w.loc[w.z >= 3, "pgd_s3cal_many"].dropna()
        if len(c):
            ev = (c <= 1).to_numpy(float)
            lo, hi = _boot(ev, "asrci1", "pgd_s3cal_many", "gvb", "mv_cnn", "z3")
            keys["sp.asrci1.pgd_s3cal_many.gvb.mv_cnn.z3.n"] = str(len(c))
            keys["sp.asrci1.pgd_s3cal_many.gvb.mv_cnn.z3.lo"] = f"{100 * lo:.0f}\\%"
            keys["sp.asrci1.pgd_s3cal_many.gvb.mv_cnn.z3.hi"] = f"{100 * hi:.0f}\\%"
    except (KeyError, ValueError):
        pass
    return keys


def main() -> int:
    keys = phantom_ci_keys()
    for k, v in sorted(keys.items()):
        print(f"{k} = {v}")
    print(f"RESULT exp=phantom_ci keys={len(keys)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
