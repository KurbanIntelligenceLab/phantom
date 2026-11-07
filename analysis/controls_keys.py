#!/usr/bin/env python3
"""Keys of the two controls of review 2026-11-03 (fold 0, 1/255).

Standard BPDA (sp.bpda.*): on each motion-vector detector, the clips on which PGD and APGD ran as standard BPDA (forward
pass on the realized motion field, backward pass through the main proxy). Robust accuracy under the gradient evaluation
without BPDA, BPDA alone, the gradient evaluation with BPDA and all attacks, on the same clips.

Poor proxy (sp.poor.*): Flow-TS and CLIP-LP attacked by PGD along a blend w sign(g) + (1 - w) n of the exact gradient
sign and Gaussian noise (w = 0.2%, 0.5%, 1%), against Square and SimBA on the same clips: the share of flagged clips
each evades, over all clips and those with headroom z >= 3, and the blends' shifts from the slope probes.

    python analysis/controls_keys.py        # prints the keys
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pr_spearhead as sp  # noqa: E402

POOR = ("pgd_mix0p2", "pgd_mix0p5", "pgd_mix1")


def pct(v):
    return "--" if v is None or not np.isfinite(v) else f"{100 * v:.0f}\\%"


def wide(pipe, ds):
    d = sp.attacks(pipe)
    return d[d.dataset == ds].pivot_table(index="clip_id", columns="family", values="cte", aggfunc="first")


def bpda_keys() -> dict:
    keys, drops, gaps = {}, [], []
    for pipe in sp.MV_PIPES:
        for ds in ("gvb", "aigvd"):
            w = wide(pipe, ds)
            st = [c for c in w.columns if c in sp.BPDA]
            if not st:
                continue
            nob = sp.set_cost(w, sp.FO_STD - sp.BPDA)
            bp = w[st].min(axis=1)
            grad = sp.set_cost(w, sp.FO_STD)
            allc = sp.set_cost(w, sp.ALL_ATT)
            sel = nob.notna() & w[st].notna().all(axis=1) & w.get("square", pd.Series(np.nan, index=w.index)).notna()
            k = f"{ds}.{pipe}"
            keys[f"sp.bpda.n.{k}"] = str(int(sel.sum()))
            for name, c in (("nobpda", nob), ("bpda", bp), ("grad", grad), ("all", allc)):
                keys[f"sp.bpda.racc1.{name}.{k}"] = pct(float((c[sel] > 1).mean()))
            keys[f"sp.bpda.only.{k}"] = str(int(((bp[sel] <= 1) & (nob[sel] > 1)).sum()))
            drops.append(100 * float((nob[sel] > 1).mean() - (grad[sel] > 1).mean()))
            gaps.append((100 * float((grad[sel] > 1).mean() - (allc[sel] > 1).mean()), k))
    if drops:
        keys["sp.bpda.drop.max"] = f"{max(drops):.0f}"
        keys["sp.bpda.gap.max"] = f"{max(gaps)[0]:.0f}"
    return keys


def poor_keys(shifts: dict | None = None) -> dict:
    keys = {}
    for pipe in ("flow_ts", "clip_lp"):
        z, _ = sp.dispersion(pipe)
        for ds in ("gvb", "aigvd"):
            w = wide(pipe, ds)
            if not all(f in w.columns for f in POOR):
                continue
            zz = z.loc[ds].reindex(w.index) if ds in z.index.get_level_values(0) else pd.Series(np.nan, index=w.index)
            ok = w[list(POOR) + ["square", "simba"]].notna().all(axis=1)
            for sub, sel in (("", ok), (".z3", ok & (zz >= 3))):
                keys[f"sp.poor.n.{ds}.{pipe}{sub}"] = str(int(sel.sum()))
                for fam in POOR + ("square", "simba"):
                    keys[f"sp.poor.asr1.{fam}.{ds}.{pipe}{sub}"] = pct(float((w.loc[sel, fam] <= 1).mean()))
                poor = w.loc[sel, list(POOR)].min(axis=1)
                keys[f"sp.poor.asr1.anypoor.{ds}.{pipe}{sub}"] = pct(float((poor <= 1).mean()))
    if shifts:
        s = [v for k, v in shifts.items() if "_mix0p" in k and k.split(".")[1] in ("flow_ts", "clip_lp")]
        if s:
            keys["sp.poor.s.lo"], keys["sp.poor.s.hi"] = f"{min(s):.1f}", f"{max(s):.1f}"
    return keys


def shift_values() -> dict:
    import pr_twin as tw
    out = {}
    for pipe in ("flow_ts", "clip_lp"):
        for (ds, proxy), v in tw.shifts(pipe, tw.zt(pipe)).items():
            out[f"{ds}.{pipe}.{proxy}"] = float(v["s"])
    return out


def controls_keys() -> dict:
    keys = bpda_keys()
    keys.update(poor_keys(shift_values()))
    return keys


if __name__ == "__main__":
    for k, v in sorted(controls_keys().items()):
        print(k, v)
