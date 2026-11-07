"""Score the pre-specified NES budget test (results_csv/prereg/nes_budget_prediction.txt, frozen 2026-10-11T15:19:07Z,
sha256 ab1f168a...; review R2-W1).

NES with 5,000 and 10,000 queries (98 and 196 realized checks) on STREAM-MV at 1/255, on the clips with a measured margin
z and a measured 1,000-check random twin. Observed reach z50: probit fit of evasion against z (pr_law.probit_z50) with a
300-sample bootstrap interval over clips. A prediction holds if the observed z50 lies within +-0.5 of it. Keys nesb.*;
pr_fill.py merges them.

    python analysis/nes_budget.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from pr_stats import keyed_rng  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

PRED = {("gvb", "nes_5k"): 3.47, ("gvb", "nes_10k"): 3.70, ("aigvd", "nes_5k"): 4.46, ("aigvd", "nes_10k"): 4.58}
TOL = 0.5
JOB = "attack_stream_mv_nes_budget"


def nes_budget_keys(n_boot: int = 300) -> dict:
    import pr_twin as ct
    from pr_law import probit_z50
    keys = {}
    mf = os.path.join(ROOT, "results_csv", "merged", f"{JOB}.csv")
    if not os.path.exists(mf):
        return keys
    d = pd.read_csv(mf)
    d = d[(d.status == "ok") & (d.fold == 0)].drop_duplicates(["dataset", "clip_id", "family"])
    d["cte"] = pd.to_numeric(d.cte, errors="coerce").fillna(np.inf)
    z = ct.zt("stream_mv")
    qrand = ct.rand_many_queries("stream_mv")
    rng = np.random.default_rng(0)
    held = []
    for ds in ("gvb", "aigvd"):
        twin_clips = set(qrand.xs(ds).index) if len(qrand) and ds in qrand.index.get_level_values(0) else set()
        for fam in ("nes_5k", "nes_10k"):
            g = d[(d.dataset == ds) & (d.family == fam)].join(z[["z"]], on=["dataset", "clip_id"]).dropna(subset=["z"])
            g = g[g.clip_id.isin(twin_clips)]
            if len(g) < 15:
                continue
            zc, y = g.z.to_numpy(), (g.cte <= 1).to_numpy()
            obs = probit_z50(zc, y)
            r = keyed_rng("nes_budget", ds, fam)
            boots = [probit_z50(zc[i], y[i]) for i in (r.integers(0, len(g), len(g)) for _ in range(n_boot))]
            lo, hi = np.nanpercentile(np.clip(boots, -15, 15), [5, 95])
            pred = PRED[(ds, fam)]
            ok = bool(abs(obs - pred) <= TOL)
            held.append(ok)
            k = f"nesb.{ds}.{fam}"
            keys.update({k + ".pred": f"{pred:.2f}", k + ".obs": f"{obs:.2f}", k + ".lo": f"{lo:.2f}", k + ".hi": f"{hi:.2f}",
                         k + ".dev": f"{obs - pred:+.2f}".replace("-", "$-$"), k + ".held": "held" if ok else "missed",
                         k + ".rate": f"{100 * y.mean():.0f}\\%", k + ".n": str(len(g))})
    if held:
        keys["nesb.npass"], keys["nesb.n"] = str(sum(held)), str(len(held))
    keys.update(compare_keys(d))
    return keys


def compare_keys(d: pd.DataFrame) -> dict:
    """On the same clips: share evaded at 1/255 by the standard gradient evaluation, NES at 1k/5k/10k queries, SimBA,
    Square and the searches together, and the share of the gap (searches over the gradient evaluation) that NES closes."""
    from pr_spearhead import FO_STD, attacks, set_cost
    keys, a = {}, attacks("stream_mv")
    for ds in ("gvb", "aigvd"):
        nb = d[d.dataset == ds].pivot_table(index="clip_id", columns="family", values="cte", aggfunc="first")
        if nb.empty:
            continue
        w = a[(a.dataset == ds) & a.clip_id.isin(nb.index)].pivot_table(index="clip_id", columns="family", values="cte",
                                                                          aggfunc="first").join(nb, how="inner")
        fo, kept = set_cost(w, FO_STD) <= 1, set_cost(w, {"square", "simba"}) <= 1
        rate = {"fo": fo.mean(), "kept": kept.mean()}
        for f in ("nes", "nes_5k", "nes_10k", "square", "simba"):
            if f in w:
                rate[f] = (w[f] <= 1).mean()
        k = f"nesb.cmp.{ds}"
        keys[k + ".n"] = str(len(w))
        for f, r in rate.items():
            keys[f"{k}.{f}"] = f"{100 * r:.0f}\\%"
        for f in ("nes", "nes_5k", "nes_10k"):
            sq = rate.get("square")                                         # the gap from grad. to Square
            if f in rate and sq is not None and sq > rate["fo"]:
                keys[f"{k}.{f}.gapclosed"] = f"{100 * (rate[f] - rate['fo']) / (sq - rate['fo']):.0f}\\%"
    return keys


if __name__ == "__main__":
    for key, val in sorted(nes_budget_keys().items()):
        print(key, val)
