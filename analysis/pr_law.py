#!/usr/bin/env python3
"""The shifted-lottery law (paper Sec. 5): z50 per attack family against zeta_n + s.

z of a clip = (clean score - tau) / sd of the score under 128 dense +-1-level draws (X6, fold 0).
For every attack family with fold-0 results on clips with z: a probit fit P(evade at 1/255 | z) =
Phi(a - b z) gives z50 = a / b, the margin (in noise sd) at which the family evades half the clips,
with a 95% bootstrap interval over clips. An attack that is not steered by the realized score and
makes n realized checks along directions with mean coherent shift s (in noise sd) should sit at
z50 = zeta_n + s, zeta_n = -Phi^-1(1 - 2^(-1/n)) (the reach of n independent draws); steered attacks
(Square, SimBA, composed X15) can exceed it. s is measured independently by the sign-symmetric slope
probes (results/pr_slope_<pipe>_<proxy>_x6, s = -(descent advantage) / sd, median over clips at one
gray level); random-direction families have s = 0 by construction.

    python analysis/pr_law.py [pipe ...]     (default: mv_cnn codec_mv)
Writes results_csv/pr_law.csv and prints one line per (pipe, dataset, family).
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from pr_stats import keyed_rng  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
# Realized checks: points at which an attack tests whether the realized detector is evaded. NES spends
# 50 of every 51 queries on its gradient estimate and tests only its iterate: (1000 - 1) // 51 = 19.
CHECKS = {"pgd": 10, "apgd": 50, "pgd_final": 1, "many": 1000, "random_iid": 1000, "smooth_iid": 1000,
          "square": 1000, "simba": 1000, "nes": 19, "nes_patch": 19, "oracle_iter": 1000, "hsja": 5000,
          "pgd_rand": 10, "pgd_rand_many": 1000}
STEERED = ("square", "simba", "nes", "hsja")
PROXY_OF = {"s3": "s3", "s3cal": "s3cal", "flow": "flow", "sscore": "sscore", "sflow": "sflow", "sbm": "sbm"}


def checks(family: str) -> int:
    if family in CHECKS:
        return CHECKS[family]
    if family.endswith("_many"):
        return 1000
    if family.endswith("_final"):
        return 1
    return 50 if family.startswith("apgd") else 10


def proxy(family: str):
    for key in sorted(PROXY_OF, key=len, reverse=True):
        if family.endswith("_" + key) or f"_{key}_" in family:
            return PROXY_OF[key]
    return None


def zeta(n: int) -> float:
    return float(-stats.norm.ppf(1 - 2 ** (-1 / n)))


def probit_z50(z: np.ndarray, y: np.ndarray) -> float:
    if y.all():
        return np.inf
    if not y.any():
        return -np.inf
    nll = lambda p: -np.sum(y * stats.norm.logcdf(p[0] - p[1] * z) + (1 - y) * stats.norm.logsf(p[0] - p[1] * z))
    res = minimize(nll, x0=[1.0, 0.5], method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-9})
    a, b = res.x
    return float(a / b) if b > 1e-6 else np.nan


def rows(pattern: str) -> pd.DataFrame:
    out = []
    for f in glob.glob(os.path.join(ROOT, pattern)):
        if f.endswith(".final") or os.path.getsize(f) == 0:
            continue
        try:
            out.append(pd.read_csv(f))
        except (ValueError, pd.errors.EmptyDataError):
            continue
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def z_of(pipe: str) -> pd.Series:
    x6 = pd.read_csv(os.path.join(ROOT, "results_csv", "merged", f"pr_dispersion_{pipe}.csv"))
    x6 = x6[(x6.status == "ok") & (x6.kind == "dense") & (x6.eps_levels == 1) & (x6.fold == 0)]
    g = x6.groupby(["dataset", "clip_id"]).first()
    return ((g.clean_score - g.tau) / g.delta_sd.replace(0, np.nan)).rename("z"), g.delta_sd.rename("sd")


def shifts(pipe: str, sd: pd.Series) -> dict:
    """Median coherent shift (noise sd) of each proxy step at one gray level, per dataset."""
    out = {}
    for path in glob.glob(os.path.join(ROOT, "results", f"pr_slope_{pipe}_*_x6")) + \
            glob.glob(os.path.join(ROOT, "results", f"pr_slope_{pipe}_sym")):
        d = rows(os.path.relpath(os.path.join(path, "sh_*"), ROOT))
        if d.empty or "descent_adv" not in d:
            continue
        d = d[(d.t_levels == 1)].join(sd, on=["dataset", "clip_id"])
        for (ds, pr), g in d.groupby(["dataset", "proxy"]):
            s = (-g.descent_adv / g.sd).replace([np.inf, -np.inf], np.nan).dropna()
            if len(s):
                out[(ds, pr)] = (float(s.median()), len(s))
    return out


def main(argv) -> int:
    pipes = argv[1:] or ["mv_cnn", "codec_mv"]
    rng = np.random.default_rng(0)
    recs = []
    for pipe in pipes:
        z, sd = z_of(pipe)
        s_of = shifts(pipe, sd)
        att = rows(f"results/pr_attack_{pipe}*/sh_*")
        att = att[(att.status == "ok") & (att.fold == 0)].drop_duplicates(["dataset", "clip_id", "family"])
        att["cte"] = pd.to_numeric(att.cte, errors="coerce").fillna(np.inf)
        acc = rows(f"results/pr_accum_{pipe}/sh_*")
        if not acc.empty:                                     # X15 arms as families
            for arm, col in (("x15_composed", "q_accum"), ("x15_uncomposed", "q_noaccept"), ("x15_dense", "q_dense")):
                a = acc[acc.dataset.isin(["gvb", "aigvd"])][["dataset", "clip_id", col]].copy()
                a["family"], a["cte"] = arm, np.where(pd.to_numeric(a[col], errors="coerce").notna(), 1.0, np.inf)
                att = pd.concat([att, a[["dataset", "clip_id", "family", "cte"]]], ignore_index=True)
        att = att.join(z, on=["dataset", "clip_id"]).dropna(subset=["z"])
        for (ds, fam), g in att.groupby(["dataset", "family"]):
            if len(g) < 15 or "@" in fam:
                continue
            zz, yy = g.z.to_numpy(), (g.cte <= 1).to_numpy()
            z50 = probit_z50(zz, yy)
            r = keyed_rng("law", pipe, ds, fam)
            boots = [probit_z50(zz[i], yy[i]) for i in (r.integers(0, len(g), len(g)) for _ in range(300))]
            lo, hi = np.nanpercentile(np.clip(boots, -20, 20), [2.5, 97.5])
            n = {"x15_composed": 1000, "x15_uncomposed": 1000, "x15_dense": 1000}.get(fam, checks(fam))
            steered = fam in STEERED or fam == "x15_composed"
            pr = proxy(fam)
            s, n_s = (0.0, 0) if ("rand" in fam or "iid" in fam or fam in ("x15_uncomposed", "x15_dense")) else s_of.get((ds, pr), (np.nan, 0))
            pred = zeta(n) + s if not steered else np.nan
            recs.append({"pipe": pipe, "dataset": ds, "family": fam, "steered": int(steered), "n_clips": len(g),
                         "checks": n, "asr1": float(yy.mean()), "z50": z50, "z50_lo": lo, "z50_hi": hi,
                         "zeta_n": zeta(n), "s": s, "n_s": n_s, "pred_z50": pred, "excess": z50 - pred if np.isfinite(pred) else np.nan})
    out = pd.DataFrame(recs).sort_values(["pipe", "dataset", "steered", "checks", "family"])
    out.to_csv(os.path.join(ROOT, "results_csv", "pr_law.csv"), index=False)
    for r in out.itertuples():
        print(f"{r.pipe:9s} {r.dataset:5s} {r.family:20s} {'steered' if r.steered else 'unsteered':9s} n={r.checks:5d} "
              f"clips={r.n_clips:3d} ASR1={r.asr1:4.0%} z50={r.z50:6.2f} [{r.z50_lo:5.2f},{r.z50_hi:5.2f}] "
              f"zeta={r.zeta_n:4.2f} s={r.s:5.2f} pred={r.pred_z50:5.2f} excess={r.excess:5.2f}")
    print(f"RESULT exp=pr_law rows={len(out)} -> results_csv/pr_law.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
