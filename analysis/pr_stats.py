#!/usr/bin/env python3
"""Fold-level summaries with 95% confidence intervals for the experiments other than X1
(analysis/pr_x1.py). The five prompt-disjoint folds are the seeds: each statistic is computed
per fold, then reported as the mean over folds with the half-width of its 95% t-interval
(column <stat>_ci). Distributions over clips (X8) get a percentile bootstrap interval instead.

    python analysis/pr_stats.py clean      # Tab. 1: AUC, TPR@5%, TPR@1% per pipeline/dataset
    python analysis/pr_stats.py x5         # slope: corr, rho, descent advantage, identity
    python analysis/pr_stats.py x6         # dispersion: flip rate, delta sd, zero share
    python analysis/pr_stats.py x8         # radius: 510 r per direction and setting
    python analysis/pr_stats.py x10        # drift: evasion rate, AUC, LPIPS per drift
    python analysis/pr_stats.py x3         # ranking: Kendall tau, first-order vs family-complete
    python analysis/pr_stats.py x4         # query efficiency: evaded share vs queries
    python analysis/pr_stats.py x14        # control: PGD along random directions vs the gradient
    python analysis/pr_stats.py strata     # FO vs ZO by attack-free dispersion stratum (p1)
    python analysis/pr_stats.py lottery    # evasion vs p1 per family; fitted number of draws n

Inputs are the verified merges results_csv/merged/<job>.csv (`slurmboard results merge`) and, for
`clean`, the readout documents results/pr_readouts_<pipe>/sh_0000.json. Outputs go to
results_csv/pr_<name>.csv; one key=value line per row is printed.
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd

MERGED = "results_csv/merged"


def fold_ci(values) -> tuple:
    """Mean and the half-width of the 95% t-interval over folds (nan if < 2 finite folds)."""
    from scipy import stats as st
    v = np.asarray([x for x in values if np.isfinite(x)], float)
    if len(v) == 0:
        return math.nan, math.nan
    if len(v) < 2:
        return float(v.mean()), math.nan
    return float(v.mean()), float(st.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v)))


def keyed_rng(*parts) -> np.random.Generator:
    """A random stream seeded by the statistic it serves (as step2.test_seed): a bootstrap then gives the same
    interval whatever else was computed before it, so adding or re-running one experiment cannot move another's
    interval (2026-10-14; before, one shared stream per script made intervals depend on call order)."""
    import hashlib
    return np.random.default_rng(int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16))


def boot_ci(values, stat=np.median, n: int = 10000, seed: int = 0) -> tuple:
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    b = stat(rng.choice(v, size=(n, len(v)), replace=True), axis=1)
    return float(stat(v)), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def over_folds(per_fold: pd.DataFrame, keys: list, stats: list) -> pd.DataFrame:
    rows = []
    for key, d in per_fold.groupby(keys):
        rec = dict(zip(keys, key if isinstance(key, tuple) else (key,)), n_folds=d.fold.nunique())
        for s in stats:
            rec[s], rec[f"{s}_ci"] = fold_ci(d[s])
        rows.append(rec)
    return pd.DataFrame(rows)


def condition_of(job: str) -> str:
    """The evaluation condition of a merged job: 'strict' (attacked at the 1% FPR threshold, X13),
    'adv' (the adversarially tuned readout, X11) or 'main' (5% FPR, the clean readout). Jobs of
    different conditions share pipe, clip and family, so they must never be pooled."""
    if job.endswith("_strict"):
        return "strict"
    if "_adv" in job:
        return "adv"
    return "main"


def load(prefix: str, condition: str = "main") -> pd.DataFrame:
    """Concatenate the merged results of every job named <prefix><pipe>[...] of one condition; a
    missing `pipe` column is filled from the job name (e.g. pr_drift_codec_mv -> codec_mv)."""
    files = [f for f in sorted(glob.glob(os.path.join(MERGED, f"{prefix}*.csv")))
             if condition_of(os.path.basename(f)[:-4]) == condition]
    if not files:
        raise SystemExit(f"no merged results {MERGED}/{prefix}*.csv; run `slurmboard results merge` first")
    frames = []
    for f in files:
        d = pd.read_csv(f)
        if "pipe" not in d:
            name = os.path.basename(f)[len(prefix):-4]
            d["pipe"] = name.rsplit("_f14", 1)[0]
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def clean() -> pd.DataFrame:
    rows = []
    for path in sorted(glob.glob("results/pr_readouts_*/sh_0000.json")):
        doc = json.load(open(path))
        for ds, v in doc["datasets"].items():
            for fold, r in v["folds"].items():
                rows.append({"pipe": doc["pipe"], "dataset": ds, "fold": int(fold), "auc": r["auc"],
                             "tpr5": r["tpr"], "tpr1": r["tpr_strict"], "fpr_realized": r["fpr_realized"],
                             "attack_set": len(r["attack_set"])})
    return over_folds(pd.DataFrame(rows), ["pipe", "dataset"], ["auc", "tpr5", "tpr1", "fpr_realized", "attack_set"])


def x5() -> pd.DataFrame:
    d = load("pr_slope_")
    per = d.groupby(["pipe", "proxy", "dataset", "t_levels", "fold"])[
        ["corr", "rho", "sign_agree", "descent_adv", "frac_identical"]].mean().reset_index()
    return over_folds(per, ["pipe", "proxy", "dataset", "t_levels"],
                      ["corr", "rho", "sign_agree", "descent_adv", "frac_identical"])


def x6() -> pd.DataFrame:
    d = load("pr_dispersion_")
    d = d[d.status == "ok"]
    per = d.groupby(["pipe", "dataset", "kind", "eps_levels", "fold"])[
        ["flip_rate", "delta_sd", "frac_zero"]].mean().reset_index()
    return over_folds(per, ["pipe", "dataset", "kind", "eps_levels"], ["flip_rate", "delta_sd", "frac_zero"])


def x8() -> pd.DataFrame:
    d = load("pr_radius")
    d = d[d.deterministic == 1]
    rows = []
    for key, g in d.groupby(["direction", "crf", "merange", "preset"]):
        v = g.r_times_510.to_numpy(float)
        med, lo, hi = boot_ci(np.where(np.isfinite(v), v, 1e9))
        rows.append(dict(zip(["direction", "crf", "merange", "preset"], key), n=len(v),
                         median_510r=med, ci_lo=lo, ci_hi=hi,
                         share_at_rounding=float(np.mean(np.abs(v - 1.0) < 0.01)),
                         share_inf=float(np.mean(~np.isfinite(v)))))
    return pd.DataFrame(rows)


def x10() -> pd.DataFrame:
    from sklearn.metrics import roc_auc_score
    d = load("pr_drift_")
    per = []
    for (pipe, ds, drift, fold), g in d.groupby(["pipe", "dataset", "drift_px", "fold"]):
        att, auc_set = g[g.set == "attack"], g[g.set == "auc"]
        sc = auc_set.score.to_numpy(float)
        fin = sc[np.isfinite(sc)]
        sc = np.where(np.isfinite(sc), sc, (fin.max() + 1) if fin.size else 0.0)   # unscoreable: flagged
        auc = roc_auc_score(auc_set.label, sc) if auc_set.label.nunique() == 2 else math.nan
        per.append({"pipe": pipe, "dataset": ds, "drift_px": drift, "fold": fold,
                    "evasion": float(att.evaded.mean()), "auc": auc, "lpips": float(att.lpips.mean())})
    return over_folds(pd.DataFrame(per), ["pipe", "dataset", "drift_px"], ["evasion", "auc", "lpips"])


def _costs() -> pd.DataFrame:
    """Per (pipe, dataset, fold, clip): first-order, zeroth-order and family-complete cost."""
    sys.path.insert(0, os.path.dirname(__file__))
    from pr_x1 import group_of, load as load_x1
    d = load_x1()
    d["group"] = d.family.map(group_of)
    d = d[d.group.notna()]
    g = d.groupby(["pipe", "dataset", "fold", "clip_id", "group"]).cte.min().unstack("group")
    g["ALL"] = g.min(axis=1)
    return g.reset_index()


def x3() -> pd.DataFrame:
    """Kendall tau between the pipeline rankings by median cost under FO only and under all
    families, per dataset and fold; mean over folds with its t-interval."""
    from scipy.stats import kendalltau
    c = _costs()
    per = []
    for (ds, fold), d in c.groupby(["dataset", "fold"]):
        med = d.groupby("pipe")[["FO", "ALL"]].median()
        med = med.replace(np.inf, 1e6)
        if len(med) >= 3 and med.FO.notna().all():
            tau, p = kendalltau(med.FO, med.ALL)
            per.append({"dataset": ds, "fold": fold, "kendall_tau": tau, "p_value": p, "n_pipes": len(med)})
    return over_folds(pd.DataFrame(per), ["dataset"], ["kendall_tau", "p_value"])


def x4() -> pd.DataFrame:
    """Share of attacked clips evaded within q queries at budgets 2 and 4 levels, per family: a clip
    counts as evaded within q if its cost is at most the budget and it evaded at its cost after at
    most q queries (a larger budget never needs more, by monotonicity)."""
    sys.path.insert(0, os.path.dirname(__file__))
    from pr_x1 import load as load_x1
    d = load_x1()
    d = d[d.family.isin(["square", "simba", "nes", "hsja", "square_prior_s3"])]
    q = pd.to_numeric(d.queries, errors="coerce")
    per = []
    for (pipe, ds, fold, fam), g in d.assign(q=q).groupby(["pipe", "dataset", "fold", "family"]):
        for b in (2, 4):
            for budget_q in (10, 30, 100, 300, 1000, 5000):
                per.append({"pipe": pipe, "dataset": ds, "family": fam, "fold": fold, "budget": b,
                            "queries": budget_q, "evaded": float(((g.cte <= b) & (g.q <= budget_q)).mean())})
    return over_folds(pd.DataFrame(per), ["pipe", "dataset", "family", "budget", "queries"], ["evaded"])


X14_VARIANTS = {"clip_lp": {"grad": "pgd", "final": "pgd_final", "rand": "pgd_rand"},
                "codec_mv": {"grad": "pgd_s3", "final": "pgd_s3_final", "rand": "pgd_rand"},
                "mv_cnn": {"grad": "pgd_s3", "rand": "pgd_rand"}}


def x14() -> pd.DataFrame:
    """Controls (fold 0): PGD with the pipeline's gradient (exact or S3), the same PGD checked only on
    its final iterate, and the same loop along random directions. Each variant is compared with the
    gradient on the clips both attacked (paired): evasion at 1 and 8 levels with 95% bootstrap
    intervals over clips, and diff = gradient minus variant (paired bootstrap)."""
    sys.path.insert(0, os.path.dirname(__file__))
    from pr_x1 import load as load_x1
    d = load_x1()
    rows = []
    for pipe, var in X14_VARIANTS.items():
        g = d[(d["pipe"] == pipe) & d.family.isin(var.values())]
        if var["grad"] not in set(g.family):
            continue
        w = g.pivot_table(index=["dataset", "fold", "clip_id"], columns="family", values="cte", aggfunc="min")
        for ds, c in w.groupby(level=0):
            for v, fam in var.items():
                if fam not in c:
                    continue
                need = [var["grad"], var["rand"]] if v == "grad" else [var["grad"], fam]   # gradient row: rand's clips
                pair = c[[x for x in dict.fromkeys(need) if x in c]].dropna()
                if pair.empty:
                    continue
                x, ref = pair[fam], pair[var["grad"]]
                rec = {"pipe": pipe, "dataset": ds, "variant": v, "family": fam, "n": len(pair)}
                for b in (1, 8):
                    rec[f"ev{b}"], rec[f"ev{b}_lo"], rec[f"ev{b}_hi"] = boot_ci(x <= b, stat=np.mean)
                    rec[f"diff{b}"], rec[f"diff{b}_lo"], rec[f"diff{b}_hi"] = boot_ci(
                        (ref <= b).astype(float) - (x <= b), stat=np.mean)
                rec["med"] = float(x.median())
                rows.append(rec)
    return pd.DataFrame(rows)


STRATA = [-0.001, 0.0, 0.1, 1.0]           # p1 = 0 | 0 < p1 < 0.1 | p1 >= 0.1
STRATUM_NAMES = ["none", "low", "high"]


def strata(condition: str = "main") -> pd.DataFrame:
    """Phantom robustness by dispersion. Each attacked clip that X6 measured is assigned to a
    stratum by p1, the attack-free flip rate of a random dense one-level perturbation (128 draws);
    per (pipe, dataset, fold, stratum) we report the stratum's share of clips, the FO and ZO
    evasion rates at 1 level, their median costs and M; then means over folds with t-intervals."""
    sys.path.insert(0, os.path.dirname(__file__))
    from pr_x1 import group_of, load as load_x1
    d = load_x1(condition)
    d = d.assign(group=d.family.map(group_of))
    c = (d[d.group.isin(["FO", "ZO"])].groupby(["pipe", "dataset", "fold", "clip_id", "group"]).cte.min()
         .unstack("group").dropna())
    x6 = load("pr_dispersion_", condition)
    x6 = x6[(x6.status == "ok") & (x6.kind == "dense") & (x6.eps_levels == 1)]
    p1 = x6.groupby(["pipe", "dataset", "fold", "clip_id"]).flip_rate.first().rename("p1")
    sq = d[(d.family == "square") & np.isfinite(d.cte)].groupby(["pipe", "dataset", "fold", "clip_id"]).queries
    sq = pd.to_numeric(sq.first(), errors="coerce").rename("zo_q")      # Square queries to its evasion
    j = c.join(p1, how="inner").join(sq, how="left").reset_index()
    j["stratum"] = pd.cut(j.p1, STRATA, labels=STRATUM_NAMES)
    per = []
    for (pipe, ds, fold), g in j.groupby(["pipe", "dataset", "fold"]):
        for st, s in g.groupby("stratum", observed=False):
            rec = {"pipe": pipe, "dataset": ds, "fold": fold, "stratum": st, "n": len(s),
                   "share": len(s) / len(g)}
            if len(s):
                rec.update(fo_ev1=float((s.FO <= 1).mean()), zo_ev1=float((s.ZO <= 1).mean()))
            per.append(rec)
    per = pd.DataFrame(per)
    out = over_folds(per, ["pipe", "dataset", "stratum"], ["share", "fo_ev1", "zo_ev1"])
    pooled = []                                   # costs can be infinite: pooled medians, not fold means
    for (pipe, ds, st), s in j.groupby(["pipe", "dataset", "stratum"], observed=False):
        m_fo, m_zo = (float(s.FO.median()), float(s.ZO.median())) if len(s) else (math.nan, math.nan)
        pooled.append({"pipe": pipe, "dataset": ds, "stratum": st, "n_clips": len(s), "fo_med": m_fo,
                       "zo_med": m_zo, "M": math.inf if math.isinf(m_fo) and math.isfinite(m_zo) else m_fo / m_zo,
                       "zo_q": float(s.zo_q.median()) if len(s) else math.nan})
    return out.merge(pd.DataFrame(pooled), on=["pipe", "dataset", "stratum"])


LOTTERY_BINS = [-0.001, 0.0, 0.02, 0.05, 0.1, 0.3, 1.0]
LOTTERY_FAMILIES = ("pgd_s3_final", "pgd_rand", "pgd_s3", "apgd_s3")


def _fit_draws(y: np.ndarray, p: np.ndarray) -> float:
    """Maximum-likelihood n of the lottery model P[evade] = 1 - (1 - p)^n."""
    from scipy.optimize import minimize_scalar
    p = np.clip(p, 0, 0.999)
    nll = lambda n: -np.sum(y * np.log(np.clip(1 - (1 - p) ** n, 1e-12, 1)) + (1 - y) * n * np.log1p(-p))
    return float(minimize_scalar(nll, bounds=(0.05, 1000), method="bounded").x)


def lottery() -> pd.DataFrame:
    """The lottery fit for every motion-field pipeline with attack and X6 data (see _lottery)."""
    out = []
    for pipe in ("codec_mv", "mv_cnn"):
        try:
            out.append(_lottery(pipe))
        except (KeyError, ValueError):
            continue
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def _lottery(pipe: str) -> pd.DataFrame:
    """Evasion at one gray level against the attack-free per-clip flip rate p1 (X6). If a family's
    gradient carries no information, it is a random search with n draws, P[evade] = 1 - (1 - p1)^n,
    n ~ its number of realized checks. Rows: one per (family, p1 bin) plus a 'fit' row per family
    with the fitted n (95% bootstrap interval over clips) and the observed / predicted rates."""
    sys.path.insert(0, os.path.dirname(__file__))
    from pr_x1 import load as load_x1
    d = load_x1()
    d = d[d["pipe"] == pipe]
    w = d.pivot_table(index=["dataset", "fold", "clip_id"], columns="family", values="cte", aggfunc="min")
    w["ZO"] = w[[f for f in ("square", "simba", "nes") if f in w]].min(axis=1)
    x6 = load("pr_dispersion_")
    x6 = x6[(x6["pipe"] == pipe) & (x6.status == "ok") & (x6.kind == "dense") & (x6.eps_levels == 1)]
    w = w.join(x6.groupby(["dataset", "fold", "clip_id"]).flip_rate.first().rename("p1"), how="inner")
    w["bin"] = pd.cut(w.p1, LOTTERY_BINS)
    rows, rng = [], np.random.default_rng(0)
    for fam in [f for f in (*LOTTERY_FAMILIES, "ZO") if f in w]:
        s = w[[fam, "p1", "bin"]].dropna(subset=[fam])
        ev = (s[fam] <= 1).astype(float)
        for b, g in s.assign(ev=ev).groupby("bin", observed=True):
            m, lo, hi = boot_ci(g.ev, stat=np.mean)
            rows.append({"pipe": pipe, "family": fam, "bin": str(b), "n_clips": len(g), "p1": float(g.p1.mean()),
                         "evaded": m, "evaded_lo": lo, "evaded_hi": hi})
        y, p = ev.to_numpy(), s.p1.to_numpy()
        n = _fit_draws(y, p)
        idx = keyed_rng("lottery_fit", pipe, fam).integers(0, len(y), size=(200, len(y)))
        boots = [_fit_draws(y[i], p[i]) for i in idx]
        rows.append({"pipe": pipe, "family": fam, "bin": "fit", "n_clips": len(y), "p1": float(p.mean()),
                     "evaded": float(y.mean()), "predicted": float(np.mean(1 - (1 - np.clip(p, 0, .999)) ** n)),
                     "n_draws": n, "n_draws_lo": float(np.quantile(boots, .025)), "n_draws_hi": float(np.quantile(boots, .975))})
    return pd.DataFrame(rows)


def main(argv) -> int:
    name = argv[1] if len(argv) > 1 else "clean"
    out = {"clean": clean, "x5": x5, "x6": x6, "x8": x8, "x10": x10, "x3": x3, "x4": x4, "x14": x14,
           "strata": strata, "lottery": lottery}[name]()
    path = f"results_csv/pr_{name}.csv"
    out.to_csv(path, index=False)
    for r in out.to_dict("records"):
        print("RESULT " + " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
