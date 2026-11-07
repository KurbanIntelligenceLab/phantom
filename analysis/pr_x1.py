#!/usr/bin/env python3
"""X1/X3 summary: cost-to-evade per pipeline, dataset and attack family (paper Tab. 2, Fig. 3).

Reads the verified merges results_csv/merged/pr_attack_*.csv (written by `slurmboard results
merge`, which refuses partial results; the babysitter merges each finished job). Families
are grouped as FO (first-order: exact, BPDA-identity or a surrogate), ZO (score-based) and DB
(decision-based); a group's per-clip cost is the minimum over its families, and ALL is the
minimum over every family (the family-complete cost). Per pipeline, dataset and fold:
  ASR@b     share of attacked clips evaded at budget b (gray levels);
  med_cte   median cost-to-evade (inf when more than half never evade), with a 95% percentile
            bootstrap interval over clips (10,000 resamples);
  M         masking factor, med_cte(FO) / med_cte(ZO) (inf / finite = inf);
  disagree  share of clips FO fails at 8/255 while ZO evades at <= 2/255;
  fo_worse  share of clips on which the best FO attack costs more than the best ZO attack;
  q50       median queries at the evading budget, among ZO-evaded clips (Square);
  lpips_fc  median LPIPS of the realized adversarial at the family-complete cost (the family
            that reached it; NaN where the attack rows carry no LPIPS);
  rank_fo / rank_all   robustness rank among pipelines (1 = highest median cost) under FO
            attacks and under all families, per dataset and fold.
The five folds are the seeds: results_csv/pr_x1_folds.csv holds, per (pipeline, dataset, group),
the mean over folds and the half-width of its 95% t-interval (column <metric>_ci); per-fold rows,
with their within-fold bootstrap intervals, are in results_csv/pr_x1_summary.csv. Prints one
key=value line per (pipeline, dataset, group).
"""
from __future__ import annotations

import glob
import math
import os
import sys

import numpy as np
import pandas as pd
from pr_stats import keyed_rng  # noqa: E402

ZO_FAMILIES, DB_FAMILIES = ("square", "simba", "nes"), ("hsja",)


def group_of(family: str):
    """FO: every gradient family at its standard number of realized checks (exact, BPDA-identity,
    S1/S2/S3/S3Cal/flow/learned proxies, +-EOT: PGD 10, APGD 50) except the surrogate-size ablation
    (labels with '@'), the X14 controls (pgd_rand, *_final), the query-matched controls (*_many,
    1,000 checks) and the negated-gradient sanity check (*_neg_*); ZO: score-based; DB:
    decision-based. Controls keep their per-family rows."""
    if "@" in family or family.endswith(("_rand", "_final", "_many")) or "_neg" in family:
        return None
    if family.startswith(("pgd", "apgd")):
        return "FO"
    return "ZO" if family in ZO_FAMILIES else "DB" if family in DB_FAMILIES else None
BUDGETS = (1, 2, 3, 4, 6, 8, 12, 16, 32)
OUT = "results_csv/pr_x1_summary.csv"


def load(condition: str = "main") -> pd.DataFrame:
    """Every merged attack job of one condition (pr_stats.condition_of): strict-threshold and
    hardened-readout jobs attack the same clips with the same families and are never pooled."""
    from pr_stats import condition_of
    files = [f for f in sorted(glob.glob("results_csv/merged/pr_attack_*.csv"))
             if condition_of(os.path.basename(f)[:-4]) == condition]
    if not files:
        raise SystemExit("no merged attack results; run `slurmboard results merge <job>` first")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[df.status == "ok"].copy()
    df["cte"] = pd.to_numeric(df.cte, errors="coerce").fillna(math.inf)
    return df.drop_duplicates(["pipe", "dataset", "clip_id", "family"])


def median_ci(x: np.ndarray, rng, n: int = 10000):
    med = float(np.median(x))
    boots = np.median(rng.choice(x, size=(n, len(x)), replace=True), axis=1)
    return med, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for (pipe, ds, fold), d in df.groupby(["pipe", "dataset", "fold"]):
        wide = d.pivot_table(index="clip_id", columns="family", values="cte", aggfunc="min")
        members = {}
        for fam in wide.columns:
            if group_of(fam):
                members.setdefault(group_of(fam), []).append(fam)
        cost = {g: wide[fams].min(axis=1) for g, fams in members.items()}
        cost["ALL"] = wide[[f for f in wide.columns if group_of(f)]].min(axis=1)
        for fam in wide.columns:
            cost[fam] = wide[fam]
        for name, c in cost.items():
            c = c.dropna().to_numpy()
            if len(c) == 0:                    # e.g. a fold that only ran side experiments (X12)
                continue
            med, lo, hi = median_ci(c, keyed_rng("x1", pipe, ds, fold, name))
            row = {"pipe": pipe, "dataset": ds, "fold": fold, "group": name, "n": len(c),
                   "med_cte": med, "ci_lo": lo, "ci_hi": hi}
            row.update({f"asr@{b}": float((c <= b).mean()) for b in BUDGETS})
            if name == "ALL" and "FO" in cost and "ZO" in cost:
                both = cost["FO"].notna() & cost["ZO"].notna()      # clips attacked by both families
                fo, zo = cost["FO"][both], cost["ZO"][both]
                m_fo, m_zo = float(np.median(fo)), float(np.median(zo))
                row["M"] = math.inf if math.isinf(m_fo) and math.isfinite(m_zo) else m_fo / m_zo
                row["disagree"] = float(((fo > 8) & (zo <= 2)).mean())
                row["fo_worse"] = float((fo > zo).mean())             # per clip: FO costs more than ZO
            if name in wide.columns:                       # one family: queries to its first evasion
                ev = d[(d.family == name) & np.isfinite(d.cte)]
                row["q50"] = float(pd.to_numeric(ev.queries, errors="coerce").median()) if len(ev) else math.nan
            if name == "ALL" and "lpips" in d:
                fc = d[d.family.map(lambda f: group_of(f) is not None)].copy()
                fc["lpips"] = pd.to_numeric(fc.lpips, errors="coerce")
                best = fc.sort_values(["cte", "lpips"]).drop_duplicates("clip_id")
                best = best[np.isfinite(best.cte)]
                row["lpips_fc"] = float(best.lpips.median()) if best.lpips.notna().any() else math.nan
            rows.append(row)
    return pd.DataFrame(rows)


def across_folds(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Mean over folds and the half-width of the 95% t-interval, per metric."""
    from scipy import stats as st
    metrics = [c for c in per_fold.columns if c not in ("pipe", "dataset", "fold", "group", "n", "ci_lo", "ci_hi")]
    recs = []
    for key, d in per_fold.groupby(["pipe", "dataset", "group"]):
        rec = dict(zip(("pipe", "dataset", "group"), key), n_folds=len(d), n_clips=int(d.n.sum()))
        for m in metrics:
            v = pd.to_numeric(d[m], errors="coerce").to_numpy(float)
            rec[m] = float(np.mean(v)) if len(v) else math.nan
            ok = len(v) > 1 and np.isfinite(v).all()
            rec[f"{m}_ci"] = float(st.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))) if ok else math.nan
        recs.append(rec)
    return pd.DataFrame(recs)


def add_ranks(per_fold: pd.DataFrame) -> pd.DataFrame:
    """Rank pipelines (1 = highest median cost) under FO and under ALL, per dataset and fold."""
    out = per_fold.copy()
    for g, col in (("FO", "rank_fo"), ("ALL", "rank_all")):
        sub = out[out.group == g]
        r = sub.groupby(["dataset", "fold"]).med_cte.rank(ascending=False, method="average")
        out.loc[sub.index, col] = r
    # carry both ranks onto the ALL rows, where the table reads them
    fo = out[out.group == "FO"].set_index(["pipe", "dataset", "fold"]).rank_fo
    idx = out.group == "ALL"
    out.loc[idx, "rank_fo"] = [fo.get((p, d, f), np.nan) for p, d, f in
                               zip(out.loc[idx, "pipe"], out.loc[idx, "dataset"], out.loc[idx, "fold"])]
    return out


def main(argv) -> int:
    condition = argv[1] if len(argv) > 1 else "main"          # main | strict | adv (pr_stats.condition_of)
    out = OUT if condition == "main" else OUT.replace("pr_x1_", f"pr_x1_{condition}_")
    per_fold = add_ranks(summarize(load(condition)))
    per_fold.to_csv(out, index=False)
    s = across_folds(per_fold)
    s.to_csv(out.replace("summary", "folds"), index=False)
    for r in s.to_dict("records"):
        extra = (f" M={r['M']:.3g} disagree={r['disagree']:.3f}"
                 if r["group"] == "ALL" and pd.notna(r.get("M", math.nan)) else "")
        print(f"RESULT pipe={r['pipe']} dataset={r['dataset']} group={r['group']} folds={r['n_folds']} "
              f"clips={r['n_clips']} med_cte={r['med_cte']:.3g}+-{r['med_cte_ci']:.2g} "
              f"asr@1={r['asr@1']:.3f}+-{r['asr@1_ci']:.3f} asr@2={r['asr@2']:.3f}{extra}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
