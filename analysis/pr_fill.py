#!/usr/bin/env python3
"""Write paper/results.tex: one \\setR{key}{value} line per result the paper reports.

main.tex prints each result cell with \\R{key}, which shows the red placeholder until the key is
set here, so re-running this script after new results land refills every table at once. Only
FINAL results are written: readouts that cover all five folds, and attack summaries computed from
verified merges (`slurmboard results merge`). Values are fold means; *.ci keys hold the half-width
of the 95% t-interval over folds.

Keys
  clean.auc.<ds>.<pipe>, clean.aucci.<ds>.<pipe>, clean.tpr.<ds>.<pipe>, clean.tprci.<ds>.<pipe>
  clean.gen.<ds>.<generator>.<pipe>          per-generator AUC (fold mean)
  x10.{evasion,evpct,auc,lpips}.<ds>.<pipe>.<drift px>   negative control (results_csv/pr_x10.csv)
  x1.{fo,zo,db,m,q50,lpips,rankfo,rankall}.<ds>.<pipe>   Tab. 2 (results_csv/pr_x1_folds.csv)
  x5.{rho,adv}.<ds>.<pipe>.<proxy>.<t>, x5.sign(pct).<ds>.<pipe>.<proxy>, x5.rho{min,max}.<ds>.<pipe>
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from pr_stats import fold_ci  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = "paper/results.tex"
GEN_KEYS = {"ms": "ms", "pika": "pika", "t2vz": "t2vz", "vc2": "vc2", "AccVideo": "acc",
            "Cogvideox1.5": "cog", "HunyuanVideo": "hun", "Open-Sora": "os", "Pyramid-Flow": "pf",
            "Wan2.1": "wan"}


def fmt(v: float, digits: int = 2) -> str:
    if v is None or not np.isfinite(v):
        return "$\\infty$" if v == math.inf else "--"
    return f"{v:.{digits}f}"


def clean(values: dict) -> None:
    for path in sorted(glob.glob("results/pr_readouts_*/sh_0000.json")):
        doc = json.load(open(path))
        pipe = doc["pipe"]
        if os.path.basename(os.path.dirname(path)) != f"pr_readouts_{pipe}":
            continue                                           # e.g. the hardened X11 readout
        for ds, v in doc["datasets"].items():
            folds = v["folds"]
            if len(folds) < 5:
                continue
            auc, auc_ci = fold_ci([folds[f]["auc"] for f in folds])
            tpr, tpr_ci = fold_ci([folds[f]["tpr"] for f in folds])
            values[f"clean.auc.{ds}.{pipe}"] = fmt(auc)
            values[f"clean.aucci.{ds}.{pipe}"] = fmt(auc_ci, 3)
            values[f"clean.tpr.{ds}.{pipe}"] = fmt(tpr)
            values[f"clean.tprci.{ds}.{pipe}"] = fmt(tpr_ci, 3)
            gens = {}
            for f in folds.values():
                for g, x in f["per_generator"].items():
                    gens.setdefault(g, []).append(x["auc"])
            for g, a in gens.items():
                values[f"clean.gen.{ds}.{GEN_KEYS.get(g, g)}.{pipe}"] = fmt(float(np.mean(a)))


def frac(v: float) -> str:
    """A share in [0, 1] in table style: .42"""
    return "--" if v is None or not np.isfinite(v) else f"{v:.2f}".lstrip("0") if v < 1 else "1.00"


def x10(values: dict) -> None:
    import pandas as pd
    if not os.path.exists("results_csv/pr_x10.csv"):
        return
    lp = lambda v: f"{v:.3f}".lstrip("0") if v < 1 else f"{v:.3f}"
    d10 = pd.read_csv("results_csv/pr_x10.csv")
    for r in d10.to_dict("records"):
        d = f"{r['drift_px']:g}"
        k = f"{r['dataset']}.{r['pipe']}.{d}"
        values[f"x10.evasion.{k}"] = frac(r["evasion"])
        values[f"x10.evpct.{k}"] = f"{100 * r['evasion']:.0f}\\%"
        values[f"x10.auc.{k}"] = frac(r["auc"])
        values[f"x10.lpips.{k}"] = lp(r["lpips"])
    for (ds, drift), g in d10.groupby(["dataset", "drift_px"]):         # LPIPS averaged over detectors
        values[f"x10.lpipsall.{ds}.{drift:g}"] = lp(g.lpips.mean())
    for (ds, pipe), g in d10[d10.drift_px > 0].groupby(["dataset", "pipe"]):   # worst pan, in percent
        values[f"x10.maxpct.{ds}.{pipe}"] = f"{100 * g.evasion.max():.0f}\\%"
    for pipe, g in d10[d10.drift_px > 0].groupby("pipe"):                     # ... on either dataset
        values[f"x10.maxpct.all.{pipe}"] = f"{100 * g.evasion.max():.0f}\\%"


def cte(v: float) -> str:
    """A cost in gray levels: integer when whole, one decimal otherwise, infinity sign if never."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    if not np.isfinite(v):
        return "$\\infty$"
    return f"{v:.0f}" if abs(v - round(v)) < 0.05 else f"{v:.1f}"


def small(v: float) -> str:
    """LPIPS-like small positives: .012, or 3e-5 in scientific form."""
    if v is None or not np.isfinite(v):
        return "--"
    if v >= 1e-3:
        return f"{v:.3f}".lstrip("0")
    m, e = f"{v:.0e}".split("e")
    return f"${m}{{\\times}}10^{{{int(e)}}}$"


def x1(values: dict) -> None:
    """Tab. 2 from results_csv/pr_x1_folds.csv (fold means of per-fold medians)."""
    import pandas as pd
    path = "results_csv/pr_x1_folds.csv"
    if not os.path.exists(path):
        return
    clean_tpr = {}
    for p in sorted(glob.glob("results/pr_readouts_*/sh_0000.json")):
        doc = json.load(open(p))
        if os.path.basename(os.path.dirname(p)) == f"pr_readouts_{doc['pipe']}":
            for ds, v in doc["datasets"].items():
                clean_tpr[(ds, doc["pipe"])] = float(np.mean([f["tpr"] for f in v["folds"].values()]))
    for r in pd.read_csv(path).to_dict("records"):
        k = f"{r['dataset']}.{r['pipe']}"
        g = r["group"]
        if g in ("FO", "ZO", "DB"):
            values[f"x1.{g.lower()}.{k}"] = cte(r["med_cte"])
        if g == "ALL":
            if pd.notna(r.get("M", np.nan)):
                values[f"x1.m.{k}"] = "$\\infty$" if not np.isfinite(r["M"]) else f"{r['M']:.2g}"
            if pd.notna(r.get("lpips_fc", np.nan)):
                values[f"x1.lpips.{k}"] = small(r["lpips_fc"])
            if pd.notna(r.get("rank_fo", np.nan)):
                values[f"x1.rankfo.{k}"] = f"{r['rank_fo']:.0f}"
            if pd.notna(r.get("rank_all", np.nan)):
                values[f"x1.rankall.{k}"] = f"{r['rank_all']:.0f}"
        if g == "square" and pd.notna(r.get("q50", np.nan)):
            values[f"x1.q50.{k}"] = f"{r['q50']:.0f}"
        if g == "ALL" and pd.notna(r.get("fo_worse", np.nan)):
            values[f"x1.foworse.{k}"] = pct(r["fo_worse"])
        if g in ("FO", "ZO", "ALL"):                            # robust accuracy: attacked clips still flagged
            for b in (1, 4, 8):
                if pd.notna(r.get(f"asr@{b}", np.nan)):
                    values[f"x1.racc{b}.{k}.{g.lower()}"] = pct(1 - r[f"asr@{b}"])
        tpr = clean_tpr.get((r["dataset"], r["pipe"]))
        if g in ("FO", "ZO", "ALL") and tpr is not None:      # robust TPR: still flagged after the attack
            for b in (1, 4):
                if pd.notna(r.get(f"asr@{b}", np.nan)):
                    values[f"x1.rtpr{b}.{k}.{g.lower()}"] = fmt(tpr * (1 - r[f"asr@{b}"]))


def signed(v: float) -> str:
    """A correlation-like value: .93, $-$.05"""
    if v is None or not np.isfinite(v):
        return "--"
    t = f"{abs(v):.2f}".lstrip("0") if abs(v) < 1 else f"{abs(v):.2f}"
    return ("$-$" if v < 0 else "") + t


def x5(values: dict) -> None:
    """Alignment (results_csv/pr_x5.csv): rho per step, sign agreement, descent advantage."""
    import pandas as pd
    path = "results_csv/pr_x5.csv"
    if not os.path.exists(path):
        return
    d = pd.read_csv(path)
    for r in d.to_dict("records"):
        k = f"{r['dataset']}.{r['pipe']}.{r['proxy']}"
        values[f"x5.rho.{k}.{r['t_levels']}"] = signed(r["corr"])
        values[f"x5.adv.{k}.{r['t_levels']}"] = signed(r["descent_adv"])
    for (ds, pipe, proxy), g in d.groupby(["dataset", "pipe", "proxy"]):
        values[f"x5.sign.{ds}.{pipe}.{proxy}"] = f"{g.sign_agree.mean():.2f}".lstrip("0")
        values[f"x5.signpct.{ds}.{pipe}.{proxy}"] = f"{100 * g.sign_agree.mean():.0f}\\%"
    for (ds, pipe), g in d[d.proxy.isin(["s1", "s2", "s3"])].groupby(["dataset", "pipe"]):
        values[f"x5.rhomin.{ds}.{pipe}"] = signed(g["corr"].min())
        values[f"x5.rhomax.{ds}.{pipe}"] = signed(g["corr"].max())


def pct(v: float) -> str:
    return "--" if v is None or not np.isfinite(v) else f"{100 * v:.0f}\\%"


# Tab. 2's first-order columns: the exact/identity gradient, else the proxy with the lowest median cost
# (the reading most favourable to gradient attacks); x1.<col>proxy.<ds>.<pipe> names the proxy used.
FO_COL = {"pgdcol": ("pgd", "pgd_s3", "pgd_s3cal", "pgd_flow", "pgd_sscore", "pgd_sflow"),
          "apgdcol": ("apgd", "apgd_s3", "apgd_s3cal", "apgd_flow", "apgd_sscore", "apgd_sflow")}


def x1_families(values: dict, condition: str = "main", prefix: str = "x1") -> None:
    """Per-family keys and the PGD/APGD columns of Tab. 2 (fold means of per-fold statistics)."""
    import pandas as pd
    tag = "" if condition == "main" else f"{condition}_"
    path = f"results_csv/pr_x1_{tag}folds.csv"
    if not os.path.exists(path):
        return
    d = pd.read_csv(path)
    for r in d.to_dict("records"):
        k = f"{r['dataset']}.{r['pipe']}"
        g = r["group"]
        fam = g.lower() if g in ("FO", "ZO", "DB", "ALL") else g
        if prefix != "x1" and g in ("FO", "ZO", "DB"):
            values[f"{prefix}.{g.lower()}.{k}"] = cte(r["med_cte"])
        if prefix != "x1" and g == "ALL" and pd.notna(r.get("M", np.nan)):
            values[f"{prefix}.m.{k}"] = "$\\infty$" if not np.isfinite(r["M"]) else f"{r['M']:.2g}"
        values[f"{prefix}.med.{k}.{fam}"] = cte(r["med_cte"])
        values[f"{prefix}.asr1.{k}.{fam}"] = frac(r.get("asr@1", np.nan))
        values[f"{prefix}.asr8.{k}.{fam}"] = frac(r.get("asr@8", np.nan))
        values[f"{prefix}.asr1pct.{k}.{fam}"] = pct(r.get("asr@1", np.nan))
        if pd.notna(r.get("q50", np.nan)):
            values[f"{prefix}.qmed.{k}.{fam}"] = f"{r['q50']:.0f}"
            if g == "square" and prefix != "x1":
                values[f"{prefix}.q50.{k}"] = f"{r['q50']:.0f}"
    for (ds, pipe), g in d.groupby(["dataset", "pipe"]):
        fams = set(g.group)
        for col, choices in FO_COL.items():
            have = g[g.group.isin(choices)]
            if have.empty:
                continue
            best = have.sort_values(["med_cte", "asr@1"], ascending=[True, False]).iloc[0]
            values[f"{prefix}.{col}.{ds}.{pipe}"] = cte(best.med_cte)
            values[f"{prefix}.{col}proxy.{ds}.{pipe}"] = str(best.group).split("_", 1)[1] if "_" in best.group else "exact"


def x1_ci(values: dict) -> None:
    """Tab. S-main-CI: fold means of the per-fold median and its bootstrap interval."""
    import pandas as pd
    if not os.path.exists("results_csv/pr_x1_summary.csv"):
        return
    d = pd.read_csv("results_csv/pr_x1_summary.csv")
    m = d.groupby(["dataset", "pipe", "group"])[["med_cte", "ci_lo", "ci_hi"]].mean().reset_index()
    for r in m.to_dict("records"):
        txt = f"{cte(r['med_cte'])} [{cte(r['ci_lo'])}, {cte(r['ci_hi'])}]"
        values[f"x1.ci.{r['dataset']}.{r['pipe']}.{r['group']}"] = txt
        for col, choices in FO_COL.items():
            if r["group"] in choices:
                values[f"x1.ci.{r['dataset']}.{r['pipe']}.{col}"] = txt


def x3(values: dict) -> None:
    import pandas as pd
    if os.path.exists("results_csv/pr_x3.csv"):
        for r in pd.read_csv("results_csv/pr_x3.csv").to_dict("records"):
            values[f"x3.tau.{r['dataset']}"] = signed(r["kendall_tau"])


def merged(job: str):
    import pandas as pd
    path = f"results_csv/merged/{job}.csv"
    return pd.read_csv(path) if os.path.exists(path) else None


def x6(values: dict) -> None:
    """Fragility: mean flip rate at one level (dense), share of clips never flipped, share of draws
    that move the score; clean-readout jobs only (main condition)."""
    import pandas as pd
    frames = []
    for path in sorted(glob.glob("results_csv/merged/pr_dispersion_*.csv")):
        job = os.path.basename(path)[:-4]
        if "_adv" in job:
            continue
        frames.append(pd.read_csv(path))
    if not frames:
        return
    d = pd.concat(frames, ignore_index=True)
    d = d[(d.status == "ok") & (d.kind == "dense") & (d.eps_levels == 1)]
    for (ds, pipe), g in d.groupby(["dataset", "pipe"]):
        k = f"{ds}.{pipe}"
        per_fold = g.groupby("fold").flip_rate.mean()
        values[f"x6.flip.{k}"] = frac(per_fold.mean())
        values[f"x6.flippct.{k}"] = pct(per_fold.mean())
        values[f"x6.zeropct.{k}"] = pct(float((g.flip_rate == 0).mean()))
        values[f"x6.movepct.{k}"] = pct(1 - float(g.frac_zero.mean()))


def x7(values: dict) -> None:
    """Surrogate quality across clips: best per-statistic R^2 (median over folds, full training set)."""
    import pandas as pd
    for kind in ("s1", "s2"):
        d = merged(f"pr_surrogate_{kind}")
        if d is None:
            continue
        d = d[d.groupby(["dataset", "fold"]).n.transform("max") == d.n]
        cols = [c for c in d.columns if c.startswith("r2_") and c != "r2_mean"]
        values[f"x7.r2max.{kind}"] = frac(float(d.groupby("dataset")[cols].median().max().max()))
    for fam, key in (("pgd_s2", "s2"), ("pgd_s3", "s3"), ("pgd_s1", "s1")):
        v = values.get(f"x1.asr1pct.gvb.codec_mv.{fam}")
        if v:
            values[f"x7.pgd1pct.gvb.{key}"] = v


def x8(values: dict) -> None:
    """Invariance radius (results_csv/pr_x8.csv): per direction, the median of 510 r and the share of
    clips exactly at the rounding margin, pooled over the encoder settings it was measured at."""
    import pandas as pd
    if not os.path.exists("results_csv/pr_x8.csv"):
        return
    d = pd.read_csv("results_csv/pr_x8.csv")
    for direction, g in d.groupby("direction"):
        values[f"x8.med.{direction}"] = f"{g.median_510r.median():.2f}"
        values[f"x8.sharepct.{direction}"] = pct(float((g.share_at_rounding * g.n).sum() / g.n.sum()))
        values[f"x8.nset.{direction}"] = str(len(g))
        values[f"x8.nclips.{direction}"] = str(int(g.n.max()))


def x14(values: dict) -> None:
    import pandas as pd
    if not os.path.exists("results_csv/pr_x14.csv"):
        return
    for r in pd.read_csv("results_csv/pr_x14.csv").to_dict("records"):
        k = f"{r['dataset']}.{r['pipe']}.{r['variant']}"
        values[f"x14.asr1.{k}"] = frac(r["ev1"])
        values[f"x14.asr8.{k}"] = frac(r["ev8"])
        values[f"x14.{r['variant']}1pct.{r['dataset']}.{r['pipe']}"] = pct(r["ev1"])


def strata(values: dict) -> None:
    import pandas as pd
    if not os.path.exists("results_csv/pr_strata.csv"):
        return
    for r in pd.read_csv("results_csv/pr_strata.csv").to_dict("records"):
        k = f"{r['dataset']}.{r['pipe']}.{r['stratum']}"
        values[f"strata.sharepct.{k}"] = pct(r["share"])
        if pd.notna(r.get("fo_ev1", np.nan)):
            values[f"strata.fo1pct.{k}"] = pct(r["fo_ev1"])
            values[f"strata.zo1pct.{k}"] = pct(r["zo_ev1"])
            values[f"strata.fomed.{k}"] = cte(r["fo_med"])
            values[f"strata.zomed.{k}"] = cte(r["zo_med"])
        if pd.notna(r.get("zo_q", np.nan)):
            values[f"strata.zoq.{k}"] = f"{r['zo_q']:.0f}"


def lottery(values: dict) -> None:
    import pandas as pd
    if not os.path.exists("results_csv/pr_lottery.csv"):
        return
    d = pd.read_csv("results_csv/pr_lottery.csv")
    for r in d[d["bin"] == "fit"].to_dict("records"):
        if r["family"] == "ZO":
            continue
        k = f"{r['pipe']}.{r['family']}"
        values[f"lottery.n.{k}"] = f"{r['n_draws']:.0f}"
        values[f"lottery.nlo.{k}"] = f"{r['n_draws_lo']:.0f}"
        values[f"lottery.nhi.{k}"] = f"{r['n_draws_hi']:.0f}"


def cost(values: dict) -> None:
    import pandas as pd
    d = merged("pr_attack_codec_mv")
    if d is None:
        return
    sq = d[(d.status == "ok") & (d.family == "square")]
    secq = float((pd.to_numeric(sq.seconds, errors="coerce") / pd.to_numeric(sq.total_queries, errors="coerce")).median())
    values["cost.secq"] = f"{secq:.2f}"
    values["cost.cpuh"] = f"{200 * 1000 * secq / 3600:.0f}"


def harden(values: dict) -> None:
    import pandas as pd
    c = merged("pr_harden_canon")
    if c is not None:
        c["cte"] = pd.to_numeric(c.cte, errors="coerce")
        for ds, g in c.groupby("dataset"):
            fo, zo = g[g.family == "apgd_s3"], g[g.family == "square"]
            w = g[g.family.isin(["apgd_s3", "square"])].groupby("clip_id").cte.min()
            values[f"harden.canon.fomed.{ds}"] = cte(fo.cte.median())
            values[f"harden.canon.zomed.{ds}"] = cte(zo.cte.median())
            values[f"harden.canon.fcmed.{ds}"] = cte(w.median())
            values[f"harden.canon.m.{ds}"] = f"{fo.cte.median() / zo.cte.median():.2g}"
            ev = g[g.family.isin(["apgd_s3", "square"]) & np.isfinite(g.cte)]
            values[f"harden.canon.survpct.{ds}"] = pct(float(ev.survival.mean()))
    p = merged("pr_harden_platform")
    if p is not None:
        p["cte"] = pd.to_numeric(p.cte, errors="coerce")
        for ds, g in p.groupby("dataset"):
            sq, eot = g[g.family == "square"], g[g.family == "square_eot"]
            values[f"harden.platform.undopct.{ds}"] = pct(1 - float(sq.survival.mean()))
            values[f"harden.platform.eotsurvpct.{ds}"] = pct(float(eot.survival.mean()))
            values[f"harden.platform.eotmed.{ds}"] = cte(eot.cte.median())


def adv(values: dict) -> None:
    """The adversarially tuned Codec-MV readout (X11c): clean AUC, fragility, attack costs."""
    import pandas as pd
    path = "results_csv/merged/pr_advtrain_codec_mv.csv"
    if os.path.exists(path):
        doc = json.load(open(path))
        for ds in {r["dataset"] for r in doc}:
            values[f"adv.auc.{ds}"] = fmt(float(np.mean([r["auc"] for r in doc if r["dataset"] == ds])))
    d = merged("pr_dispersion_codec_mv_adv")
    if d is not None:
        d = d[(d.status == "ok") & (d.kind == "dense") & (d.eps_levels == 1)]
        for ds, g in d.groupby("dataset"):
            values[f"adv.flip.{ds}"] = frac(float(g.groupby("fold").flip_rate.mean().mean()))
    tmp: dict = {}
    x1_families(tmp, "adv", prefix="adv")
    for k, v in tmp.items():                      # adv.pgdcol.gvb.codec_mv -> adv.pgd.gvb
        parts = k.split(".")
        if parts[1] in ("pgdcol", "apgdcol", "zo", "m") and parts[-1] == "codec_mv":
            values[f"adv.{parts[1].replace('col', '')}.{parts[2]}"] = v


def pergen(values: dict) -> None:
    """Tab. S-pergen: success at 2 levels of the best FO and best ZO attack, per generator."""
    import pandas as pd
    sys.path.insert(0, os.path.dirname(__file__))
    try:
        from pr_x1 import group_of, load as load_x1
        d = load_x1()
    except SystemExit:
        return
    d = d.assign(group=d.family.map(group_of))
    c = d[d.group.isin(["FO", "ZO"])].groupby(["pipe", "dataset", "generator", "clip_id", "group"]).cte.min().reset_index()
    for (pipe, gen, grp), g in c.groupby(["pipe", "generator", "group"]):
        values[f"pergen.{pipe}.{grp}.{GEN_KEYS.get(gen, gen)}"] = frac(float((g.cte <= 2).mean()))


def x5m(values: dict) -> None:
    """Alignment as Prop. 2 measures it: the realized drop along one proxy step beyond the mean drop
    along random steps, in units of the clip's margin f(x) - tau (median over clips per fold, then
    the mean over folds), and the share of clips that the single proxy step already evades."""
    import pandas as pd
    fs = glob.glob("results_csv/merged/pr_slope_*.csv")
    if not fs:
        return
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d = d.assign(margin=d.clean_score - d.tau)
    d = d[d.margin > 0].assign(advm=lambda x: -x.descent_adv / x.margin,
                               cross=lambda x: (x.clean_score + x.d_grad < x.tau).astype(float))
    t1 = d[d.t_levels == 1]
    for (ds, pipe, proxy), g in t1.groupby(["dataset", "pipe", "proxy"]):
        k = f"{ds}.{pipe}.{proxy}"
        values[f"x5.advm.{k}"] = signed(float(g.groupby("fold").advm.median().mean()))
        values[f"x5.crosspct.{k}"] = pct(float(g.cross.mean()))
    for (ds, pipe), g in t1[t1.proxy.isin(["s1", "s2", "s3"])].groupby(["dataset", "pipe"]):
        per = g.groupby(["proxy", "fold"]).advm.median().groupby("proxy").mean()
        values[f"x5.advmmin.{ds}.{pipe}"] = signed(float(per.min()))
        values[f"x5.advmmax.{ds}.{pipe}"] = signed(float(per.max()))


def binarization(values: dict) -> None:
    """Validation L2b: share of binarized instances (an evasion provably exists) that each family
    evades, pooled over budgets, datasets and folds; first-order families keyed fo (pgd) / fo2 (apgd)."""
    import pandas as pd
    for path in sorted(glob.glob("results_csv/merged/pr_binarization_*.csv")
                       + glob.glob("results_csv/merged/binarization_*.csv")):
        d = pd.read_csv(path)
        for (pipe, fam), g in d.groupby(["pipe", "family"]):
            values[f"bin.{pipe}.{fam}"] = frac(float(g.success.mean()))
            values[f"bin.pct.{pipe}.{fam}"] = f"{100 * float(g.success.mean()):.0f}\\%"     # the same share, for prose


def x7_paired(values: dict) -> None:
    """Tab. 3 on one clip set: the Codec-MV clips attacked by PGD through S1, S2, S3 and along random
    directions (the X7 subset); every family's evasion at 1 level and median cost on those clips."""
    import pandas as pd
    sys.path.insert(0, os.path.dirname(__file__))
    try:
        from pr_x1 import load as load_x1
        d = load_x1()
    except SystemExit:
        return
    d = d[d["pipe"] == "codec_mv"]
    w = d.pivot_table(index=["dataset", "fold", "clip_id"], columns="family", values="cte", aggfunc="min")
    need = [f for f in ("pgd_s1", "pgd_s2", "pgd_s3", "pgd_rand") if f in w]
    if len(need) < 4:
        return
    w["zo"] = w[[f for f in ("square", "simba", "nes") if f in w]].min(axis=1)
    common = w.dropna(subset=need)
    for ds, g in common.groupby(level=0):
        values[f"x7p.n.{ds}"] = str(len(g))
        for fam in [c for c in g.columns]:
            c = g[fam].dropna()
            if len(c) >= 10:
                values[f"x7p.asr1.{ds}.{fam}"] = frac(float((c <= 1).mean()))
                values[f"x7p.asr1pct.{ds}.{fam}"] = pct(float((c <= 1).mean()))
                values[f"x7p.med.{ds}.{fam}"] = cte(float(c.median()))


def landscape(values: dict) -> None:
    """Fig. 2 / Fig. S-slices (results/pr_landscape): per pipeline, the share of score variance a plane
    in (a, b) explains inside the budget section (land.r2{min,max}.<pipe>; land.r2max.mv over both
    motion-field pipelines), and for the median-margin clips of Fig. 2 the evading share of the budget
    section, of its half toward the step (a > 1/4) and of the half away from it (a < -1/4)."""
    import pandas as pd
    from landscape_data import landscape_rows                # pr_landscape with any swapped (pipe, quantile)
    d = landscape_rows()
    if d is None or d.groupby(["pipe", "quantile"]).ngroups < 15:
        return
    r2 = {}
    for (pipe, q), g in d.groupby(["pipe", "quantile"]):
        tau = float(g.tau.iloc[0])
        inb = g[(g.a.abs() + g.b.abs()) <= 1 + 1e-9]
        X = np.c_[np.ones(len(inb)), inb.a, inb.b]
        coef, *_ = np.linalg.lstsq(X, inb.score, rcond=None)
        r2.setdefault(pipe, []).append(1 - ((inb.score - X @ coef) ** 2).sum() / ((inb.score - inb.score.mean()) ** 2).sum())
        if q == 0.5:
            values[f"land.share.{pipe}"] = pct(float((inb.score < tau).mean()))
            values[f"land.toward.{pipe}"] = pct(float((inb.score[inb.a > 0.25] < tau).mean()))
            values[f"land.away.{pipe}"] = pct(float((inb.score[inb.a < -0.25] < tau).mean()))
    for pipe, v in r2.items():
        values[f"land.r2min.{pipe}"] = pct(min(v))
        values[f"land.r2max.{pipe}"] = pct(max(v))
    values["land.r2max.mv"] = pct(max(max(r2.get("codec_mv", [0])), max(r2.get("mv_cnn", [0]))))


def x15(values: dict) -> None:
    """X15 (accumulation vs sampling, Prop. 4): per motion-field pipeline, the median per-clip R^2 of
    the additive prediction for pairs of disjoint proposals (x15.r2.<pipe>), and the share of clips
    evaded within 1,000 queries by the composed, uncomposed and dense arms, on all clips and on the
    p = 0 stratum (x15.{acc,noacc,dense}[.p0].<pipe>). Partial runs are read from the raw shards."""
    import pandas as pd
    for pipe in ("codec_mv", "mv_cnn", "stream_mv"):
        d = merged(f"pr_accum_{pipe}")
        if d is None:
            fs = sorted(glob.glob(f"results/pr_accum_{pipe}/sh_*.csv"))
            if not fs:
                continue
            d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        d = d[d.dataset.isin(("gvb", "aigvd"))].drop_duplicates(["dataset", "clip_id"])
        if d.empty:
            continue
        x6 = merged(f"pr_dispersion_{pipe}")
        if x6 is not None:
            x6 = x6[(x6.status == "ok") & (x6.kind == "dense") & (x6.eps_levels == 1)]
            p1 = x6.groupby(["dataset", "clip_id"]).flip_rate.first().rename("p1")
            d = d.join(p1, on=["dataset", "clip_id"])
        values[f"x15.r2.{pipe}"] = fmt(float(pd.to_numeric(d.add_r2, errors="coerce").median()))
        for arm, col in (("acc", "q_accum"), ("noacc", "q_noaccept"), ("dense", "q_dense")):
            hit = pd.to_numeric(d[col], errors="coerce").notna()
            values[f"x15.{arm}.{pipe}"] = pct(float(hit.mean()))
            if "p1" in d:
                values[f"x15.{arm}.p0.{pipe}"] = pct(float(hit[d.p1 == 0].mean())) if (d.p1 == 0).any() else "--"


def spearhead(values: dict) -> None:
    """The spearhead keys (sp.*): robust accuracy per attack set, z statistics, X15/X16, footprint
    (analysis/pr_spearhead.py); writes the CSVs the law and mechanism figures read."""
    import pandas as pd
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from pr_spearhead import compute
    keys, fam, law = compute()
    values.update(keys)
    fam.to_csv("results_csv/pr_spearhead_families.csv", index=False)
    law.to_csv("results_csv/pr_spearhead_law.csv", index=False)
    from pr_twin import twin_keys                     # the law relative to the random twin (Fig. 3d)
    values.update(twin_keys(write=True))
    values.update(round3_keys())
    values.update(extended_keys())
    from prereg_eval import prereg_keys                 # the pre-registered STREAM-MV GVB test
    values.update(prereg_keys(write=True))
    from prereg_eval import prereg2_keys                # the second registered test (Codec-MV, negated S3)
    values.update(prereg2_keys())
    if values.get("prereg.npass", "").isdigit() and values.get("prereg2.nheld", "").isdigit():
        values["prereg.all.npass"] = str(int(values["prereg.npass"]) + int(values["prereg2.nheld"]))
        values["prereg.all.n"] = str(int(values["prereg.nfam"]) + 2)
    from compute_hours import compute_keys              # total compute, from the job-history archive
    values.update(compute_keys())
    from surrogate_keys import surrogate_keys            # held-out fit of the learned end-to-end surrogates
    values.update(surrogate_keys())
    from controls_keys import controls_keys              # standard BPDA and the poor-proxy control (review 2026-11-03)
    values.update(controls_keys())
    sys.path.insert(0, os.path.join(ROOT, "paper", "figsrc"))
    import spear_figs                                    # Fig. 4 (fig_headroom): clips with a measured headroom, and
    for p in spear_figs.HEADROOM_PIPES:                  # still flagged per headroom bin, over the motion-vector detectors
        values[f"sp.zb.n.{p}"] = str(int(spear_figs.table(p).z.notna().sum()))
    zb = {p: spear_figs.headroom_curves(p)[0] for p in ("stream_mv", "mv_cnn", "mv_mobile", "codec_mv")}

    def zb_at(curve, label):
        out = []
        for c in zb.values():
            if curve in c and spear_figs.Z_LABELS.index(label) in list(c[curve][0]):
                out.append(c[curve][1][list(c[curve][0]).index(spear_figs.Z_LABELS.index(label))])
        return out
    for curve, tag in (("GRAD", "grad"), ("ALL", "all")):
        for label, btag in (("3\u20134", "34"), ("4\u20136", "46")):
            v = zb_at(curve, label)
            if v:
                values[f"sp.zb.{tag}.{btag}.min"], values[f"sp.zb.{tag}.{btag}.max"] = f"{min(v):.0f}\\%", f"{max(v):.0f}\\%"
    below4 = [m for c in zb.values() for x, m in zip(c["ALL"][0], c["ALL"][1]) if x < spear_figs.Z_LABELS.index("4\u20136")]
    values["sp.zb.all.lt4.max"] = f"{max(below4):.0f}\\%" if below4 else "--"
    # MV-CNN on AIGVDBench: S3Cal's law reach zeta_50 + s and the share of clips whose margin lies beyond it
    try:
        from statistics import NormalDist
        zeta50 = -NormalDist().inv_cdf(1 - 2 ** (-1 / 50))
        s_ai = float(values.get("sp.s.aigvd.mv_cnn.s3cal", "nan").replace("$-$", "-"))
        zz = spear_figs.table("mv_cnn").loc["aigvd"].z.dropna()
        if math.isfinite(s_ai) and len(zz):
            values["sp.reach.aigvd.mv_cnn"] = f"{zeta50 + s_ai:.1f}"
            values["sp.reachout.aigvd.mv_cnn"] = f"{100 * float((zz > zeta50 + s_ai).mean()):.0f}\\%"
    except (KeyError, ValueError):
        pass
    derived_keys(values)


def extended_keys() -> dict:
    """Extended results of the main claims (supplement): perceptual cost of the evasions, robust
    accuracy per generator, and the replication on folds 1-4."""
    import pandas as pd
    from pr_spearhead import FO_STD, JOBS, KIB, attacks, set_cost
    out = {}
    # perceptual cost of realized evasions at their cost-to-evade (computed inline by the attack jobs)
    for pipe in ("stream_mv", "codec_mv", "mv_cnn", "flow_ts", "clip_lp"):
        parts = []
        files = []
        for job in JOBS[pipe]:
            name = job if job.startswith("attack_") else f"pr_attack_{job}"     # as pr_spearhead.attacks names them
            mf = f"results_csv/merged/{name}.csv"
            files += [mf] if os.path.exists(mf) else glob.glob(f"results/{name}/sh_*")
        for f in files:
            if f.endswith(".final") or not os.path.getsize(f):
                continue
            try:
                parts.append(pd.read_csv(f, usecols=["status", "dataset", "fold", "clip_id", "family", "cte", "lpips",
                                                     "psnr", "ssim", "vmaf", "linf_levels", "changed_frac"]))
            except (ValueError, pd.errors.EmptyDataError):
                continue
        if not parts:
            continue
        d = pd.concat(parts)
        d = d[(d.status == "ok") & (d.fold == 0)].drop_duplicates(["dataset", "clip_id", "family"])
        d = d[np.isfinite(pd.to_numeric(d.cte, errors="coerce"))]     # evasions only: a failed attack has cte = inf
        # the evasions behind the phantom: kept evasions at 1/255 on clips the standard gradient evaluation leaves flagged
        a = attacks(pipe)
        fo = {ds: set_cost(g.pivot_table(index="clip_id", columns="family", values="cte", aggfunc="first"), FO_STD)
              for ds, g in a.groupby("dataset")}
        missed = d.apply(lambda r: r.dataset in fo and fo[r.dataset].get(r.clip_id, np.nan) > 1, axis=1)
        ph1 = d[missed & d.family.isin(KIB) & (pd.to_numeric(d.cte, errors="coerce") <= 1)]
        for grp, g in (("kib", d[d.family.isin(KIB)]), ("fo", d[d.family.isin(FO_STD)]), ("ph1", ph1)):
            if len(g) < 5:
                continue
            out[f"perc.n.{grp}.{pipe}"] = str(len(g))
            for col, nd in (("lpips", 4), ("psnr", 1), ("ssim", 4), ("vmaf", 1), ("changed_frac", 2)):
                v = pd.to_numeric(g[col], errors="coerce").median()
                out[f"perc.{col}.{grp}.{pipe}"] = ("--" if not math.isfinite(v) else
                                                   pct(v) if col == "changed_frac" else f"{v:.{nd}f}")
            out[f"perc.lv1.{grp}.{pipe}"] = pct(float((pd.to_numeric(g.linf_levels, errors="coerce") <= 1).mean()))
    # data: the evaluation pool of the five folds; S3 against the codec field on clean clips
    m = pd.read_csv("manifests/pr_folds.csv").drop_duplicates(["dataset", "clip_id"])
    for ds, g in m.groupby("dataset"):
        out[f"data.n.{ds}"] = f"{len(g):,}".replace(",", "{,}")
        out[f"data.gen.{ds}"] = f"{int((g.label == 1).sum()):,}".replace(",", "{,}")
        out[f"data.real.{ds}"] = f"{int((g.label == 0).sum()):,}".replace(",", "{,}")
    pc = [pd.read_csv(f) for f in glob.glob("results/pr_proxy_check/sh_*.csv") if os.path.getsize(f)]
    if pc:
        pc = pd.concat(pc)
        out["s3.corr.dx"], out["s3.corr.dy"] = (f"{pc.corr_dx.median():.2f}".replace("-", "$-$"),
                                                f"{pc.corr_dy.median():.2f}".replace("-", "$-$"))
        out["s3.n"] = str(len(pc))
    # robust accuracy at 1/255 per generator (fold 0, all attacked clips)
    meta = pd.read_csv("manifests/pr_folds.csv").drop_duplicates(["dataset", "clip_id"]).set_index(["dataset", "clip_id"]).generator
    for pipe in ("stream_mv", "codec_mv", "mv_cnn"):
        d = attacks(pipe)
        w = d.pivot_table(index=["dataset", "clip_id"], columns="family", values="cte", aggfunc="first")
        fo, kib = set_cost(w, FO_STD), set_cost(w, KIB)
        w = w[fo.notna() & kib.notna()]
        fo, al = set_cost(w, FO_STD), w.min(axis=1)
        gen = meta.reindex(w.index)
        for (ds, g), idx in pd.Series(range(len(w)), index=w.index).groupby([w.index.get_level_values(0), gen.values]):
            sel = idx.index
            out[f"gen.n.{ds}.{pipe}.{g}"] = str(len(sel))
            out[f"gen.fo.{ds}.{pipe}.{g}"] = pct(float((fo.loc[sel] > 1).mean()))
            out[f"gen.all.{ds}.{pipe}.{g}"] = pct(float((al.loc[sel] > 1).mean()))
    # folds 1-4: robust accuracy at 1/255, gradient evaluation vs every family
    f14 = {"codec_mv": ["pr_attack_codec_mv_f14", "pr_attack_codec_mv_fo_f14", "pr_attack_codec_mv_rand_f14"],
           "flow_ts": ["pr_attack_flow_ts_f14"], "restrav": ["pr_attack_restrav_f14"],
           "stream_mv": ["attack_stream_mv_folds"]}
    cols = ["status", "dataset", "fold", "clip_id", "family", "cte"]
    for pipe, jobs in f14.items():
        parts = []
        for j in jobs:
            mf = f"results_csv/merged/{j}.csv"
            for f in ([mf] if os.path.exists(mf) else glob.glob(f"results/{j}/sh_*")):
                if f.endswith(".final") or not os.path.getsize(f):
                    continue
                try:
                    parts.append(pd.read_csv(f, usecols=cols))
                except (ValueError, pd.errors.EmptyDataError):
                    continue
        if not parts:
            continue
        d = pd.concat(parts)
        d = d[d.status == "ok"].copy()
        d["fold"] = pd.to_numeric(d.fold, errors="coerce")
        d["cte"] = pd.to_numeric(d.cte, errors="coerce").fillna(np.inf)
        for (ds, fold), g in d.groupby(["dataset", "fold"]):
            w = g.pivot_table(index="clip_id", columns="family", values="cte", aggfunc="first")
            fo = set_cost(w, FO_STD)
            w = w[fo.notna()]
            if not len(w):
                continue
            out[f"f14.n.{ds}.{pipe}.{int(fold)}"] = str(len(w))
            out[f"f14.fo.{ds}.{pipe}.{int(fold)}"] = pct(float((set_cost(w, FO_STD) > 1).mean()))
            out[f"f14.all.{ds}.{pipe}.{int(fold)}"] = pct(float((w.min(axis=1) > 1).mean()))
    return out


def derived_keys(values: dict) -> None:
    """Numbers the text quotes as differences or ranges of other keys."""
    def num(k):
        v = values.get(k, "--").replace("\\%", "").replace("$-$", "-")
        try:
            return float(v)
        except ValueError:
            return math.nan
    for b in (1, 4, 8):                     # phantom gain: Codec-MV -> MV-CNN on the same H.264 field (GVB)
        g = {st: num(f"sp.racc{b}.{st}.gvb.mv_cnn") - num(f"sp.racc{b}.{st}.gvb.codec_mv") for st in ("fo", "all")}
        for st, d in g.items():
            values[f"sp.gain{b}.{st}"] = f"{d:+.0f}" if math.isfinite(d) else "--"
        values[f"sp.gainph{b}"] = (f"{100 * (1 - g['all'] / g['fo']):.0f}\\%"
                                   if math.isfinite(g["fo"]) and g["fo"] > 0 and math.isfinite(g["all"]) else "--")
    for ds in ("gvb", "aigvd"):             # share of the phantom gap that adding NES to the gradient evaluation closes
        for p in ("codec_mv", "mv_cnn", "stream_mv", "mv_mobile"):
            fo, fn, al = (num(f"sp.racc1.{k}.{ds}.{p}") for k in ("fo", "fones", "all"))
            if all(math.isfinite(v) for v in (fo, fn, al)) and fo - al > 0:
                values[f"sp.nesgap.{ds}.{p}"] = f"{100 * (fo - fn) / (fo - al):.0f}\\%"
    gaps = [num(f"sp.nesgap.{ds}.{p}") for ds in ("gvb", "aigvd") for p in ("codec_mv", "mv_cnn", "stream_mv", "mv_mobile")]
    gaps = [g for g in gaps if math.isfinite(g)]
    if gaps:
        values["sp.nesgap.max"] = f"{max(gaps):.0f}\\%"
    h = [num(f"sp.asr1.hsja.pool.{p}.z3") for p in ("codec_mv", "mv_cnn", "stream_mv", "mv_mobile")]
    h = [x for x in h if math.isfinite(x)]
    if h:
        values["sp.hsja.mvmin"], values["sp.hsja.mvmax"] = f"{min(h):.0f}\\%", f"{max(h):.0f}\\%"
    mv, ctl = ("codec_mv", "mv_cnn", "stream_mv", "mv_mobile"), ("clip_lp", "restrav", "flow_ts", "clip_h264", "stream")  # as in Tab. 2
    sat = [num(f"sp.sat.gvb.{p}") for p in mv]                  # spread growth from 1/255 to 4/255 noise
    sat = [x for x in sat if math.isfinite(x)]
    if sat:
        values["sp.sat.mv.gvb.lo"], values["sp.sat.mv.gvb.hi"] = f"{min(sat):.2f}", f"{max(sat):.2f}"
    for name, pipes in (("mv", mv), ("ctl", ctl)):
        for fam in ("ge", "kib"):
            v = [num(f"sp.only.{fam}.{ds}.{p}") for p in pipes for ds in ("gvb", "aigvd")]
            v = [x for x in v if math.isfinite(x)]
            if v:
                values[f"sp.only.{fam}.{name}min"] = f"{min(v):.0f}\\%"
                values[f"sp.only.{fam}.{name}max"] = f"{max(v):.0f}\\%"
    s = [abs(num(f"sp.s.gvb.{p}.{pr}")) for p, pr in (("codec_mv", "s3"), ("codec_mv", "s1"), ("codec_mv", "s2"),
         ("mv_cnn", "s3"), ("mv_cnn", "s3cal"), ("mv_cnn", "flow"), ("mv_cnn", "sscore"), ("stream_mv", "sflow"),
         ("stream_mv", "sflow"), ("mv_mobile", "s3"), ("mv_mobile", "s3cal"), ("mv_mobile", "flow"))]
    s += [abs(num(f"sp.s.aigvd.{p}.{pr}")) for p, pr in (("codec_mv", "s3"), ("stream_mv", "sflow"))]
    s = [x for x in s if math.isfinite(x)]
    if s:
        values["sp.s.mvgvb.absmax"] = f"{max(s):.1f}"
    # the searches' share of the exclusive evasions on the motion-vector detectors (kib / (kib + ge))
    sh = []
    for ds in ("gvb", "aigvd"):
        for p in mv:
            ge, kb = num(f"sp.only.ge.{ds}.{p}"), num(f"sp.only.kib.{ds}.{p}")
            if math.isfinite(ge) and math.isfinite(kb) and ge + kb > 0:
                values[f"sp.only.share.{ds}.{p}"] = f"{100 * kb / (ge + kb):.0f}\\%"
                sh.append(100 * kb / (ge + kb))
    if sh:
        values["sp.only.share.mvmin"], values["sp.only.share.mvmax"] = f"{min(sh):.0f}\\%", f"{max(sh):.0f}\\%"
    # largest shift and largest direction (sign-odd part) of any motion-vector proxy, per benchmark
    prox = (("codec_mv", "s3"), ("codec_mv", "s1"), ("codec_mv", "s2"), ("mv_cnn", "s3"), ("mv_cnn", "s3cal"),
            ("mv_cnn", "flow"), ("mv_cnn", "sscore"), ("stream_mv", "sflow"), ("stream_mv", "sbm"),
            ("stream_mv", "sscore"), ("mv_mobile", "s3"), ("mv_mobile", "s3cal"), ("mv_mobile", "flow"))
    for ds in ("gvb", "aigvd"):
        sv = [num(f"sp.s.{ds}.{p}.{pr}") for p, pr in prox]
        sv = [x for x in sv if math.isfinite(x)]
        if sv:
            values[f"sp.s.mv.{ds}.max"] = f"{max(sv):.1f}"
        ov = [num(f"sp.sodd.{ds}.{p}.{pr}") for p, pr in prox]
        ov = [x for x in ov if math.isfinite(x)]
        if ov:
            values[f"sp.sodd.mv.{ds}.max"] = f"{max(ov):.2f}"
        ov_s = [num(f"sp.sodd.{ds}.stream_mv.{pr}") for pr in ("sflow", "sbm", "sscore")]
        ov_s = [abs(x) for x in ov_s if math.isfinite(x)]
        if ov_s:
            values[f"sp.sodd.streammv.{ds}.absmax"] = f"{max(ov_s):.2f}"
        cv = [num(f"sp.s.{ds}.{k}") for k in ("clip_lp.exact", "restrav.exact", "flow_ts.exact",
                                               "clip_h264.bpda_identity", "stream.bpda_identity")]
        cv = [x for x in cv if math.isfinite(x)]
        if cv:
            values[f"sp.s.ctl.{ds}.lo"], values[f"sp.s.ctl.{ds}.hi"] = f"{min(cv):.1f}", f"{max(cv):.1f}"  # as Tab. 1


def round3_keys() -> dict:
    """Round-3 runs: X16 composition with controls, X17 on MPEG-4, the pre-registered STREAM-MV
    prediction, and the spread ratio (one patch vs dense) per pipeline."""
    import json
    import pandas as pd
    from pr_spearhead import merged
    out = {}
    for pipe in ("stream_mv", "mv_cnn", "codec_mv", "flow_ts", "clip_h264"):
        o = merged(f"pr_oracle_{pipe}")
        if o is None:
            continue
        o = o[o.dataset.isin(["gvb", "aigvd"])]
        for lv in (1, 4):
            g = o[pd.to_numeric(o.get("eps_levels", pd.Series(1, index=o.index)), errors="coerce").fillna(1) == lv]
            if not len(g):
                continue
            for k in (10, 100):
                r = []
                for row in g.itertuples():
                    kk, js, jp = json.loads(row.ks), json.loads(row.joint_score), json.loads(row.joint_pred)
                    ke = min(k, int(row.n_disjoint))
                    if ke in kk and row.clean_score - jp[kk.index(ke)] > 0:
                        r.append((row.clean_score - js[kk.index(ke)]) / (row.clean_score - jp[kk.index(ke)]))
                if len(r) >= 5:
                    out[f"sp.x16.eff{k}.e{lv}.{pipe}"] = f"{np.median(r):.2f}" if np.median(r) >= 0.095 else f"{np.median(r):.3f}"
            out[f"sp.x16.n.e{lv}.{pipe}"] = str(len(g))
            out[f"sp.x16.oracle.e{lv}.{pipe}"] = pct(float((pd.to_numeric(g.oracle_evaded, errors="coerce") > 0).mean()))
    f = merged("pr_footprint_mpeg4")
    if f is not None:
        f = f[f.dataset.isin(["gvb", "aigvd"])]
        out["sp.foot4.clips"] = str(f.clip_id.nunique())
        for cfg, g in f.groupby("config"):
            c = cfg.replace("mpeg4_", "")
            out[f"sp.foot4.changed.{c}"] = f"{g.n_changed.median():.0f}"
            out[f"sp.foot4.upfrac.{c}"] = pct(float(((g.n_upstream + g.n_earlier_frames) > 0).mean()))
            out[f"sp.foot4.later.{c}"] = pct(float((g.n_later_frames > 0).mean()))
            out[f"sp.foot4.frames.{c}"] = f"{g.frames_touched.median():.0f}"
    from pr_spearhead import PIPES, x6_rows
    for pipe in PIPES:                     # spread: sd of the score under one patch / under dense noise
        try:
            x = x6_rows(pipe)
        except ValueError:
            continue
        x = x[x.eps_levels == 1].pivot_table(index=["dataset", "clip_id"], columns="kind", values="delta_sd")
        if {"patch", "dense"} <= set(x.columns):
            out[f"sp.spread.{pipe}"] = f"{(x.patch / x.dense.replace(0, np.nan)).median():.2f}"
    return out


def prereg_tally(values: dict) -> None:
    """Every prediction fixed before its run, split by whether the law applies: a single step's shift with independent
    checks (STREAM-MV GVB, Codec-MV's negated S3, the MV-CNN dose series) or a direction that compounds over many
    steps (NES with 5k/10k queries, the Flow-TS dose series, whose diluted exact gradient stays strong)."""
    def num(k):
        try:
            return int(values[k])
        except (KeyError, ValueError):
            return None
    weak = [(num("prereg.npass"), num("prereg.nfam")), (num("prereg2.nheld"), 2),
            (num("dose.mv_cnn.npass"), num("dose.mv_cnn.n"))]
    strong = [(num("nesb.npass"), num("nesb.n")), (num("dose.flow_ts.npass"), num("dose.flow_ts.n"))]
    for name, parts in (("weak", weak), ("strong", strong)):
        parts = [(a, b) for a, b in parts if a is not None and b]
        if parts:
            values[f"prereg.{name}.npass"] = str(sum(a for a, _ in parts))
            values[f"prereg.{name}.n"] = str(sum(b for _, b in parts))

    def flt(k):
        try:
            return float(values[k].replace("$-$", "-"))
        except (KeyError, ValueError, AttributeError):
            return None
    # the null 'no reach beyond the twin' (dz50 = 0 +- 0.5) on the same twelve. On STREAM-MV the probe's shift rounds to
    # zero, so the null's predictions there coincide with the model's.
    neg = [abs(v) <= 0.5 for v in (flt("prereg2.dz.gvb"), flt("prereg2.dz.aigvd")) if v is not None]
    parts = [num("prereg.npass"), sum(neg) if len(neg) == 2 else None, num("dose.mv_cnn.null.npass")]
    if all(v is not None for v in parts):
        values["prereg.weak.null.npass"] = str(sum(parts))
        # the predictions that can tell the model from that null: all but the six on STREAM-MV, whose shift is ~0
        sep = [(num("prereg2.nheld"), 2, parts[1]), (num("dose.mv_cnn.npass"), num("dose.mv_cnn.n"), parts[2])]
        if all(a is not None and b for a, b, _ in sep):
            values["prereg.weak.sep.n"] = str(sum(b for _, b, _ in sep))
            values["prereg.weak.sep.npass"] = str(sum(a for a, _, _ in sep))
            values["prereg.weak.sep.null.npass"] = str(sum(c for _, _, c in sep))
    if "prereg.weak.n" in values and "prereg.strong.n" in values:
        values["prereg.total.n"] = str(int(values["prereg.weak.n"]) + int(values["prereg.strong.n"]))


def main() -> int:
    values: dict = {}
    clean(values)
    x10(values)
    x1(values)
    x1_families(values)
    x1_families(values, "strict", prefix="x1s")
    x1_ci(values)
    x3(values)
    x5(values)
    x5m(values)
    x6(values)
    x7(values)
    x8(values)
    x14(values)
    strata(values)
    lottery(values)
    cost(values)
    harden(values)
    adv(values)
    pergen(values)
    binarization(values)
    x7_paired(values)
    landscape(values)
    x15(values)
    spearhead(values)
    from frame_timing import frame_timing_keys     # supplement S2.1: frame-timing controls (review R1)
    values.update(frame_timing_keys())
    from step2 import step2_keys                     # Sec. 6 protocol step 2 with explicit decision rules (review R2)
    values.update(step2_keys())
    from nes_budget import nes_budget_keys           # pre-specified NES budget test (review R2-W1)
    values.update(nes_budget_keys())
    from threat_model import tm_keys                 # robust accuracy per attacker capability (E1, 2026-11-03)
    values.update(tm_keys())
    from encoder_settings_summary import es_keys     # encoder choice (bitstream forgery) and settings transfer (E1, E3)
    values.update(es_keys())
    from encoder_transfer import encoder_transfer_keys   # evasions under other H.264 settings (review R1-W2)
    values.update(encoder_transfer_keys())
    from check_distinct import check_distinct_keys   # distinct realized checks per attack (review R2-W3)
    values.update(check_distinct_keys())
    from dose import dose_keys                       # dose-response test of the law (review R2)
    values.update(dose_keys())
    from odds_freeze import odds_pre_keys            # the odds test frozen before MV-MobileNet's attacks
    values.update(odds_pre_keys())
    from phantom_ci import phantom_ci_keys           # paired 95% intervals on each phantom (review of 2026-11-03)
    values.update(phantom_ci_keys())
    prereg_tally(values)
    lines =["% Generated by analysis/pr_fill.py -- do not edit; re-run the script instead.",
             *(f"\\setR{{{k}}}{{{v}}}" for k, v in sorted(values.items()))]
    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"RESULT exp=pr_fill keys={len(values)} out={OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
