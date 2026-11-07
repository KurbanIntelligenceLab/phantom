#!/usr/bin/env python3
"""The shifted-lottery law in its assumption-light form (paper Sec. 5.1, Fig. 3d), fold 0.

1. Twin test. For every attack family on a motion-vector pipeline: its excess reach over the
   random-direction twin with the same number n of realized checks, dz50 = z50(family) - z50(twin) on
   the clips both ran (probit fits; paired bootstrap over clips), against the coherent shift s of the
   family's direction, measured independently of any attack by the sign-symmetric slope probe
   (66 queries per clip): s = median over clips of -(d_g - mean random step) / sd at one gray level;
   a negated proxy uses the probe's own opposite step d_-g (which is not -s when the step has an even,
   sign-independent part). Twins: n = 10 -> PGD along random directions; n = 50 -> the same plus
   (zeta_50 - zeta_10); n = 1,000 -> PGD along random directions with every iterate checked (else
   1,000 i.i.d. draws). Prop. (shifted lottery) predicts dz50 = s for an attack that does not keep its
   realized gains; a search that keeps them can exceed it.
2. X15 in each arm's own noise units: Square's 1,000 proposals applied alone (uncomposed) against
   z_patch = margin / sd under one-patch draws, dense draws against z_dense, and the same proposals kept
   when they help (composed) against z_patch. Unkept arms should sit near zeta_1000 = 3.20.
3. The shift s of every direction we have, including the controls' exact or identity gradients.

    python analysis/pr_twin.py     # writes results_csv/pr_twin.csv, results_csv/pr_x15_units.csv
twin_keys() returns the paper keys (sp.twin.*, sp.nes.*, sp.x15u.*, sp.s.*); pr_fill.py calls it.
"""
from __future__ import annotations

import glob
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pr_law import checks, probit_z50, zeta  # noqa: E402
from pr_spearhead import MV_PIPES, attacks, merged, x6_rows  # noqa: E402
from pr_stats import keyed_rng  # noqa: E402

STEERED = {"square", "simba", "nes", "nes_patch", "oracle_iter", "hsja", "x15_composed"}
KEEP = {"square", "simba", "x15_composed"}
PROXY_KEYS = ("s3cal", "sscore", "sflow", "sbm", "flow", "s3", "s2", "s1")
# superseded slope probes (kept on disk, not read): the first MV-CNN flow probe predates the sign-symmetric one
SKIP_SLOPE = {"pr_slope_mv_cnn_flow"}
CONTROLS = ("flow_ts", "clip_h264", "clip_lp", "restrav", "stream")


def zt(pipe: str, kind: str = "dense") -> pd.DataFrame:
    x6 = x6_rows(pipe)
    x6 = x6[(x6.kind == kind) & (x6.eps_levels == 1)]
    x6 = x6.assign(z=(x6.clean_score - x6.tau) / x6.delta_sd.replace(0, np.nan))
    return x6.set_index(["dataset", "clip_id"])[["z", "delta_sd"]]


def proxy_of(pipe: str, fam: str):
    m = re.search(r"_mix(\d+)_([a-z0-9]+)$", fam)       # dose-response: PGD along w sign(g) + (1 - w) n
    if m:
        return f"{m.group(2)}_mix{m.group(1)}"
    if "rand" in fam or "iid" in fam or fam in ("x15_uncomposed", "x15_dense"):
        return "none"
    for k in PROXY_KEYS:
        if f"_{k}" in fam:
            return k
    if pipe in ("flow_ts", "clip_lp", "restrav"):
        return "exact"
    if pipe == "clip_h264":
        return "bpda_identity"
    return None


def shifts(pipe: str, z: pd.DataFrame) -> dict:
    """(dataset, proxy) -> {s, odd, n}: the slope probe with the most clips at one gray level."""
    out = {}
    paths = (glob.glob(os.path.join(ROOT, "results", f"pr_slope_{pipe}_*")) + [os.path.join(ROOT, "results", f"pr_slope_{pipe}")]
             + glob.glob(os.path.join(ROOT, "results", f"slope_{pipe}_*"))
             + glob.glob(os.path.join(ROOT, "results", f"ph_slope_{pipe}_*")))          # newer jobs: no pr_ prefix
    for path in paths:
        name = os.path.basename(path)
        if name in SKIP_SLOPE or not os.path.isdir(path):
            continue
        if any(o != pipe and o.startswith(pipe + "_") and (name.startswith(f"pr_slope_{o}") or name.startswith(f"slope_{o}") or name.startswith(f"ph_slope_{o}"))
               for o in MV_PIPES + CONTROLS):
            continue                                       # e.g. stream vs stream_mv
        d = merged(name)
        if d is None or not len(d) or "descent_adv" not in d:
            continue
        d = d[(d.t_levels == 1) & (d.fold == 0)].drop_duplicates(["dataset", "clip_id", "proxy"])
        d = d.join(z, on=["dataset", "clip_id"]).dropna(subset=["delta_sd"])
        for (ds, pr), g in d.groupby(["dataset", "proxy"]):
            s = -g.descent_adv / g.delta_sd
            has_neg = "d_grad_neg" in g and g.d_grad_neg.notna().any()
            odd = ((g.d_grad_neg - g.d_grad) / 2 / g.delta_sd) if has_neg else None
            s_neg = (-(g.d_grad_neg - (g.d_grad - g.descent_adv)) / g.delta_sd) if has_neg else None
            rec = {"s": float(s.median()), "odd": float(odd.median()) if odd is not None else np.nan,
                   "s_neg": float(s_neg.median()) if s_neg is not None else np.nan, "n": len(s),
                   "s_z3": float(s[g.z >= 3].median()) if (g.z >= 3).any() else np.nan, "src": name}
            if (ds, pr) not in out or rec["n"] > out[(ds, pr)]["n"]:
                out[(ds, pr)] = rec
    return out


def with_x15(pipe: str, att: pd.DataFrame) -> pd.DataFrame:
    acc = merged(f"pr_accum_{pipe}")
    if acc is None:
        return att
    acc = acc[acc.dataset.isin(["gvb", "aigvd"])].drop_duplicates(["dataset", "clip_id"])
    for arm, col in (("x15_composed", "q_accum"), ("x15_uncomposed", "q_noaccept"), ("x15_dense", "q_dense")):
        a = acc[["dataset", "clip_id"]].copy()
        a["family"] = arm
        a["cte"] = np.where(pd.to_numeric(acc[col], errors="coerce").notna(), 1.0, np.inf)
        att = pd.concat([att, a], ignore_index=True)
    return att



def rand_many_queries(pipe: str) -> pd.Series:
    """Per (dataset, clip): queries until PGD along random directions with every iterate checked (pgd_rand_many)
    first evaded at 1/255, inf if it did not (the clean-clip score is the first query). Truncating this run at n
    checks gives a measured random twin for an attack with n checks."""
    from pr_spearhead import JOBS
    parts = []
    for job in JOBS.get(pipe, []):
        name = job if job.startswith(("attack_", "ph_")) else f"pr_attack_{job}"
        mf = os.path.join(ROOT, "results_csv", "merged", f"{name}.csv")
        for f in ([mf] if os.path.exists(mf) else glob.glob(os.path.join(ROOT, "results", name, "sh_*.csv"))):
            if f.endswith(".final") or not os.path.getsize(f):
                continue
            try:
                parts.append(pd.read_csv(f, usecols=["status", "dataset", "fold", "clip_id", "family", "cte", "queries"]))
            except (ValueError, pd.errors.EmptyDataError):
                continue
    if not parts:
        return pd.Series(dtype=float)
    d = pd.concat(parts)
    d = d[(d.status == "ok") & (d.fold == 0) & (d.family == "pgd_rand_many")].drop_duplicates(["dataset", "clip_id"])
    cte = pd.to_numeric(d.cte, errors="coerce")
    q = pd.to_numeric(d.queries, errors="coerce").where(cte <= 1, np.inf)
    return pd.Series(q.to_numpy(), index=pd.MultiIndex.from_frame(d[["dataset", "clip_id"]]))


def twin_table(rng) -> pd.DataFrame:
    recs = []
    for pipe in MV_PIPES:
        try:
            z, att = zt(pipe), attacks(pipe)[["dataset", "clip_id", "family", "cte"]]
        except ValueError:                 # a detector whose margins or attacks have not landed yet
            continue
        sh = shifts(pipe, z)
        qrand = rand_many_queries(pipe)
        att = with_x15(pipe, att)
        att = att.join(z[["z"]], on=["dataset", "clip_id"]).dropna(subset=["z"])
        for ds in ("gvb", "aigvd"):
            g = att[att.dataset == ds]
            if g.empty:
                continue
            w = g.pivot_table(index="clip_id", columns="family", values="cte", aggfunc="first")
            zz = g.drop_duplicates("clip_id").set_index("clip_id").z
            t1000 = "pgd_rand_many" if "pgd_rand_many" in w and w.pgd_rand_many.notna().sum() >= 15 else \
                ("random_iid" if "random_iid" in w else None)
            qd = qrand.xs(ds) if len(qrand) and ds in qrand.index.get_level_values(0) else pd.Series(dtype=float)
            for fam in list(w.columns):
                if fam in ("pgd_rand", t1000, "x15_dense", "hsja") or "@" in fam:
                    continue
                n = 1000 if fam.startswith("x15") else checks(fam)
                # twin: the random-direction loop with the same realized checks. Between 10 and 1,000 checks it is the
                # 1,000-check random loop truncated at n checks where that run exists (measured); otherwise the
                # 10-check loop shifted by the Gaussian difference zeta_n - zeta_10
                if n == 1000:
                    twin, adj = t1000, 0.0
                elif 10 < n < 1000 and len(qd.reindex(w.index).dropna()) >= 15:
                    twin, adj = f"pgd_rand_many@{n}", 0.0
                    if twin not in w:
                        w[twin] = np.where(qd.reindex(w.index) <= n + 1, 1.0, np.where(qd.reindex(w.index).notna(), np.inf, np.nan))
                elif 10 <= n < 1000:
                    twin, adj = "pgd_rand", zeta(n) - zeta(10)
                else:
                    twin, adj = None, 0.0
                if twin is None or twin not in w:
                    continue
                pair = w[[fam, twin]].dropna()
                if len(pair) < 15:
                    continue
                zc = zz.reindex(pair.index).to_numpy()
                y1, y2 = (pair[fam] <= 1).to_numpy(), (pair[twin] <= 1).to_numpy()
                dz = probit_z50(zc, y1) - probit_z50(zc, y2) - adj
                boots, r = [], keyed_rng("twin", pipe, ds, fam)
                for _ in range(300):
                    i = r.integers(0, len(pair), len(pair))
                    boots.append(probit_z50(zc[i], y1[i]) - probit_z50(zc[i], y2[i]) - adj)
                lo, hi = np.nanpercentile(np.clip(boots, -15, 15), [5, 95])
                pr = proxy_of(pipe, fam)
                if pr == "none":
                    s, odd = 0.0, 0.0
                elif pr in (None,) or (ds, pr) not in sh:
                    s, odd = np.nan, np.nan
                elif "_neg_" in fam:
                    s, odd = sh[(ds, pr)]["s_neg"], -sh[(ds, pr)]["odd"]
                else:
                    s, odd = sh[(ds, pr)]["s"], sh[(ds, pr)]["odd"]
                sat = not (0.05 <= y1.mean() <= 0.95 and 0.05 <= y2.mean() <= 0.95)
                recs.append({"pipe": pipe, "dataset": ds, "family": fam, "n": n, "twin": twin,
                             "twin_measured": int(adj == 0.0), "clips": len(pair),
                             "steered": int(fam in STEERED), "keeps": int(fam in KEEP), "asr1": float(y1.mean()),
                             "asr1_twin": float(y2.mean()), "dz50": dz, "lo": lo, "hi": hi, "s": s, "s_odd": odd,
                             "proxy": pr or "", "saturated": int(sat)})
    return pd.DataFrame(recs)


def x15_units(rng) -> pd.DataFrame:
    recs = []
    for pipe in MV_PIPES:
        a = merged(f"pr_accum_{pipe}")
        if a is None:
            continue
        zd = zt(pipe, "dense").z.rename("zd")
        zp = zt(pipe, "patch").z.rename("zp")
        a = a[a.dataset.isin(["gvb", "aigvd"])].drop_duplicates(["dataset", "clip_id"]).set_index(["dataset", "clip_id"])
        a = a.join(zd).join(zp).dropna(subset=["zd", "zp"])
        for ds in ("gvb", "aigvd"):
            if ds not in a.index.get_level_values(0):
                continue
            g = a.loc[ds]
            for arm, col, zc in (("uncomposed", "q_noaccept", "zp"), ("dense", "q_dense", "zd"), ("composed", "q_accum", "zp")):
                y = pd.to_numeric(g[col], errors="coerce").notna().to_numpy()
                zv = g[zc].to_numpy()
                z50 = probit_z50(zv, y)
                r = keyed_rng("x15_units", pipe, ds, arm)
                boots = [probit_z50(zv[i], y[i]) for i in (r.integers(0, len(g), len(g)) for _ in range(200))]
                lo, hi = np.nanpercentile(np.clip(boots, -60, 60), [2.5, 97.5])
                share = float(y.mean())                  # as the twin cells: not identified when nearly all or none evade
                recs.append({"pipe": pipe, "dataset": ds, "arm": arm, "clips": len(g), "z50": z50, "lo": lo, "hi": hi,
                             "evaded": share, "identified": int(0.05 <= share <= 0.95),
                             "zp_over_zd": float(np.median(g.zp / g.zd)), "zeta1000": zeta(1000)})
    return pd.DataFrame(recs)


def all_shifts() -> pd.DataFrame:
    recs = []
    for pipe in MV_PIPES + CONTROLS:
        try:
            z = zt(pipe)
        except (ValueError, FileNotFoundError):
            continue
        for (ds, pr), v in shifts(pipe, z).items():
            recs.append({"pipe": pipe, "dataset": ds, "proxy": pr, **v})
    return pd.DataFrame(recs)


def fmt(v, nd=1):
    if v is None or not np.isfinite(v):
        return "--"
    v = round(float(v), nd) + 0.0                      # + 0.0 turns -0.0 into 0.0
    return f"{v:.{nd}f}" if v >= 0 else f"$-${abs(v):.{nd}f}"


def lodo_keys(u: pd.DataFrame) -> dict:
    """The law's fit with one detector left out (sp.twin.lodo.<pipe>.*), its fitted slope, and the bias per number of
    checks: the correlation tracks the spread of s, so the error, coverage and slope are reported alongside it."""
    keys = {}
    def fit(v):
        e = v.dz50 - v.s
        return {"k": str(len(v)), "mae": f"{float(e.abs().mean()):.2f}", "bias": fmt(float(e.mean()), 2),
                "corr": f"{float(np.corrcoef(v.dz50, v.s)[0, 1]):.2f}",
                "cover": f"{100 * float(((v.lo <= v.s) & (v.s <= v.hi)).mean()):.0f}\\%",
                "slope": f"{float(np.polyfit(v.s, v.dz50, 1)[0]):.2f}",
                "slo": fmt(float(v.s.min())), "shi": fmt(float(v.s.max()))}
    if len(u) > 2:
        keys.update({f"sp.twin.{k}": v for k, v in fit(u).items() if k in ("slope",)})
    maes, covers = [], []
    for pipe in sorted(u["pipe"].unique()):
        v = u[u["pipe"] != pipe]
        if len(v) > 2:
            f = fit(v)
            keys.update({f"sp.twin.lodo.{pipe}.{k}": x for k, x in f.items()})
            maes.append(float(f["mae"])); covers.append(float(f["cover"].rstrip("\\%")))
    if maes:
        keys["sp.twin.lodo.mae.lo"], keys["sp.twin.lodo.mae.hi"] = f"{min(maes):.2f}", f"{max(maes):.2f}"
        keys["sp.twin.lodo.cover.lo"], keys["sp.twin.lodo.cover.hi"] = f"{min(covers):.0f}\\%", f"{max(covers):.0f}\\%"
    for n in (10, 50, 1000):
        v = u[u.n == n]
        if len(v) > 2:
            keys[f"sp.twin.bias.n{n}"] = fmt(float((v.dz50 - v.s).mean()), 2)
    return keys


def twin_keys(write: bool = False) -> dict:
    rng = np.random.default_rng(0)
    tw, xu, sh = twin_table(rng), x15_units(rng), all_shifts()
    if write:
        tw.to_csv(os.path.join(ROOT, "results_csv", "pr_twin.csv"), index=False)
        xu.to_csv(os.path.join(ROOT, "results_csv", "pr_x15_units.csv"), index=False)
        sh.to_csv(os.path.join(ROOT, "results_csv", "pr_shifts.csv"), index=False)
    keys = {}
    # unsteered proxy families (not the random controls themselves): the law's prediction dz50 = s
    u = tw[(tw.steered == 0) & ~tw.proxy.isin(["none", ""]) & tw.s.notna() & np.isfinite(tw.dz50) & (tw.saturated == 0)
           & ~tw.family.str.contains("_mix", na=False)]          # the dose-response series is reported apart
    if len(u):
        err = u.dz50 - u.s
        keys["sp.twin.k"] = str(len(u))
        keys["sp.twin.cover"] = f"{100 * float(((u.lo <= u.s) & (u.s <= u.hi)).mean()):.0f}\\%"   # 90% CI contains s
        keys["sp.twin.dropped"] = str(int(((tw.steered == 0) & ~tw.proxy.isin(["none", ""]) & (tw.saturated == 1)).sum()))
        keys["sp.twin.bias"] = fmt(float(err.mean()), 2)
        keys["sp.twin.mae"] = f"{float(err.abs().mean()):.1f}"
        keys["sp.twin.corr"] = f"{float(np.corrcoef(u.dz50, u.s)[0, 1]):.2f}" if len(u) > 2 else "--"
        # the null 'no reach beyond the twin' (dz50 = 0) on the same cells, for comparison
        keys["sp.twin.null.mae"] = f"{float(u.dz50.abs().mean()):.1f}"
        keys["sp.twin.null.cover"] = f"{100 * float(((u.lo <= 0) & (0 <= u.hi)).mean()):.0f}\\%"
        # where the model's advantage over that null comes from (review 2026-10-27): cells with a small shift, where the
        # two predictions nearly coincide, against cells with |s| >= 0.5; and per detector and benchmark
        big = u.s.abs() >= 0.5
        for name, v in (("small", u[~big]), ("big", u[big])):
            keys[f"sp.twin.{name}.k"] = str(len(v))
            if len(v):
                keys[f"sp.twin.{name}.mae"] = f"{float((v.dz50 - v.s).abs().mean()):.2f}"
                keys[f"sp.twin.{name}.null.mae"] = f"{float(v.dz50.abs().mean()):.2f}"
        keys["sp.twin.big.mv_cnn"] = str(int((u[big]["pipe"] == "mv_cnn").sum()))
        v = u[u["pipe"] != "mv_cnn"]
        if len(v):
            keys["sp.twin.lodo.mv_cnn.null.mae"] = f"{float(v.dz50.abs().mean()):.2f}"
        better = [float((g.dz50 - g.s).abs().mean()) < float(g.dz50.abs().mean()) for _, g in u.groupby(["pipe", "dataset"])]
        keys["sp.twin.pairs.n"], keys["sp.twin.pairs.better"] = str(len(better)), str(sum(better))
        keys.update(lodo_keys(u))
    for (pipe, ds, fam), r in tw.set_index(["pipe", "dataset", "family"]).iterrows():
        keys[f"sp.twin.dz.{ds}.{pipe}.{fam}"] = "n.i." if int(r.saturated) else fmt(r.dz50)   # not identified
    keys["sp.twin.gauss"] = str(int(((tw.twin_measured == 0) & (tw.steered == 0) & (tw.saturated == 0)
                                     & ~tw.proxy.isin(["none", ""]) & tw.s.notna()).sum()))
    nes = tw[(tw.family == "nes") & (tw.saturated == 0)]
    if len(nes):
        keys["sp.nes.dz.lo"], keys["sp.nes.dz.hi"] = fmt(float(nes.dz50.min())), fmt(float(nes.dz50.max()))
    kb = tw[(tw.keeps == 1) & (tw.saturated == 0) & np.isfinite(tw.dz50)]
    if len(kb):
        keys["sp.keep.dz.lo"], keys["sp.keep.dz.hi"] = fmt(float(kb.dz50.min())), fmt(float(kb.dz50.max()))
    for n in (10, 50, 1000):
        v = u[u.n == n]
        if len(v) > 2:
            keys[f"sp.twin.mae.n{n}"] = f"{float((v.dz50 - v.s).abs().mean()):.1f}"
    if len(xu):
        ok = xu[xu.identified == 1]                     # ranges over identified cells only; the others print n.i.
        unk = ok[ok.arm != "composed"].z50
        kept = ok[ok.arm == "composed"].z50
        keys["sp.x15u.unkept.lo"], keys["sp.x15u.unkept.hi"] = f"{unk.min():.1f}", f"{unk.max():.1f}"
        keys["sp.x15u.kept.lo"], keys["sp.x15u.kept.hi"] = f"{kept.min():.0f}", f"{kept.max():.0f}"
        for r in xu.itertuples():
            keys[f"sp.x15u.{r.arm}.{r.dataset}.{r.pipe}"] = f"{r.z50:.1f}" if r.identified else "n.i."
    for r in sh.itertuples():
        keys[f"sp.s.{r.dataset}.{r.pipe}.{r.proxy}"] = fmt(r.s)
        if np.isfinite(r.s_neg):
            keys[f"sp.sneg.{r.dataset}.{r.pipe}.{r.proxy}"] = fmt(r.s_neg)
        if np.isfinite(r.odd):
            keys[f"sp.sodd.{r.dataset}.{r.pipe}.{r.proxy}"] = fmt(r.odd, 2)
            keys[f"sp.soddneg.{r.dataset}.{r.pipe}.{r.proxy}"] = fmt(-r.odd, 2)     # the negated proxy's direction
    sh = sh[~sh.proxy.astype(str).str.contains("_mix")] if len(sh) else sh   # dose-response probes are not proxies
    ctl = sh[sh["pipe"].isin(["flow_ts", "clip_h264", "clip_lp", "restrav"])]
    if len(ctl):
        keys["sp.s.ctl.lo"], keys["sp.s.ctl.hi"] = f"{ctl.s.min():.1f}", f"{ctl.s.max():.1f}"
    mv = sh[sh["pipe"].isin(["stream_mv", "codec_mv"]) | ((sh["pipe"] == "mv_cnn") & (sh.dataset == "gvb"))]
    if len(mv):
        keys["sp.s.mv.absmax"] = f"{mv.s.abs().max():.1f}"
    return keys


def main() -> int:
    keys = twin_keys(write=True)
    tw = pd.read_csv(os.path.join(ROOT, "results_csv", "pr_twin.csv"))
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 400)
    print(tw.sort_values(["steered", "pipe", "dataset", "n", "family"]).round(2).to_string(index=False))
    print(pd.read_csv(os.path.join(ROOT, "results_csv", "pr_x15_units.csv")).round(2).to_string(index=False))
    print(pd.read_csv(os.path.join(ROOT, "results_csv", "pr_shifts.csv")).round(2).to_string(index=False))
    print(" ".join(f"{k}={v}" for k, v in sorted(keys.items()) if not k.startswith(("sp.twin.dz.", "sp.s.", "sp.sodd.", "sp.x15u.")) or k.startswith("sp.x15u.un") or k.startswith("sp.x15u.kept")))
    print(f"RESULT exp=pr_twin cells={len(tw)} keys={len(keys)} -> results_csv/pr_twin.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
