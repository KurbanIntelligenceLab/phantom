#!/usr/bin/env python3
"""Every number of the spearhead narrative (paper/PLAN.md §0), fold 0.

Attack sets per pipeline (explicit job lists; main condition only):
  FO      standard gradient evaluation: PGD (10 realized checks) and APGD (50) with the pipeline's
          gradient (exact, BPDA-identity, straight-through) or every proxy we built; per clip the
          most successful one (the reading most favourable to gradient attacks);
  FO1000  the same loop with every iterate checked (10 restarts x 100 steps = 1,000 checks);
  RAND    controls without information: PGD along random directions (10 and 1,000 checks), 1,000
          i.i.d. dense or smooth random-sign draws;
  ZO      score-based query attacks (Square, SimBA, NES; 1,000 queries);
  ALL     every attack above and HopSkipJump.
Robust accuracy = share of attacked (flagged) clips that no attack of the set evades at the budget,
on the clips every core family (FO and Square) finished; on all clips and on clips with z >= 3, where
z = (clean score - tau) / sd of the score under 128 dense +-1-level draws (X6). Also: z statistics and
noise saturation per pipeline, X15/X16 on z >= 3 clips, the encoder footprint (X17), the per-family
ASR used by the mechanism text, and the z50 ladder (probit fit, bootstrap interval; analysis/pr_law.py
conventions). Partial runs are read from raw shards (incl. rows of running tasks); merged files win.

    python analysis/pr_spearhead.py        # prints the table, writes results_csv/pr_spearhead_*.csv
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pr_law import checks, probit_z50, zeta  # noqa: E402
from pr_stats import keyed_rng  # noqa: E402

JOBS = {
    "clip_lp": ["clip_lp", "clip_lp_final", "clip_lp_rand", "attack_clip_lp_1k", "ph_attack_clip_lp_poor"],
    "restrav": ["restrav", "attack_restrav_1k"],
    "flow_ts": ["flow_ts", "attack_flow_ts_1k", "ph_attack_flow_ts_poor"],      # poor-proxy control, 2026-11-03
    "clip_h264": ["clip_h264", "attack_clip_h264_1k"],
    "codec_mv": ["codec_mv", "codec_mv_fo", "codec_mv_final", "codec_mv_iid", "codec_mv_many", "codec_mv_rand",
                 "attack_codec_mv_neg", "attack_codec_mv_learned", "attack_codec_mv_rand_many",   # twin, 2026-10-13
                 "ph_attack_codec_mv_bpda", "ph_attack_codec_mv_bpda_b", "ph_attack_codec_mv_rays",
                 "ph_attack_codec_mv_search10k"],                                                   # standard BPDA, 2026-11-03
    "mv_cnn": ["mv_cnn", "mv_cnn_s3cal", "mv_cnn_flow", "mv_cnn_sscore", "mv_cnn_many", "mv_cnn_iid", "mv_cnn_rand",
               "mv_cnn_rndctl", "mv_cnn_dirctl", "mv_cnn_neg", "attack_mv_cnn_dose",
               "ph_attack_mv_cnn_apgd_flow", "ph_attack_mv_cnn_apgd_flow_b148", "ph_attack_mv_cnn_bpda",
               "ph_attack_mv_cnn_bpda_b", "ph_attack_mv_cnn_rays", "ph_attack_mv_cnn_search10k"],
    "stream_mv": ["stream_mv", "stream_mv_ctl", "attack_stream_mv_ladder", "attack_stream_mv_sscore",
                  "ph_attack_stream_mv_uniform", "ph_attack_stream_mv_bpda",
                  "ph_attack_stream_mv_bpda_b", "ph_attack_stream_mv_rays", "ph_attack_stream_mv_search10k"],     # clips 100-199; standard BPDA
    "mv_mobile": ["attack_mv_mobile", "attack_mv_mobile_many", "ph_attack_mv_mobile_bpda", "ph_attack_mv_mobile_rays",
                  "ph_attack_mv_mobile_search10k"],   # MV-MobileNet, review R1
    "stream": ["stream"],
    "fusion_lr": ["fusion_lr"],
    "fusion_or": ["fusion_or"],
    "jpeg_dct": ["ph_attack_jpeg_dct"],               # held-out pipeline (E4, 2026-10-28)
}
PIPES = ("clip_lp", "restrav", "flow_ts", "clip_h264", "stream", "codec_mv", "mv_cnn", "stream_mv", "mv_mobile", "fusion_lr",
         "fusion_or")
MV_PIPES = ("codec_mv", "mv_cnn", "stream_mv", "mv_mobile")
PROXIES = ("s3", "s3cal", "flow", "sscore", "sflow", "sbm",
           "s1", "s2", "eot_s1", "eot_s2",   # Codec-MV's learned regressors (with EOT), review R2 2026-10-11
           "djpeg")                          # the held-out JPEG/DCT detector's differentiable JPEG (2026-10-28)
FO_STD = {"pgd", "apgd"} | {f"{a}_{p}" for a in ("pgd", "apgd") for p in PROXIES}
BPDA = {f"{a}_st_{p}" for a in ("pgd", "apgd") for p in PROXIES}   # standard BPDA: realized forward, proxy backward
FO_STD |= BPDA
FO_1000 = {"pgd_many"} | {f"pgd_{p}_many" for p in PROXIES}
RAND = {"pgd_rand", "pgd_rand_many", "random_iid", "smooth_iid"}
ZO = {"square", "simba", "nes"}
KIB = {"square", "simba"}             # searches that keep their gains (accept a proposal only if the score falls)
AA = {"apgd"} | {f"apgd_{p}" for p in PROXIES} | {"square"}   # AutoAttack-style: APGD through each proxy plus Square
LABEL = {"hsja", "rays_5k"}           # label-only attacks: HopSkipJump and RayS, 5,000 queries each
# convergence check (E6, 2026-11-06): Square again from a new start with 10,000 queries at 1/255, on the clips the
# other attacks leave flagged (on every clip for MV-MobileNet); part of all attacks, as the protocol recommends
CONV = {"square_10k"}
ALL_ATT = FO_STD | FO_1000 | RAND | ZO | LABEL | CONV   # "all attacks": every attack of Sec. 3.2
BUDGETS = (1, 4, 8)


def _read(path):
    if path.endswith(".final") or os.path.getsize(path) == 0:
        return None
    try:
        return pd.read_csv(path, usecols=["status", "dataset", "fold", "clip_id", "family", "cte"])
    except (ValueError, pd.errors.EmptyDataError):
        return None


def attacks(pipe: str) -> pd.DataFrame:
    parts = []
    for job in JOBS[pipe]:
        name = job if job.startswith(("attack_", "ph_")) else f"pr_attack_{job}"
        merged = os.path.join(ROOT, "results_csv", "merged", f"{name}.csv")
        files = [merged] if os.path.exists(merged) else glob.glob(os.path.join(ROOT, "results", name, "sh_*.csv"))
        parts += [d for d in (_read(f) for f in files) if d is not None]
    d = pd.concat(parts, ignore_index=True)
    d = d[(d.status == "ok") & (d.fold == 0)].drop_duplicates(["dataset", "clip_id", "family"])
    d["cte"] = pd.to_numeric(d.cte, errors="coerce").fillna(np.inf)
    return d


def x6_rows(pipe: str) -> pd.DataFrame:
    """X6 rows of a pipeline (fold 0): the main job plus its extension to more clips (`_b`), if any."""
    parts = [d for d in (merged(f"pr_dispersion_{pipe}"), merged(f"pr_dispersion_{pipe}_b"), merged(f"ph_dispersion_{pipe}"))
             if d is not None and len(d)]                       # ph_: jobs of this project from 2026-11-03 on
    x6 = pd.concat(parts, ignore_index=True)
    x6 = x6[(x6.status == "ok") & (x6.fold == 0)]
    return x6.drop_duplicates(["dataset", "clip_id", "kind", "eps_levels"])


def dispersion(pipe: str):
    x6 = x6_rows(pipe)
    x6 = x6[x6.kind == "dense"]
    g = x6[x6.eps_levels == 1].groupby(["dataset", "clip_id"]).first()
    z = ((g.clean_score - g.tau) / g.delta_sd.replace(0, np.nan)).rename("z")
    sd = x6.pivot_table(index=["dataset", "clip_id"], columns="eps_levels", values="delta_sd")
    sat = (sd[4] / sd[1]).rename("sat") if 4 in sd and 1 in sd else None
    return z, sat


def merged(name: str):
    path = os.path.join(ROOT, "results_csv", "merged", f"{name}.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    parts = [d for d in (pd.read_csv(f) for f in glob.glob(os.path.join(ROOT, "results", name, "sh_*.csv"))
                         if os.path.getsize(f)) if len(d)]
    return pd.concat(parts, ignore_index=True) if parts else None


def set_cost(wide: pd.DataFrame, fams) -> pd.Series:
    cols = [c for c in wide.columns if c in fams]
    return wide[cols].min(axis=1) if cols else pd.Series(np.nan, index=wide.index)


def pct(v):
    return "--" if v is None or not np.isfinite(v) else f"{100 * v:.0f}\\%"


def compute():
    keys, fam_rows, law_rows = {}, [], []
    rng = np.random.default_rng(0)
    pooled = {}
    for pipe in PIPES:
        try:
            d = attacks(pipe)
        except ValueError:
            continue
        z, sat = dispersion(pipe)
        for ds in ("gvb", "aigvd"):
            zd = z.loc[ds] if ds in z.index.get_level_values(0) else pd.Series(dtype=float)
            keys[f"sp.zmed.{ds}.{pipe}"] = f"{zd.median():.1f}" if len(zd) else "--"
            keys[f"sp.z3share.{ds}.{pipe}"] = pct(float((zd >= 3).mean())) if len(zd) else "--"
            if sat is not None and ds in sat.index.get_level_values(0):
                keys[f"sp.sat.{ds}.{pipe}"] = f"{np.nanmedian(sat.loc[ds]):.2f}"
            w = d[d.dataset == ds].pivot_table(index="clip_id", columns="family", values="cte", aggfunc="first")
            if w.empty:
                continue
            fo, zo = set_cost(w, FO_STD), set_cost(w, ZO)
            core = fo.notna() & w.get("square", pd.Series(np.nan, index=w.index)).notna()
            if pipe in ("clip_lp", "restrav", "flow_ts", "clip_h264", "stream"):
                core = fo.notna() & zo.notna()
            w = w[core].join(zd.rename("z"), how="left")
            sets = {"fo": set_cost(w, FO_STD), "fo1000": set_cost(w, FO_1000), "rand": set_cost(w, RAND),
                    "zo": set_cost(w, ZO), "all": set_cost(w, ALL_ATT),
                    "fones": set_cost(w, FO_STD | {"nes"}), "kib": set_cost(w, KIB), "aa": set_cost(w, AA)}
            if pipe == "codec_mv":                  # S3 alone, as on folds 1-4 (S1 and S2 run on fold 0 only)
                sets["fos3"] = set_cost(w, {f for f in FO_STD if not any(t in f for t in ("s1", "s2"))})
            kib = set_cost(w, KIB)
            for sub, sel in (("", pd.Series(True, index=w.index)), (".z3", w.z >= 3)):
                n = int(sel.sum())
                keys[f"sp.n.{ds}.{pipe}{sub}"] = str(n)
                if sub and n < 15:                                # too few clips for a stratum estimate
                    for name in ("fo", "fo1000", "rand", "zo", "all", "fones", "kib", "aa"):
                        for b in BUDGETS:
                            keys[f"sp.racc{b}.{name}.{ds}.{pipe}{sub}"] = "--"
                        keys[f"sp.raccci1.{name}.{ds}.{pipe}{sub}"] = ""
                    continue
                both = sets["fo"][sel].notna() & kib[sel].notna()           # exclusive evasions at 1/255
                if both.sum():
                    ge_ev, kb_ev = sets["fo"][sel][both] <= 1, kib[sel][both] <= 1
                    keys[f"sp.only.ge.{ds}.{pipe}{sub}"] = pct(float((ge_ev & ~kb_ev).mean()))
                    keys[f"sp.only.kib.{ds}.{pipe}{sub}"] = pct(float((kb_ev & ~ge_ev).mean()))
                # paired grad. vs all at 1/255: clips grad. leaves flagged and some attack evades (all contains grad.,
                # so no clip goes the other way); exact two-sided sign test on these discordant clips
                fo_c, all_c = sets["fo"][sel], sets["all"][sel]
                k_disc = int(((fo_c > 1) & (all_c <= 1)).sum())
                keys[f"sp.disc.{ds}.{pipe}{sub}"] = str(k_disc)
                keys[f"sp.discp.{ds}.{pipe}{sub}"] = f"{min(1.0, 2.0 ** (1 - k_disc)):.3f}" if k_disc else "1"
                if pipe in MV_PIPES and not sub:     # clips on which every proxy of the gradient evaluation ran
                    fams = [c for c in w.columns if c in FO_STD - BPDA]
                    full = w[fams].notna().all(axis=1)
                    keys[f"sp.n.fofull.{ds}.{pipe}"] = str(int(full.sum()))
                    c = set_cost(w[full], FO_STD).dropna()
                    keys[f"sp.racc1.fofull.{ds}.{pipe}"] = pct(float((c > 1).mean())) if len(c) else "--"
                for name, cost in sets.items():
                    c = cost[sel].dropna()
                    for b in BUDGETS:
                        keys[f"sp.racc{b}.{name}.{ds}.{pipe}{sub}"] = pct(float((c > b).mean())) if len(c) else "--"
                    if name in ("fo", "all") and len(c):                       # 95% bootstrap interval at 1/255
                        bt = keyed_rng("raccci1", name, ds, pipe, sub).choice((c > 1).to_numpy(float), size=(2000, len(c)),
                                                                             replace=True).mean(1)
                        lo, hi = np.quantile(bt, [0.025, 0.975])
                        keys[f"sp.raccci1.{name}.{ds}.{pipe}{sub}"] = f"[{100 * lo:.0f}, {100 * hi:.0f}]"
                for fam in w.columns:
                    if fam == "z":
                        continue
                    c = w.loc[sel, fam].dropna()
                    if len(c) >= 5:
                        keys[f"sp.asr1.{fam}.{ds}.{pipe}{sub}"] = pct(float((c <= 1).mean()))
                        fam_rows.append({"pipe": pipe, "dataset": ds, "subset": sub or "all", "family": fam, "n": len(c),
                                         "asr1": float((c <= 1).mean()), "asr4": float((c <= 4).mean())})
            pooled.setdefault(pipe, []).append(w.assign(dataset=ds))
            # z50 ladder (clips with z)
            wz = w[w.z.notna()]
            for fam in list(w.columns):
                if fam == "z" or fam in ("hsja",) or wz[fam].notna().sum() < 15:
                    continue
                g = wz[[fam, "z"]].dropna()
                zz, yy = g.z.to_numpy(), (g[fam] <= 1).to_numpy()
                z50 = probit_z50(zz, yy)
                r = keyed_rng("z50", pipe, ds, fam)
                boots = [probit_z50(zz[i], yy[i]) for i in (r.integers(0, len(g), len(g)) for _ in range(200))]
                lo, hi = np.nanpercentile(np.clip(boots, -20, 30), [2.5, 97.5])
                law_rows.append({"pipe": pipe, "dataset": ds, "family": fam, "checks": checks(fam), "n": len(g),
                                 "steered": int(fam in ZO), "z50": z50, "lo": lo, "hi": hi, "zeta": zeta(checks(fam))})
    # pooled over both datasets, z >= 3 (the figures' population)
    for pipe, parts in pooled.items():
        w = pd.concat(parts)
        w = w[w.z >= 3]
        keys[f"sp.n.pool.{pipe}.z3"] = str(len(w))
        sets = {"fo": set_cost(w, FO_STD), "fo1000": set_cost(w, FO_1000), "rand": set_cost(w, RAND),
                "zo": set_cost(w, ZO), "all": set_cost(w, ALL_ATT),
                "fones": set_cost(w, FO_STD | {"nes"}), "kib": set_cost(w, KIB), "aa": set_cost(w, AA)}
        for name, cost in sets.items():
            c = cost.dropna()
            for b in BUDGETS:
                keys[f"sp.racc{b}.{name}.pool.{pipe}.z3"] = pct(float((c > b).mean())) if len(c) else "--"
        kib = set_cost(w, KIB)
        both = sets["fo"].notna() & kib.notna()
        if both.sum():
            ge_ev, kb_ev = sets["fo"][both] <= 1, kib[both] <= 1
            keys[f"sp.only.ge.pool.{pipe}.z3"] = pct(float((ge_ev & ~kb_ev).mean()))
            keys[f"sp.only.kib.pool.{pipe}.z3"] = pct(float((kb_ev & ~ge_ev).mean()))
        for fam in w.columns:
            if fam in ("z", "dataset"):
                continue
            c = w[fam].dropna()
            if len(c) >= 5:
                keys[f"sp.asr1.{fam}.pool.{pipe}.z3"] = pct(float((c <= 1).mean()))
                keys[f"sp.asr4.{fam}.pool.{pipe}.z3"] = pct(float((c <= 4).mean()))
                keys[f"sp.nclips.{fam}.pool.{pipe}.z3"] = str(len(c))
    # X15 / X16 on z >= 3 clips of the motion-vector pipelines
    for pipe in MV_PIPES:
        try:
            z, _ = dispersion(pipe)
        except ValueError:                 # no margins yet
            continue
        a, o = merged(f"pr_accum_{pipe}"), merged(f"pr_oracle_{pipe}")
        if a is None:
            continue
        a = a[a.dataset.isin(["gvb", "aigvd"])].drop_duplicates(["dataset", "clip_id"]).join(z, on=["dataset", "clip_id"])
        if o is not None:
            o = o[o.dataset.isin(["gvb", "aigvd"])].drop_duplicates(["dataset", "clip_id"])
            a = a.merge(o[["dataset", "clip_id", "oracle_evaded", "joint_score", "joint_pred"]], on=["dataset", "clip_id"], how="left")
        for ds in ("gvb", "aigvd"):
            g = a[(a.dataset == ds) & (a.z >= 3)]
            if not len(g):
                continue
            keys[f"sp.x15n.{ds}.{pipe}"] = str(len(g))
            for arm, col in (("composed", "q_accum"), ("uncomposed", "q_noaccept"), ("dense", "q_dense")):
                keys[f"sp.x15.{arm}.{ds}.{pipe}"] = pct(float(pd.to_numeric(g[col], errors="coerce").notna().mean()))
                for b in (1,):
                    law_rows.append({"pipe": pipe, "dataset": ds, "family": f"x15_{arm}", "checks": 1000, "n": len(g),
                                     "steered": int(arm == "composed"), "z50": np.nan, "lo": np.nan, "hi": np.nan,
                                     "zeta": zeta(1000)})
            if "oracle_evaded" in g:
                keys[f"sp.x15.oracle.{ds}.{pipe}"] = pct(float(pd.to_numeric(g.oracle_evaded, errors="coerce").mean()))
                last = lambda s: json.loads(s)[-1] if isinstance(s, str) and s.startswith("[") and json.loads(s) else np.nan
                pr = (g.clean_score - g.joint_pred.map(last)) if "clean_score" in g else None
            keys[f"sp.x15.r2.{pipe}"] = f"{pd.to_numeric(a.add_r2, errors='coerce').median():.2f}"
        g = a[a.z >= 3]
        keys[f"sp.x15n.pool.{pipe}"] = str(len(g))
        for arm, col in (("composed", "q_accum"), ("uncomposed", "q_noaccept"), ("dense", "q_dense")):
            keys[f"sp.x15.{arm}.pool.{pipe}"] = pct(float(pd.to_numeric(g[col], errors="coerce").notna().mean())) if len(g) else "--"
        if "oracle_evaded" in g:
            keys[f"sp.x15.oracle.pool.{pipe}"] = pct(float((pd.to_numeric(g.oracle_evaded, errors="coerce").fillna(0) > 0).mean())) if len(g) else "--"
        if o is not None:
            last = lambda s: json.loads(s)[-1] if isinstance(s, str) and s.startswith("[") and json.loads(s) else np.nan
            oo = merged(f"pr_oracle_{pipe}")
            oo = oo[oo.dataset.isin(["gvb", "aigvd"])]
            pred = (oo.clean_score - oo.joint_pred.map(last)) / oo.margin
            real = (oo.clean_score - oo.joint_score.map(last)) / oo.margin
            keys[f"sp.x16.pred.{pipe}"] = f"{np.nanmedian(pred):.0f}"
            keys[f"sp.x16.real.{pipe}"] = f"{np.nanmedian(real):.2f}"
            keys[f"sp.x16.blocks.{pipe}"] = f"{oo.n_disjoint.median():.0f}"
    # X17 encoder footprint
    f = merged("pr_footprint")
    if f is not None:
        f = f[f.dataset.isin(["gvb", "aigvd"])]
        keys["sp.foot.clips"] = str(f.clip_id.nunique())
        keys["sp.foot.patches"] = str(f.patch.nunique())
        for cfg, g in f.groupby("config"):
            keys[f"sp.foot.changed.{cfg}"] = f"{g.n_changed.median():.0f}"
            keys[f"sp.foot.inside.{cfg}"] = f"{g.n_inside.median():.0f}"
            keys[f"sp.foot.upfrac.{cfg}"] = pct(float(((g.n_upstream + g.n_earlier_frames) > 0).mean()))
            keys[f"sp.foot.far.{cfg}"] = pct(float((g.n_far > 0).mean()))
            keys[f"sp.foot.frames.{cfg}"] = f"{g.frames_touched.median():.0f}"
    # convergence check (E6): of the clips that the other attacks leave flagged at 1/255 (Table 2's clips), how many the
    # 10,000-query Square run evades; sp.conv.left counts them all, sp.conv.n those it has run on so far
    for pipe in MV_PIPES:
        d = attacks(pipe)
        for ds in ("gvb", "aigvd"):
            w = d[d.dataset == ds].pivot_table(index="clip_id", columns="family", values="cte", aggfunc="first")
            if "square_10k" not in w:
                continue
            w = w[set_cost(w, FO_STD).notna() & w["square"].notna()]
            left = set_cost(w, ALL_ATT - CONV) > 1
            ran = left & w["square_10k"].notna()
            keys[f"sp.conv.left.{ds}.{pipe}"] = str(int(left.sum()))
            keys[f"sp.conv.n.{ds}.{pipe}"] = str(int(ran.sum()))
            keys[f"sp.conv.ev.{ds}.{pipe}"] = str(int((w.loc[ran, "square_10k"] <= 1).sum()))
    fam_df, law_df = pd.DataFrame(fam_rows), pd.DataFrame(law_rows)
    return keys, fam_df, law_df


def main() -> int:
    keys, fam, law = compute()
    fam.to_csv(os.path.join(ROOT, "results_csv", "pr_spearhead_families.csv"), index=False)
    law.to_csv(os.path.join(ROOT, "results_csv", "pr_spearhead_law.csv"), index=False)
    for pipe in PIPES:
        for ds in ("gvb", "aigvd"):
            for sub in ("", ".z3"):
                k = f"{ds}.{pipe}{sub}"
                if f"sp.n.{k}" not in keys:
                    continue
                print(f"{pipe:9s} {ds:5s} {sub or 'all':4s} n={keys[f'sp.n.{k}']:>3s} robust acc @1/255: "
                      + " ".join(f"{s}={keys.get(f'sp.racc1.{s}.{k}', '--'):>5s}" for s in ("fo", "fo1000", "rand", "zo", "all"))
                      + " | @4/255: " + " ".join(f"{s}={keys.get(f'sp.racc4.{s}.{k}', '--'):>5s}" for s in ("fo", "all")))
    print(f"RESULT exp=pr_spearhead keys={len(keys)} families={len(fam)} law={len(law)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
