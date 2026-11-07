"""Protocol step 2 with explicit decision rules (Sec. 6; review R2, 2026-10-11).

For every detector, benchmark and proxy with a shift probe (fold 0, one gray level):
  direction test: the 90% bootstrap interval of the median direction s_odd = (s(d) - s(-d)) / 2 lies above zero;
  reach test:     the law's reach zeta_50 + s exceeds the margin z of at least 95% of the flagged clips.
A direction whose interval lies above STRONG noise units compounds over iterated steps (the control detectors), so the
single-step law does not bound it and the gradient evaluation is trusted; below that the attack is a shifted lottery
and is trusted only where the reach test holds. Keys step2.<ds>.<pipe>.<proxy>.* and summaries step2.*;
pr_fill.py merges them.

    python analysis/step2.py
"""
from __future__ import annotations

import glob
import os
import sys
from statistics import NormalDist

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pr_twin as ct                      # noqa: E402  probe loaders (zt, merged, SKIP_SLOPE)
from pr_spearhead import dispersion       # noqa: E402  per-clip margins z

ZETA50 = -NormalDist().inv_cdf(1 - 2 ** (-1 / 50))      # APGD's 50 checks, the standard evaluation's most thorough
REACH_SHARE = 0.95
STRONG = 1.0                               # noise units: a step moves the score coherently by more than its noise


def fmt(v, nd=2):
    return "--" if v is None or not np.isfinite(v) else f"{v:.{nd}f}".replace("-", "$-$")


def probe_rows(pipe: str) -> dict:
    """(dataset, proxy) -> per-clip DataFrame of the probe with the most clips (as pr_twin.shifts picks it)."""
    z = ct.zt(pipe)
    best = {}
    paths = (glob.glob(os.path.join(ct.ROOT, "results", f"pr_slope_{pipe}_*")) + [os.path.join(ct.ROOT, "results", f"pr_slope_{pipe}")]
             + glob.glob(os.path.join(ct.ROOT, "results", f"slope_{pipe}_*"))
             + glob.glob(os.path.join(ct.ROOT, "results", f"ph_slope_{pipe}_*")))
    for path in paths:
        name = os.path.basename(path)
        if name in ct.SKIP_SLOPE or not os.path.isdir(path):
            continue
        if any(o != pipe and o.startswith(pipe + "_") and (name.startswith(f"pr_slope_{o}") or name.startswith(f"slope_{o}") or name.startswith(f"ph_slope_{o}"))
               for o in ct.MV_PIPES + ct.CONTROLS):
            continue
        d = ct.merged(name)
        if d is None or not len(d) or "descent_adv" not in d:
            continue
        d = d[(d.t_levels == 1) & (d.fold == 0)].drop_duplicates(["dataset", "clip_id", "proxy"])
        d = d.join(z, on=["dataset", "clip_id"]).dropna(subset=["delta_sd"])
        for (ds, pr), g in d.groupby(["dataset", "proxy"]):
            if "_mix" in str(pr):                      # dose-response probes are not proxies of the protocol
                continue
            has_neg = "d_grad_neg" in g and g.d_grad_neg.notna().any()
            key = (ds, pr)
            # prefer probes with the negated step, then more clips
            rank = (int(has_neg), len(g))
            if key not in best or rank > best[key][0]:
                best[key] = (rank, g)
    return {k: v[1] for k, v in best.items()}


def kept_only() -> dict:
    """(pipe, dataset) -> share of flagged clips at 1/255 that the searches keeping their gains evade and the standard
    gradient evaluation does not (Table 2's 'only kept'), with Table 2's families and core rule."""
    from pr_spearhead import FO_STD, KIB, PIPES, attacks, set_cost
    out = {}
    for pipe in PIPES:
        try:
            d = attacks(pipe)
        except (ValueError, FileNotFoundError):
            continue
        for ds in ("gvb", "aigvd"):
            w = d[d.dataset == ds].pivot_table(index="clip_id", columns="family", values="cte", aggfunc="first")
            if w.empty:
                continue
            fo, kb = set_cost(w, FO_STD), set_cost(w, KIB)
            both = fo.notna() & kb.notna()
            if both.sum():
                out[(pipe, ds)] = float(((kb[both] <= 1) & ~(fo[both] <= 1)).mean())
    return out


def grad_short() -> dict:
    """(pipe, dataset) -> share of flagged clips that the standard gradient evaluation leaves flagged at 1/255 and some
    attack evades, with Table 2's families and core rule (Table 2's grad. column minus its all column)."""
    from pr_spearhead import FO_STD, FO_1000, KIB, PIPES, RAND, ZO, attacks, set_cost
    controls = ("clip_lp", "restrav", "flow_ts", "clip_h264", "stream")
    out = {}
    for pipe in PIPES:
        try:
            d = attacks(pipe)
        except (ValueError, FileNotFoundError):
            continue
        for ds in ("gvb", "aigvd"):
            w = d[d.dataset == ds].pivot_table(index="clip_id", columns="family", values="cte", aggfunc="first")
            if w.empty:
                continue
            fo = set_cost(w, FO_STD)
            core = fo.notna() & (set_cost(w, ZO).notna() if pipe in controls
                                 else w.get("square", pd.Series(np.nan, index=w.index)).notna())
            fo, al = fo[core], set_cost(w[core], FO_STD | FO_1000 | RAND | ZO | {"hsja"})
            out[(pipe, ds)] = float(((fo > 1) & (al <= 1)).mean())
    return out


def test_seed(*parts) -> int:
    import hashlib
    return int(hashlib.sha1(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def proxy_tests(pipe: str, rng=None, n_boot: int = 20000) -> dict:
    """(dataset, proxy) -> the direction and reach tests of one detector's proxies (fold 0, one gray level). Each
    bootstrap has its own seed and 20,000 resamples, so a verdict near the threshold does not depend on Monte Carlo
    noise or on which detectors were tested before (2026-10-12; `rng` is unused)."""
    rows = probe_rows(pipe)
    zz, _ = dispersion(pipe)
    out = {}
    for (ds, pr), g in rows.items():
        s = float((-g.descent_adv / g.delta_sd).median())
        zd = zz.loc[ds].dropna() if ds in zz.index.get_level_values(0) else pd.Series(dtype=float)
        share = float((zd > ZETA50 + s).mean()) if len(zd) else np.nan
        rec = {"s": s, "reach": ZETA50 + s, "out": share, "clips": len(zd),
               "reach_ok": bool(np.isfinite(share) and share <= 1 - REACH_SHARE),
               "dir_ok": None, "strong": False, "odd": np.nan, "lo": np.nan, "hi": np.nan, "n": 0}
        if "d_grad_neg" in g and g.d_grad_neg.notna().any():
            odd = ((g.d_grad_neg - g.d_grad) / 2 / g.delta_sd).dropna().to_numpy()
            r = np.random.default_rng(test_seed(pipe, ds, pr))
            bt = np.median(odd[r.integers(0, len(odd), size=(n_boot, len(odd)))], axis=1)
            lo, hi = np.quantile(bt, [0.05, 0.95])
            rec.update(odd=float(np.median(odd)), lo=float(lo), hi=float(hi), n=len(odd), dir_ok=bool(lo > 0),
                       strong=bool(lo > STRONG))
        out[(ds, pr)] = rec
    return out


def verdicts(tests: dict) -> dict:
    """dataset -> True (trust) if any proxy with a complete test has a strong direction or passes the reach test."""
    v = {}
    for (ds, _), r in tests.items():
        if r["dir_ok"] is not None or r["reach_ok"]:
            v[ds] = v.get(ds, False) or bool(r["strong"] or r["reach_ok"])
    return v


def step2_keys(n_boot: int = 20000) -> dict:
    keys, rng = {}, np.random.default_rng(0)
    ctl_lo, mv_odd, reach_out, trusted_mv = [], [], [], 0
    verdict = {}                                   # (pipe, dataset) -> trusted by any proxy (None: no complete probe)
    cand = {}                                      # (pipe, dataset) -> [(rank, proxy, keys)] for the per-pair table
    for pipe in ct.MV_PIPES + ct.CONTROLS:
        try:
            tests = proxy_tests(pipe, rng, n_boot)
        except (ValueError, FileNotFoundError, KeyError):
            continue
        for ds, v in verdicts(tests).items():
            verdict[(pipe, ds)] = v
        for (ds, pr), r in tests.items():
            k = f"step2.{ds}.{pipe}.{pr}"
            s, out, lo = r["s"], r["out"], r["lo"]
            keys[k + ".reach"], keys[k + ".out"] = fmt(r["reach"], 1), (f"{100 * out:.0f}\\%" if np.isfinite(out) else "--")
            dir_ok, strong, reach_ok = r["dir_ok"], r["strong"], r["reach_ok"]
            if dir_ok is not None:
                keys[k + ".odd"], keys[k + ".odd_lo"], keys[k + ".odd_hi"] = fmt(r["odd"]), fmt(lo), fmt(r["hi"])
                keys[k + ".n"] = str(r["n"])
            keys[k + ".dir"] = {True: "yes", False: "no", None: "--"}[dir_ok]
            keys[k + ".strong"] = "yes" if strong else ("no" if dir_ok is not None else "--")
            keys[k + ".trust"] = "yes" if (strong or reach_ok) else "no"
            if dir_ok is not None or reach_ok:
                rank = (int(strong), int(reach_ok), lo if dir_ok is not None else -np.inf, s)
                cand.setdefault((pipe, ds), []).append((rank, pr, k))
            if pipe in ct.CONTROLS and dir_ok is not None and strong:
                ctl_lo.append(lo)                     # the controls whose direction passes: the threshold's upper end
            if pipe in ct.MV_PIPES:
                if dir_ok is not None:
                    mv_odd.append((r["odd"], lo, r["hi"], f"{pipe}.{ds}.{pr}"))
                if np.isfinite(out):
                    reach_out.append(out)
                trusted_mv += int(strong or reach_ok)
    if ctl_lo:
        keys["step2.ctl.oddlo.min"] = fmt(min(ctl_lo), 2)
    if mv_odd:
        top = max(mv_odd)
        keys["step2.mv.odd.max"], keys["step2.mv.odd.max.lo"], keys["step2.mv.odd.max.hi"] = fmt(top[0]), fmt(top[1]), fmt(top[2])
    if reach_out:
        keys["step2.mv.out.min"] = f"{100 * min(reach_out):.0f}\\%"
    keys["step2.mv.trusted"] = str(trusted_mv)
    # the odds test against Table 2: flagged exactly when the searches find evasions the gradient evaluation misses
    kept = kept_only()
    names = {"exact": "gradient", "bpda_identity": "identity", "s3": "S3", "s3cal": "S3Cal", "flow": "RAFT",
             "sflow": "RAFT", "sbm": "block match.", "sscore": "surrogate", "s1": "S1", "s2": "S2"}
    for (pipe, ds), lst in cand.items():                 # the deciding proxy: a trusted one, else the strongest direction
        _, pr, k = max(lst, key=lambda t: t[0])
        o = f"odds.{ds}.{pipe}"
        keys[o + ".proxy"] = names.get(pr, pr)
        for f in ("odd", "odd_lo", "odd_hi", "reach", "out"):
            keys[o + "." + f] = keys.get(f"{k}.{f}", "--")
        keys[o + ".verdict"] = "trust" if verdict[(pipe, ds)] else "flag"
        keys[o + ".kept"] = f"{100 * kept[(pipe, ds)]:.0f}\\%" if (pipe, ds) in kept else "--"
    pairs = [(pd_, v, kept[pd_]) for pd_, v in verdict.items() if pd_ in kept]
    if pairs:
        truth = lambda share: share > 0
        agree = sum(int((not v) == truth(sh)) for _, v, sh in pairs)
        flagged = [sh for _, v, sh in pairs if not v and truth(sh)]      # flagged and the searches beat it
        trusted = [sh for _, v, sh in pairs if v]
        keys["odds.n"], keys["odds.agree"] = str(len(pairs)), str(agree)
        # two baselines for the same 18 pairs (review 2026-10-27): agreement read literally, as "flag exactly where the
        # gradient evaluation leaves a clip that some attack evades", and the trivial rule "flag every pipeline whose
        # gradient comes from a non-identity proxy" (the motion-vector detectors) scored like the test
        short = grad_short()
        keys["odds.agree.literal"] = str(sum(int((not v) == (short.get(p, 0) > 0)) for p, v, _ in pairs))
        keys["odds.trivial.agree"] = str(sum(int((p[0] in ct.MV_PIPES) == truth(sh)) for p, _, sh in pairs))
        # the two ways to disagree: a miss trusts an evaluation the searches then beat (the costly error), a false
        # alarm flags one they could not beat (it only costs running the searches)
        keys["odds.miss"] = str(sum(int(v and truth(sh)) for _, v, sh in pairs))
        keys["odds.falsealarm"] = str(sum(int((not v) and not truth(sh)) for _, v, sh in pairs))
        fa = [f"{p}.{ds}" for (p, ds), v, sh in pairs if (not v) and not truth(sh)]
        if fa:
            keys["odds.falsealarm.which"] = ", ".join(fa)
        keys["odds.flagged"] = str(sum(int(not v) for _, v, _ in pairs))
        keys["odds.beaten"] = str(sum(int(truth(sh)) for _, _, sh in pairs))     # pairs the searches beat
        keys["odds.trusted"] = str(len(trusted))
        if flagged:
            keys["odds.kept.flagged.lo"], keys["odds.kept.flagged.hi"] = f"{100 * min(flagged):.0f}\\%", f"{100 * max(flagged):.0f}\\%"
        if trusted:
            keys["odds.kept.trusted.max"] = f"{100 * max(trusted):.0f}\\%"
        keys["odds.detectors"] = str(len({p for (p, _), _, _ in pairs}))
    keys["step2.zeta50"] = f"{ZETA50:.2f}"
    held = heldout_keys(n_boot)
    keys.update(held)
    # tallies over the 18 pairs plus the held-out pairs, which the baseline rule flags (its proxy is not the identity)
    extra = [(held[f"odds.{ds}.jpeg_dct.verdict"] == "trust", held[f"odds.{ds}.jpeg_dct.kept"] != "0\\%")
             for ds in ("gvb", "aigvd") if f"odds.{ds}.jpeg_dct.kept" in held]
    if pairs and extra:
        keys["odds.all.n"] = str(len(pairs) + len(extra))
        keys["odds.all.agree"] = str(int(keys["odds.agree"]) + sum(int((not t) == beaten) for t, beaten in extra))
        keys["odds.all.trivial.agree"] = str(int(keys["odds.trivial.agree"]) + sum(int(beaten) for _, beaten in extra))
    return keys


def heldout_keys(n_boot: int = 20000, pipe: str = "jpeg_dct") -> dict:
    """The held-out pipeline (USENIX/S&P plan E4, 2026-11-03): a JPEG/DCT-domain detector attacked through a differentiable
    JPEG, where the test and the simple rule ("flag every non-identity proxy") should disagree. Same tests and keys as the
    18 pairs (odds.<ds>.<pipe>.*), kept out of their tallies. Empty until its probes and attacks have landed."""
    keys = {}
    try:
        tests = proxy_tests(pipe, None, n_boot)
    except (ValueError, FileNotFoundError, KeyError):
        return keys
    for ds, v in verdicts(tests).items():
        rec = max((r for (d, _), r in tests.items() if d == ds), key=lambda r: (int(r["strong"]), r["lo"]))
        o = f"odds.{ds}.{pipe}"
        keys[o + ".verdict"] = "trust" if v else "flag"
        nd = 0 if abs(rec["odd"]) >= 100 else 2          # its directions are hundreds of noise units
        keys[o + ".odd"], keys[o + ".odd_lo"], keys[o + ".odd_hi"] = fmt(rec["odd"], nd), fmt(rec["lo"], nd), fmt(rec["hi"], nd)
        keys[o + ".n"] = str(rec["n"])
    try:
        from pr_spearhead import FO_STD, KIB, attacks, set_cost
        d = attacks(pipe)
        for ds in ("gvb", "aigvd"):
            w = d[d.dataset == ds].pivot_table(index="clip_id", columns="family", values="cte", aggfunc="first")
            fo, kb = set_cost(w, FO_STD), set_cost(w, KIB)
            both = fo.notna() & kb.notna()
            if both.sum():
                keys[f"odds.{ds}.{pipe}.kept"] = f"{100 * float(((kb[both] <= 1) & ~(fo[both] <= 1)).mean()):.0f}\\%"
                # robust accuracy at 1/255 under the gradient evaluation and under the searches alone
                keys[f"heldout.racc1.fo.{ds}"] = f"{100 * float((fo[both] > 1).mean()):.0f}\\%"
                keys[f"heldout.racc1.kib.{ds}"] = f"{100 * float((kb[both] > 1).mean()):.0f}\\%"
                keys[f"heldout.n.{ds}"] = str(int(both.sum()))
    except (ValueError, FileNotFoundError, KeyError):
        pass
    try:                                                  # clean five-fold AUC of its readout
        import json
        r = json.load(open(os.path.join(os.path.dirname(HERE), "results", f"ph_readouts_{pipe}", "sh_0000.json")))
        for ds, v in r["datasets"].items():
            keys[f"heldout.auc.{ds}"] = f"{v['auc_mean']:.2f}"
    except (OSError, KeyError, ValueError):
        pass
    return keys


if __name__ == "__main__":
    k = step2_keys()
    for key in sorted(k):
        if key.endswith((".trust", ".strong")) or key.startswith(("step2.mv", "step2.ctl", "odds.")) or key == "step2.zeta50":
            print(key, k[key])
