"""Dose-response test of the shifted-lottery law (review R2, 2026-10-11).

PGD along w sign(g) + (1 - w) n, with g a gradient (a proxy's or the detector's own) and n ~ N(0, 1) redrawn at every
realized check (phantom.attacks.MixedDirection), lands each check on a fresh dense corner of the mixed step, so the
weight w dials the shift s of every check between the random twin (w = 0, run in the same job) and g (w = 1). Two
series, each on the first 100 attack-set clips of fold 0 at 1/255:

  mv_cnn   MV-CNN, AIGVDBench, S3Cal proxy (s = 2.0 at w = 1), w = 0.10/0.20/0.30/0.40
  flow_ts  Flow-TS, GenVidBench, its exact gradient (s = 8.9 at w = 1), w = 0.03/0.07/0.12/0.20 (outside motion vectors)

The weights keep two checks' patterns nearly uncorrelated ((2 Phi(w / (1 - w)) - 1)^2 <= 0.25), as the law assumes.

  stage 1  slope_<pipe>_mix<k>: s(w) from the sign-symmetric slope probe (pr_twin.shifts, label <proxy>_mix<k>).
  freeze   python analysis/dose.py --freeze <pipe> writes results_csv/prereg/dose_<pipe>_prediction.txt and its sha256,
           and refuses once any stage-2 shard exists. Predictions: dz50(w) = s(w) +- 0.5 at each weight, and a slope
           of dz50 on s across the four weights within 1 +- 0.5.
  stage 2  attack_<pipe>_dose: dz50(w) = z50(w) - z50(w = 0) on the clips both ran (probit fits against the margin z,
           90% paired bootstrap interval over clips).
  score    dose_keys() -> dose.<pipe>.* keys; pr_fill.py merges them.
"""
from __future__ import annotations

import glob
import hashlib
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from pr_stats import keyed_rng  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

SERIES = {   # pipe -> (benchmark, probe proxy label, attack-family suffix, weights in percent, s at w = 1 for the record)
    "mv_cnn": ("aigvd", "s3cal", "_s3cal", (10, 20, 30, 40), "S3Cal"),
    "flow_ts": ("gvb", "exact", "", (3, 7, 12, 20), "its exact gradient"),
}
TOL, SLOPE, SLOPE_TOL = 0.5, 1.0, 0.5
N_CLIPS = 200                     # attack-set clips probed and attacked (the jobs' N_CLIPS)
NAMES = {"mv_cnn": "MV-CNN", "flow_ts": "Flow-TS"}
BENCH = {"aigvd": "AIGVDBench", "gvb": "GenVidBench"}


def pred_path(pipe: str) -> str:
    return os.path.join(ROOT, "results_csv", "prereg", f"dose_{pipe}_prediction.txt")


def fmt(v, nd=1):
    if v is None or not np.isfinite(v):
        return "--"
    if abs(v) >= 14.99:                              # a bootstrap bound at the +-15 clip
        return "$\\geq$15" if v > 0 else "$\\leq-$15"
    v = round(float(v), nd) + 0.0
    return f"{v:.{nd}f}" if v >= 0 else f"$-${abs(v):.{nd}f}"


def margins(pipe: str) -> pd.DataFrame:
    """clip_id -> (z, delta_sd) on the series' benchmark: the main margins (pr_dispersion_<pipe>, clips 0-99) plus
    dispersion_<pipe>_dose (clips 100-199, kept out of the main analyses), dense +-1-level draws as in pr_twin.zt."""
    import pr_twin as ct
    from pr_spearhead import merged
    ds = SERIES[pipe][0]
    z = ct.zt(pipe)
    z = z.xs(ds) if ds in z.index.get_level_values(0) else z.iloc[:0].droplevel(0)
    ext = merged(f"dispersion_{pipe}_dose")
    if ext is not None and len(ext):
        e = ext[(ext.status == "ok") & (ext.fold == 0) & (ext.dataset == ds) & (ext.kind == "dense") & (ext.eps_levels == 1)]
        e = e.drop_duplicates("clip_id").set_index("clip_id")
        ez = pd.DataFrame({"z": (e.clean_score - e.tau) / e.delta_sd.replace(0, np.nan), "delta_sd": e.delta_sd})
        z = pd.concat([z, ez[~ez.index.isin(z.index)]])
    return z


def probe_shifts(pipe: str) -> dict:
    """w (percent) -> {s, n, src}: the median over clips of the probe's standardized descent advantage at one gray
    level (pr_twin.shifts, here on every clip with a margin)."""
    from pr_spearhead import merged
    ds, proxy, _, weights, _ = SERIES[pipe]
    z = margins(pipe)
    out = {}
    for k in weights:
        name = f"slope_{pipe}_mix{k}"
        d = merged(name)
        if d is None or not len(d) or "descent_adv" not in d:
            continue
        d = d[(d.t_levels == 1) & (d.fold == 0) & (d.dataset == ds) & (d.proxy == f"{proxy}_mix{k}")]
        d = d.drop_duplicates("clip_id").join(z[["delta_sd"]], on="clip_id").dropna(subset=["delta_sd"])
        if len(d):
            out[k] = {"s": float((-d.descent_adv / d.delta_sd).median()), "n": len(d), "src": name}
    return out


def freeze(pipe: str) -> int:
    ds, proxy, suffix, weights, gname = SERIES[pipe]
    if glob.glob(os.path.join(ROOT, "results", f"attack_{pipe}_dose", "sh_*.csv")):
        print(f"REFUSED: attack_{pipe}_dose already has shards; a prediction frozen now would not be pre-specified")
        return 1
    if os.path.exists(pred_path(pipe)):
        print(f"REFUSED: {pred_path(pipe)} exists (frozen earlier)")
        return 1
    sh = probe_shifts(pipe)
    short = [k for k in weights if k not in sh or sh[k]["n"] < 50]
    if short:
        print(f"REFUSED: shift probes missing or under 50 clips for w = {short}")
        return 1
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    lines = [
        f"PRE-SPECIFIED PREDICTION: dose-response test of the shifted-lottery law on {NAMES[pipe]} (review R2)",
        f"Frozen {stamp}, after the shift probes (stage 1) and before any run of attack_{pipe}_dose (stage 2).",
        "",
        f"Direction: w sign(g) + (1 - w) n, g {gname}, n ~ N(0, 1) redrawn at every realized check and held between",
        "checks, so every check lands on a fresh dense corner of the mixed step (phantom.attacks.MixedDirection).",
        "Attack: PGD as in the paper (100 sign steps of eps/4, a realized check every 10 steps, n = 10 checks), budget 1/255.",
        f"Clips: {NAMES[pipe]}, {BENCH[ds]}, fold 0, the first {N_CLIPS} attack-set clips (margins of clips 100-{N_CLIPS - 1}"
        f" from dispersion_{pipe}_dose).",
        "Twin: the same attack at w = 0 (pgd_mix0" + suffix + "), on the same clips.",
        "Observable: dz50(w) = z50(w) - z50(w = 0), probit fits of evasion at 1/255 against the margin z (analysis/dose.py).",
        "",
        "Shift s(w): median over clips of the sign-symmetric slope probe at one gray level (analysis/pr_twin.shifts).",
        "PREDICTED dz50(w) = s(w) (shifted-lottery law, no free parameter):",
    ]
    for k in weights:
        r = sh[k]
        lines.append(f"  w = {k / 100:.2f}   s = {r['s']:+.2f}   (probe clips {r['n']}, source {r['src']})   "
                     f"predicted dz50 = {r['s']:+.2f}")
    lines += [
        f"Tolerance: +-{TOL} in dz50. A prediction holds if the observed dz50 lies within it.",
        f"Slope: the least-squares slope of observed dz50 on s across the four weights is predicted to be {SLOPE:.1f}, and",
        f"holds if it lies within +-{SLOPE_TOL}.",
    ]
    os.makedirs(os.path.dirname(pred_path(pipe)), exist_ok=True)
    with open(pred_path(pipe), "w") as f:
        f.write("\n".join(lines) + "\n")
    digest = hashlib.sha256(open(pred_path(pipe), "rb").read()).hexdigest()
    with open(pred_path(pipe).replace(".txt", ".sha256"), "w") as f:
        f.write(f"{digest}  {os.path.relpath(pred_path(pipe), ROOT)}\n{stamp}\n")
    print(open(pred_path(pipe)).read())
    print("sha256", digest)
    return 0


def frozen_predictions(pipe: str) -> dict:
    """w (percent) -> predicted dz50, read back from the frozen file (the scoring never recomputes them)."""
    if not os.path.exists(pred_path(pipe)):
        return {}
    out = {}
    for line in open(pred_path(pipe)):
        m = re.match(r"\s*w = (\d\.\d\d)\s+s = ([+-]\d+\.\d+).*predicted dz50 = ([+-]\d+\.\d+)", line)
        if m:
            out[round(100 * float(m.group(1)))] = float(m.group(3))
    return out


def frozen_clips(pipe: str):
    """The first N attack-set clips the frozen file names (the MV-CNN file of 2026-10-11 says 100, a template left over
    from the 100-clip design although its probes and attack used 200: scored as written, all 200 reported apart)."""
    import json
    if not os.path.exists(pred_path(pipe)):
        return None
    m = re.search(r"the first (\d+) attack-set clips", open(pred_path(pipe)).read())
    if not m:
        return None
    ds = SERIES[pipe][0]
    with open(os.path.join(ROOT, "results", f"pr_readouts_{pipe}", "sh_0000.json")) as f:
        doc = json.load(f)
    return set(doc["datasets"][ds]["folds"]["0"]["attack_set"][:int(m.group(1))])


def observed(pipe: str, n_boot: int = 300, clips=None) -> dict:
    """w (percent) -> (dz50, lo, hi, clips, saturated) against the w = 0 twin of the same job, on `clips` (all if
    None)."""
    from pr_law import probit_z50
    ds, _, suffix, weights, _ = SERIES[pipe]
    job = f"attack_{pipe}_dose"
    mf = os.path.join(ROOT, "results_csv", "merged", f"{job}.csv")
    files = [mf] if os.path.exists(mf) else glob.glob(os.path.join(ROOT, "results", job, "sh_*.csv"))
    parts = [pd.read_csv(f) for f in files if os.path.getsize(f)]
    if not parts:
        return {}
    d = pd.concat(parts, ignore_index=True)
    d = d[(d.status == "ok") & (d.fold == 0) & (d.dataset == ds)].drop_duplicates(["clip_id", "family"])
    d["cte"] = pd.to_numeric(d.cte, errors="coerce").fillna(np.inf)
    if clips is not None:
        d = d[d.clip_id.isin(clips)]
    w = d.pivot_table(index="clip_id", columns="family", values="cte", aggfunc="first")
    z = margins(pipe).z
    twin = f"pgd_mix0{suffix}"
    rng = np.random.default_rng(0)
    out = {}
    for k in weights:
        fam = f"pgd_mix{k}{suffix}"
        if fam not in w or twin not in w:
            continue
        pair = w[[fam, twin]].dropna().join(z, how="inner").dropna(subset=["z"])
        if len(pair) < 15:
            continue
        zc = pair.z.to_numpy()
        y1, y0 = (pair[fam] <= 1).to_numpy(), (pair[twin] <= 1).to_numpy()
        dz = probit_z50(zc, y1) - probit_z50(zc, y0)
        boots, r = [], keyed_rng("dose", pipe, ds, fam)
        for _ in range(n_boot):
            i = r.integers(0, len(pair), len(pair))
            boots.append(probit_z50(zc[i], y1[i]) - probit_z50(zc[i], y0[i]))
        lo, hi = np.nanpercentile(np.clip(boots, -15, 15), [5, 95])
        sat = not (0.05 <= y1.mean() <= 0.95 and 0.05 <= y0.mean() <= 0.95)
        out[k] = (dz, lo, hi, len(pair), sat)
    return out


def odd_lower_bounds(pipe: str) -> list:
    """Lower 90% bootstrap bound of each blended direction's s_odd, by the odds test's rule (analysis/step2.py: own seed
    per test, 20,000 resamples), which places the series on either side of its threshold for a direction that compounds."""
    import step2
    from pr_spearhead import merged
    ds, proxy, _, weights, _ = SERIES[pipe]
    z, out = margins(pipe), []
    for k in weights:
        try:
            d = merged(f"slope_{pipe}_mix{k}")
        except (ValueError, FileNotFoundError):
            continue
        d = d[(d.t_levels == 1) & (d.fold == 0) & (d.dataset == ds)].drop_duplicates("clip_id")
        d = d.join(z[["delta_sd"]], on="clip_id").dropna(subset=["delta_sd"])
        odd = ((d.d_grad_neg - d.d_grad) / 2 / d.delta_sd).dropna().to_numpy()
        if len(odd) < 10:
            continue
        r = np.random.default_rng(step2.test_seed(pipe, ds, f"{proxy}_mix{k}"))
        out.append(float(np.quantile(np.median(odd[r.integers(0, len(odd), size=(20000, len(odd)))], axis=1), 0.05)))
    return out


def dose_keys() -> dict:
    keys, held_all = {}, []
    for pipe in SERIES:
        pred = frozen_predictions(pipe)
        if not pred:
            continue
        p = f"dose.{pipe}"
        for k, v in pred.items():
            keys[f"{p}.w{k}.pred"] = fmt(v)
        keys[f"{p}.frozen"] = open(pred_path(pipe).replace(".txt", ".sha256")).read().split()[2][:10]
        keys[f"{p}.s.lo"], keys[f"{p}.s.hi"] = fmt(min(pred.values())), fmt(max(pred.values()))
        allobs = observed(pipe)                            # secondary: every clip with a margin
        for k, (dz, lo, hi, n, sat) in allobs.items():
            keys[f"{p}.all.w{k}.obs"] = "n.i." if sat else fmt(dz)
            keys[f"{p}.all.w{k}.lo"], keys[f"{p}.all.w{k}.hi"], keys[f"{p}.all.w{k}.clips"] = fmt(lo), fmt(hi), str(n)
        ok_all = [abs(v[0] - pred[k]) <= TOL for k, v in allobs.items() if k in pred and not v[4] and np.isfinite(v[0])]
        if ok_all:
            keys[f"{p}.all.npass"], keys[f"{p}.all.n"] = str(sum(ok_all)), str(len(ok_all))
        obs = observed(pipe, clips=frozen_clips(pipe))    # primary: the clips the frozen file names
        held, null, xs, ys = [], [], [], []
        for k, (dz, lo, hi, n, sat) in obs.items():
            if k not in pred or sat or not np.isfinite(dz):
                keys[f"{p}.w{k}.obs"] = "n.i." if sat else "--"
                continue
            ok = abs(dz - pred[k]) <= TOL
            held.append(ok); null.append(abs(dz) <= TOL); xs.append(pred[k]); ys.append(dz)
            keys.update({f"{p}.w{k}.obs": fmt(dz), f"{p}.w{k}.lo": fmt(lo), f"{p}.w{k}.hi": fmt(hi),
                         f"{p}.w{k}.held": "held" if ok else "missed", f"{p}.w{k}.clips": str(n)})
        if held:
            keys[f"{p}.npass"], keys[f"{p}.n"] = str(sum(held)), str(len(held))
            keys[f"{p}.null.npass"] = str(sum(null))         # the null 'no reach beyond the twin' with the same band
            keys[f"{p}.mae"] = f"{np.mean(np.abs(np.array(ys) - np.array(xs))):.2f}"
            held_all += held
        if len(xs) >= 3:
            slope = float(np.polyfit(xs, ys, 1)[0])
            keys[f"{p}.slope"] = f"{slope:.2f}"
            keys[f"{p}.slope.held"] = "held" if abs(slope - SLOPE) <= SLOPE_TOL else "missed"
        lows = odd_lower_bounds(pipe)
        if lows:
            keys[f"{p}.oddlo.min"], keys[f"{p}.oddlo.max"] = fmt(min(lows), 2), fmt(max(lows), 2)
    if held_all:
        keys["dose.npass"], keys["dose.n"] = str(sum(held_all)), str(len(held_all))
    return keys


if __name__ == "__main__":
    if "--freeze" in sys.argv:
        sys.exit(freeze(sys.argv[sys.argv.index("--freeze") + 1]))
    for key, val in sorted(dose_keys().items()):
        print(key, val)
