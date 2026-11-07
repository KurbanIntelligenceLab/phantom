"""Are a gradient attack's realized checks distinct clips? (review R2-W3, 2026-10-11)

Reads the per-check sidecars results/checklog_<pipe>/sh_*.csv.checks.jsonl written by experiments/pr_attack.py under
CHECK_LOG=1 (one line per clip and family: the sha1 of every realized clip the attack scored, with its score; budget
1/255 only). Identical realized clips have identical scores, so repeated hashes are repeated checks that cannot evade if
the first did not. For clips the attack did not evade (every check ran), the number of distinct realized clips is the
effective number of independent checks, and .lag1 (the lag-1 autocorrelation of the within-clip check scores, -1/9
for independent draws) tests that distinct checks also carry independent noise. The law with that number in place of the nominal one predicts a reach
beyond the twin of s + [zeta(u) - zeta(n)] - [zeta(u_twin) - zeta(n_twin)] (pr_law.zeta), with n the nominal and u the
distinct checks; .offset is that correction averaged over clips, against the random twin pgd_rand of the same detector. Keys chk.*; pr_fill.py merges them.

    python analysis/check_distinct.py
"""
from __future__ import annotations

import glob
import json
import os

import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ROOT = os.path.abspath(os.path.join(HERE, ".."))


def check_distinct_keys() -> dict:
    from pr_law import zeta
    keys, recs = {}, {}
    for pipe in ("stream_mv", "mv_cnn", "codec_mv"):
        for f in glob.glob(os.path.join(ROOT, "results", f"checklog_{pipe}", "sh_*.csv.checks.jsonl")):
            for line in open(f):
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                checks = r.get("checks") or []
                if not checks:
                    continue
                key = (pipe, r["family"], r["dataset"], r["clip_id"])
                evaded = any(s < r["tau"] for _, s in checks)
                recs[key] = (len(checks), len({h for h, _ in checks}), evaded,
                             [sc for _, sc in checks])                  # a rerun overwrites (same seed)
    by, series = {}, {}
    for (pipe, fam, ds, cid), (n, u, ev, sc) in recs.items():
        by.setdefault((pipe, fam), []).append((n, u, ev))
        if not ev and len(sc) == 10 and np.all(np.isfinite(sc)):
            series.setdefault((pipe, fam), []).append(sc)
    for (pipe, fam), L in series.items():          # are successive checks' scores independent? lag-1 autocorrelation of
        r = np.array(L) - np.mean(L, axis=1, keepdims=True)   # within-clip residuals; independent draws give -1/9
        keys[f"chk.{pipe}.{fam}.lag1"] = f"{float((r[:, :-1] * r[:, 1:]).sum() / (r ** 2).sum()):.2f}".replace("-", "$-$")
    reach = {}
    for (pipe, fam), v in sorted(by.items()):
        full = [(n, u) for n, u, ev in v if not ev]          # every check ran
        k = f"chk.{pipe}.{fam}"
        keys[k + ".clips"] = str(len(v))
        if full:
            keys[k + ".checks"] = f"{np.mean([n for n, _ in full]):.1f}"
            keys[k + ".distinct"] = f"{np.mean([u for _, u in full]):.1f}"
            keys[k + ".alldistinct"] = f"{100 * np.mean([u == n for n, u in full]):.0f}\\%"
            # reach lost to repeated checks: zeta of the distinct checks against zeta of the nominal ones
            reach[(pipe, fam)] = float(np.mean([zeta(u) - zeta(n) for n, u in full]))
    pgd = [float(keys[k]) for k in keys if k.endswith(".distinct") and ".pgd_" in k and ".pgd_rand." not in k]
    lag = [float(keys[k].replace("$-$", "-")) for k in keys if k.endswith(".lag1")]
    if pgd:
        keys["chk.pgd.distinct.min"] = f"{min(pgd):.1f}"
    if lag:
        keys["chk.lag1.lo"], keys["chk.lag1.hi"] = (f"{min(lag):.2f}".replace("-", "$-$"), f"{max(lag):.2f}".replace("-", "$-$"))
    apgd = [k for k in keys if k.endswith(".distinct") and ".apgd_" in k]
    if apgd:
        keys["chk.apgd.distinct.min"] = f"{min(float(keys[k]) for k in apgd):.1f}"
    for (pipe, fam), r in reach.items():
        if fam != "pgd_rand" and (pipe, "pgd_rand") in reach:          # relative to the twin's own (zero) loss
            keys[f"chk.{pipe}.{fam}.offset"] = f"{r - reach[(pipe, 'pgd_rand')]:+.2f}".replace("-", "$-$")
    return keys


if __name__ == "__main__":
    for key, val in sorted(check_distinct_keys().items()):
        print(key, val)
