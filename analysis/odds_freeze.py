"""Freeze the odds test's verdict for a detector before any attack on it runs (pre-specified validation, 2026-10-11).

    python analysis/odds_freeze.py mv_mobile      # after pr_dispersion_<pipe> and the slope_<pipe>_* probes
    python analysis/odds_freeze.py mv_mobile --score

The verdict per benchmark is step2's rule (trust if any proxy has a strong direction, else if its reach covers the
flagged clips; flag otherwise). Freezing writes results_csv/prereg/odds_<pipe>.txt and its sha256, and refuses once any
attack shard of the detector exists. --score compares the frozen verdicts with Table 2's outcome (step2.kept_only):
flag holds if the searches that keep their gains evade clips the standard gradient evaluation leaves flagged, trust
holds if they evade none. Keys odds.pre.<pipe>.*; pr_fill.py merges them.
"""
from __future__ import annotations

import glob
import hashlib
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

NAMES = {"s3": "S3", "s3cal": "S3Cal", "flow": "RAFT", "sflow": "RAFT", "sbm": "block matching", "sscore": "surrogate"}


def path(pipe: str) -> str:
    return os.path.join(ROOT, "results_csv", "prereg", f"odds_{pipe}.txt")


def attack_shards(pipe: str) -> list:
    pats = (f"attack_{pipe}*", f"ph_attack_{pipe}*", f"pr_attack_{pipe}*")     # every naming of its attack jobs
    return [f for p in pats for f in glob.glob(os.path.join(ROOT, "results", p, "sh_*.csv")) if os.path.getsize(f)]


def freeze(pipe: str) -> int:
    import step2
    if attack_shards(pipe):
        print(f"REFUSED: attack shards of {pipe} exist; a verdict frozen now would not be pre-specified")
        return 1
    if os.path.exists(path(pipe)):
        print(f"REFUSED: {path(pipe)} exists (frozen earlier)")
        return 1
    tests = step2.proxy_tests(pipe, np.random.default_rng(0))
    verdict = step2.verdicts(tests)
    if not verdict:
        print(f"REFUSED: no complete probe for {pipe}")
        return 1
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    lines = [f"PRE-SPECIFIED PREDICTION: the odds test's verdict for {pipe} (rule fixed 2026-10-11)",
             f"Frozen {stamp}, from its margins and shift probes, before any attack on it ran.",
             "",
             f"Rule (analysis/step2.py): a proxy has a strong direction if the 90% bootstrap interval of its median s_odd",
             f"lies above {step2.STRONG} noise unit; it passes the reach test if zeta_50 + s = {step2.ZETA50:.2f} + s exceeds",
             f"the margin z of at least {100 * step2.REACH_SHARE:.0f}% of the flagged clips. Trust if any proxy does either; flag otherwise.",
             "Outcome to predict (Table 2's 'only kept', fold 0, 1/255): flag holds if Square or SimBA evade clips that",
             "PGD and APGD through every proxy leave flagged; trust holds if they evade none.",
             ""]
    for (ds, pr), r in sorted(tests.items()):
        lines.append(f"  {ds:6s} {NAMES.get(pr, pr):15s} s = {r['s']:+.2f}  s_odd = {r['odd']:+.2f} "
                     f"[{r['lo']:+.2f}, {r['hi']:+.2f}]  strong = {r['strong']}  beyond reach = {100 * r['out']:.0f}% "
                     f"of {r['clips']} clips  reach test = {r['reach_ok']}")
    lines.append("")
    for ds, v in sorted(verdict.items()):
        lines.append(f"VERDICT {ds}: {'trust' if v else 'flag'}")
    os.makedirs(os.path.dirname(path(pipe)), exist_ok=True)
    with open(path(pipe), "w") as f:
        f.write("\n".join(lines) + "\n")
    digest = hashlib.sha256(open(path(pipe), "rb").read()).hexdigest()
    with open(path(pipe).replace(".txt", ".sha256"), "w") as f:
        f.write(f"{digest}  {os.path.relpath(path(pipe), ROOT)}\n{stamp}\n")
    print(open(path(pipe)).read())
    print("sha256", digest)
    return 0


def frozen(pipe: str) -> dict:
    if not os.path.exists(path(pipe)):
        return {}
    return {m.group(1): m.group(2) for m in re.finditer(r"VERDICT (\w+): (trust|flag)", open(path(pipe)).read())}


def odds_pre_keys(pipes=("mv_mobile",)) -> dict:
    import step2
    keys, kept = {}, None
    for pipe in pipes:
        v = frozen(pipe)
        if not v:
            continue
        kept = step2.kept_only() if kept is None else kept
        held = []
        for ds, verdict in v.items():
            k = f"odds.pre.{pipe}.{ds}"
            keys[k + ".verdict"] = verdict
            if (pipe, ds) in kept:
                ok = (verdict == "flag") == (kept[(pipe, ds)] > 0)
                held.append(ok)
                keys[k + ".kept"] = f"{100 * kept[(pipe, ds)]:.0f}\\%"
                keys[k + ".held"] = "held" if ok else "missed"
        if held:
            keys[f"odds.pre.{pipe}.npass"], keys[f"odds.pre.{pipe}.n"] = str(sum(held)), str(len(held))
    return keys


if __name__ == "__main__":
    pipe = sys.argv[1]
    if "--score" in sys.argv:
        for key, val in sorted(odds_pre_keys((pipe,)).items()):
            print(key, val)
    else:
        sys.exit(freeze(pipe))
