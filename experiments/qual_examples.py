#!/usr/bin/env python3
"""Qualitative examples for the paper: one generated clip, a published host and Anchor under attack.

For the first N clips of the shared fold-0 attack set (readouts READOUTS_SET, default branch_v3) of each dataset in
DATASETS: the host (env HOST pipeline, default stream, its cvpr readouts) is attacked with Square at HOST_EPS gray
levels (default 1) and Anchor (fare_lp, readouts branch_v3_ema, fine-tuned blocks dclip_v3_ema_all) with PGD at each
budget in ANCHOR_EPS (default 2,8). Saves, per clip, the middle frame of the clean clip and of each realized attacked
clip with the clean and attacked scores and thresholds, to <dir of $OUT>/<clip_id>.npz; one CSV row per (clip, model,
budget) to $OUT. Prints one RESULT line per row.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

from phantom import clips, pipelines
from phantom.attacks import FAMILIES, Target
from phantom.io import private_tmp, read_manifest
from phantom.readout import load_readout

VERSION = "1.0"


def doc_of(job):
    out = {}
    for p in sorted(glob.glob(f"results/{job}/sh_*.json")):
        for ds, v in json.load(open(p))["datasets"].items():
            out.setdefault(ds, {}).update(v["folds"])
    return out


def attack(pipe, r, x0, family, eps_levels, seed):
    target = Target(pipe, load_readout(r["readout"]), float(r["tau"]), x0)
    try:
        clean = target.score(target.x0)
        res = FAMILIES[family](target, eps_levels / 255.0, rng=np.random.default_rng(seed))
        x = res.x if res.x is not None else target.x0
        adv = clips.realize(x)
        return clean, float(target.score(clips.to_tensor(adv).to(target.x0.device))), adv
    finally:
        target.close()


def main() -> int:
    out = os.environ["OUT"]
    n = int(os.environ.get("N", "3"))
    host = os.environ.get("HOST", "stream")
    host_eps = int(os.environ.get("HOST_EPS", "1"))
    anchor_eps = [int(e) for e in os.environ.get("ANCHOR_EPS", "2,8").split(",")]
    sets = doc_of(os.environ.get("READOUTS_SET", "branch_v3"))
    man = read_manifest().set_index(["dataset", "clip_id"])
    os.environ.update({"FARE_MODEL": "dclip", "FARE_PROBE": "branch_v3_ema", "FARE_PROBE_SHARD": "all",
                       "FARE_FT_DIR": os.path.join(os.environ["DATA_DIR"], "phantom/fare_daft/dclip_v3_ema_all")})
    anchor, hostp = pipelines.get("fare_lp"), pipelines.get(host)
    a_doc, h_doc = doc_of("branch_v3_ema"), doc_of(f"pr_readouts_{host}")
    print(f"EXP=qual_examples version={VERSION} host={host}@{host_eps} anchor_eps={anchor_eps} n={n}", flush=True)
    rows = []
    for ds in os.environ.get("DATASETS", "aigvd,gvb").split(","):
        anchor.use(ds, 0)
        if hasattr(hostp, "use"):
            hostp.use(ds, 0)
        for k, cid in enumerate(sets[ds]["0"]["attack_set"][:n]):
            x0 = clips.load_clip(man.loc[(ds, cid)].path)
            mid = x0.shape[0] // 2
            save = {"clean": x0[mid], "generator": man.loc[(ds, cid)].generator}
            hc, ha, hadv = attack(hostp, h_doc[ds]["0"], x0, "square", host_eps, k)
            save.update(host_adv=hadv[mid], host_clean=hc, host_attacked=ha, host_tau=h_doc[ds]["0"]["tau"])
            rows.append({"dataset": ds, "clip_id": cid, "model": host, "eps": host_eps, "clean": hc, "attacked": ha,
                         "tau": h_doc[ds]["0"]["tau"]})
            for e in anchor_eps:
                ac, aa, aadv = attack(anchor, a_doc[ds]["0"], x0, "pgd", e, k)
                save.update({f"anchor_adv{e}": aadv[mid], f"anchor_attacked{e}": aa, "anchor_clean": ac,
                             "anchor_tau": a_doc[ds]["0"]["tau"]})
                rows.append({"dataset": ds, "clip_id": cid, "model": "anchor", "eps": e, "clean": ac, "attacked": aa,
                             "tau": a_doc[ds]["0"]["tau"]})
            np.savez_compressed(os.path.join(os.path.dirname(out), f"{cid}.npz"), **save)
            for r in rows[-1 - len(anchor_eps):]:
                print("RESULT " + " ".join(f"{k_}={v}" for k_, v in r.items()), flush=True)
    tmp = private_tmp(out)
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
