"""Do evasions found at the canonical H.264 settings survive other encoder settings? (review R1-W2, 2026-10-11)

Reads results_csv/merged/transfer_<pipe>.csv (experiments/encoder_transfer.py). For each setting of the 30 (CRF x
motion-search range x preset), among the evasions verified at the canonical settings (clean score >= tau > adversarial
score) whose clean clip the setting still flags, the share whose adversarial clip still evades. Keys xfer.*;
pr_fill.py merges them.

    python analysis/encoder_transfer.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def pct(v):
    return "--" if not np.isfinite(v) else f"{100 * v:.0f}\\%"


def encoder_transfer_keys() -> dict:
    keys = {}
    allrates = []
    for pipe in ("codec_mv", "mv_cnn"):
        f = os.path.join(ROOT, "results_csv", "merged", f"transfer_{pipe}.csv")
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f)
        d = d[(d.status == "ok") & (d.verified == 1)]
        if d.empty:
            continue
        d = d.assign(still_flagged=d.clean_score >= d.tau, evades=d.adv_score < d.tau,
                     canonical=(d.crf == 23) & (d.merange == 16) & (d.preset == "medium"))
        other = d[~d.canonical & d.still_flagged]
        per = other.groupby(["crf", "merange", "preset"]).evades.mean()
        keys[f"xfer.{pipe}.n"] = str(d.drop_duplicates(["dataset", "clip_id", "family"]).shape[0])
        keys[f"xfer.{pipe}.med"], keys[f"xfer.{pipe}.lo"], keys[f"xfer.{pipe}.hi"] = (pct(per.median()), pct(per.min()),
                                                                                    pct(per.max()))
        keys[f"xfer.{pipe}.all"] = pct(float(other.evades.mean()))
        keys[f"xfer.{pipe}.flagged"] = pct(float(d[~d.canonical].still_flagged.mean()))   # clean clips still flagged
        for crf, g in other.groupby("crf"):
            keys[f"xfer.{pipe}.crf{crf}"] = pct(float(g.evades.mean()))
        allrates.append(float(other.evades.mean()))
    if allrates:
        keys["xfer.min"], keys["xfer.max"] = pct(min(allrates)), pct(max(allrates))
    return keys


if __name__ == "__main__":
    for key, val in sorted(encoder_transfer_keys().items()):
        print(key, val)
