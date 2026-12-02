"""Keys es.* from experiments/encoder_settings.py (paper/PLAN.md U6: E1 unknown settings, E3 bitstream forgery).

choice    a platform parses the uploaded stream, so the attacker picks the encoder's settings for a clean flagged clip;
          the clip evades if any setting scores below tau. es.choice.{evade,evade35,evade40}.<ds>.<pipe>: share of
          flagged clips evaded by some setting (any quality / decoded PSNR >= 35 dB / >= 40 dB); es.choice.psnr: median
          PSNR of each evaded clip's best-quality evading setting.
transfer  a search's evasions found at the canonical settings, re-scored under the platform settings the attacker did
          not know: es.xfer.<pipe> is the share that still evade where the clean clip stays flagged, es.xfer.flagged
          the share of flagged clean clips that stay flagged under another setting (as xfer.* for H.264 detectors).
Shards of a job and of its ph_ rerun (timed-out tasks) are read together.

    python analysis/encoder_settings_summary.py
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
PIPES = ("stream_mv", "codec_mv", "mv_cnn", "mv_mobile")


def shards(job: str) -> pd.DataFrame | None:
    files = [f for j in (job, "ph_" + job) for f in glob.glob(os.path.join(ROOT, "results", j, "sh_*.csv"))]
    parts = [pd.read_csv(f) for f in sorted(files) if os.path.getsize(f)]
    if not parts:
        return None
    d = pd.concat(parts, ignore_index=True)
    return d[d.status == "ok"]


def pct(v: float) -> str:
    return "--" if not np.isfinite(v) else f"{100 * v:.0f}\\%"


def es_keys() -> dict:
    keys = {}
    for pipe in PIPES:
        d = shards(f"settings_choice_{pipe}")
        if d is not None:
            d = d.drop_duplicates(["dataset", "clip_id", "setting"])
            for ds, g in d.groupby("dataset"):
                ev = g.score < g.tau
                per = g.assign(ev=ev, ev35=ev & (g.psnr >= 35), ev40=ev & (g.psnr >= 40)).groupby("clip_id")
                agg = per[["ev", "ev35", "ev40"]].any()
                best = g[ev].groupby("clip_id").psnr.max()
                keys[f"es.choice.n.{ds}.{pipe}"] = str(len(agg))
                keys[f"es.choice.evade.{ds}.{pipe}"] = pct(float(agg.ev.mean()))
                keys[f"es.choice.robust.{ds}.{pipe}"] = pct(1 - float(agg.ev.mean()))       # robust accuracy
                keys[f"es.choice.robust35.{ds}.{pipe}"] = pct(1 - float(agg.ev35.mean()))
                keys[f"es.choice.evade35.{ds}.{pipe}"] = pct(float(agg.ev35.mean()))
                keys[f"es.choice.evade40.{ds}.{pipe}"] = pct(float(agg.ev40.mean()))
                keys[f"es.choice.psnr.{ds}.{pipe}"] = f"{np.nanmedian(best):.1f}" if len(best) else "--"
        t = shards(f"settings_transfer_{pipe}")
        if t is not None and pipe in ("stream_mv", "mv_mobile"):
            t = t[(t.setting != "canonical") & (t.verified == 1)]
            t = t.drop_duplicates(["dataset", "clip_id", "family", "setting"])
            flagged = t.clean_score >= t.tau
            keys[f"es.xfer.{pipe}"] = pct(float((t[flagged].score < t[flagged].tau).mean())) if flagged.any() else "--"
            keys[f"es.xfer.flagged.{pipe}"] = pct(float(flagged.mean())) if len(t) else "--"
            keys[f"es.xfer.n.{pipe}"] = str(t.groupby(["dataset", "clip_id", "family"]).ngroups)
    ev = [float(v.rstrip("%").rstrip("\\")) for k, v in keys.items() if k.startswith("es.choice.evade.") and v != "--"]
    if ev:                                     # range over every detector and benchmark pair (abstract, Sec. 5)
        keys["es.choice.evade.min"] = f"{min(ev):.0f}\\%"
        keys["es.choice.evade.max"] = f"{max(ev):.0f}\\%"
        keys["es.choice.evade.npairs"] = str(len(ev))
    return keys


if __name__ == "__main__":
    for k, v in sorted(es_keys().items()):
        print(k, v)
