#!/usr/bin/env python3
"""Supplement figure: the shifted-lottery model, cell by cell (Sec. S4.1) -> paper/fig/law_forest.pdf.

From results_csv/pr_twin.csv (written by analysis/pr_twin.py), the cells of pr_twin.twin_keys() (sp.twin.k):
every gradient attack along a fixed proxy of a motion-vector detector. One row per attack (proxy x number of checks),
one panel per benchmark. Dot and bar: the reach beyond the random twin Delta z50 with its 90% bootstrap interval;
white diamond: the shift s measured without attacking, the model's prediction. A dagger marks an interval that
excludes s, "g" a twin shifted by zeta_n - zeta_10, "d" a twin of 1,000 random draws, "n.i." a depth that the fit
does not identify.

    python paper/figsrc/law_forest.py
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
import style  # noqa: E402  shared fonts and palette

DET = [("stream_mv", "STREAM-MV", ["sflow", "neg_sflow", "sbm", "neg_sbm", "sscore"]),
       ("codec_mv", "Codec-MV", ["s3", "neg_s3", "s1", "eot_s1", "s2", "eot_s2"]),   # S1/S2: learned regressors
       ("mv_cnn", "MV-CNN", ["s3cal", "neg_s3cal", "s3", "neg_s3", "flow", "neg_flow", "sscore"]),
       ("mv_mobile", "MV-MobileNet", ["s3cal", "s3", "flow"])]                    # no negated runs (2026-10-13)
NAME = {"sflow": "RAFT", "sbm": "block matching", "sscore": "surrogate", "s3": "S3", "s3cal": "S3Cal", "flow": "RAFT",
        "s1": "S1", "s2": "S2", "eot_s1": "S1 + EOT", "eot_s2": "S2 + EOT"}
MAIN = {"stream_mv": "sflow", "codec_mv": "s3", "mv_cnn": "s3cal", "mv_mobile": "s3cal"}
ATT = {10: "PGD", 50: "APGD", 1000: "PGD 1k"}


def label(det, p):
    neg = p.startswith("neg_")
    b = p[4:] if neg else p
    return ("−" + NAME[b]) if neg else NAME[b] + (" (main)" if b == MAIN[det] else "")


def family(p, n):
    if p.startswith("neg_"):
        return f"pgd_neg_{p[4:]}" if n == 10 else None
    return {10: f"pgd_{p}", 50: f"apgd_{p}", 1000: f"pgd_{p}_many"}[n]


def main():
    tw = pd.read_csv(os.path.join(ROOT, "results_csv", "pr_twin.csv")).rename(columns={"pipe": "det"})
    g = tw[(tw.steered == 0) & ~tw.proxy.isin(["none", ""]) & tw.proxy.notna()]

    def cell(det, ds, f):
        r = g[(g.det == det) & (g.dataset == ds) & (g.family == f)] if f else g.iloc[0:0]
        return None if r.empty else r.iloc[0]

    rows = []
    for det, dn, prox in DET:
        rows.append((det, dn, None))                                   # group header
        for p in prox:
            for n in (10, 50, 1000):
                f = family(p, n)
                rr = {ds: cell(det, ds, f) for ds in ("gvb", "aigvd")}
                if f and any(v is not None for v in rr.values()):
                    rows.append((det, f"{label(det, p)}, {ATT[n]}", rr))
    ys, y = [], 0.0
    for i, (_, _, rr) in enumerate(rows):
        if rr is None and i:
            y += 0.5
        ys.append(y)
        y += 1
    TICK, LAB, HDR = 7.2, 7.4, 8.2                       # every label at least 7 pt printed (author, 2026-10-14)
    cells_all = [rr[ds] for _, _, rr in rows if rr is not None for ds in ("gvb", "aigvd")
                 if rr[ds] is not None and not int(rr[ds].saturated) and np.isfinite(rr[ds].dz50)]
    xlo = min(min(r.lo, r.s) for r in cells_all) - 0.3                  # fitted to the data, not a fixed range
    xhi = max(max(r.hi, r.s) for r in cells_all) + 0.6                  # room for the miss mark
    fig, axes = plt.subplots(1, 2, figsize=(6.875, 0.124 * len(rows) + 0.70), sharey=True)
    n_cells = n_miss = 0
    for ax, ds, title in zip(axes, ("gvb", "aigvd"), ("GenVidBench", "AIGVDBench")):
        ax.axvline(0, color="#bbbbbb", lw=0.6, ls=(0, (2, 2)), zorder=0)
        for yy, (det, _, rr) in zip(ys, rows):
            r = None if rr is None else rr[ds]
            if r is None:
                continue
            col = style.PIPE[det]
            if int(r.saturated) or not np.isfinite(r.dz50):
                ax.text(-0.25, yy, "n.i.", va="center", ha="right", fontsize=TICK, color="#555555")
                continue
            n_cells += 1
            miss = bool(r.s < r.lo or r.s > r.hi)
            n_miss += miss
            ax.plot([r.lo, r.hi], [yy, yy], color=col, lw=1.6, solid_capstyle="butt", alpha=0.9, zorder=2)
            ax.plot([r.dz50], [yy], "o", ms=4.2, color=col, mec="white", mew=0.5, zorder=3)
            ax.plot([r.s], [yy], marker="D", ms=3.9, mfc="white", mec="#222222", mew=0.8, ls="none", zorder=4)
            tag = ("†" if miss else "") + ("" if int(r.twin_measured) else " g") \
                + (" d" if int(r.twin_measured) and r.twin == "random_iid" else "")
            if tag:
                ax.text(max(r.hi, r.s) + 0.18, yy, tag.strip(), va="center", ha="left", fontsize=TICK, color="#333333")
        ax.set_title(title, fontsize=HDR, pad=3)
        ax.set_xlabel("noise units", fontsize=LAB)
        ax.grid(axis="x", color="#eeeeee", lw=0.5)
        ax.set_xlim(xlo, xhi)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=TICK)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([dn if rr is None else lab for (det, lab, rr), dn in
                             zip(rows, [r[1] for r in rows])], fontsize=TICK)
    for tl, (det, _, rr) in zip(axes[0].get_yticklabels(), rows):
        if rr is None:
            tl.set_fontweight("bold")
            tl.set_color(style.PIPE_INK[det])
            tl.set_fontsize(LAB + 0.4)
    axes[0].invert_yaxis()
    h1, = axes[1].plot([], [], "o", ms=4.2, color="#555555", label="depth beyond the twin (90% interval)")
    h2, = axes[1].plot([], [], "D", ms=3.9, mfc="white", mec="#222222", label=r"shift $s$, the shifted-lottery prediction")
    h3, = axes[1].plot([], [], ls="none", marker="$\u2020$", ms=6.0, mew=0, color="#333333",
                       label=r"interval excludes $s$ (the model misses)")
    fig.legend(handles=[h1, h2, h3], loc="upper center", ncol=3, frameon=False, fontsize=LAB, bbox_to_anchor=(0.58, 1.0))
    fig.subplots_adjust(left=0.18, right=0.985, top=1 - 0.44 / fig.get_figheight(),
                        bottom=0.36 / fig.get_figheight(), wspace=0.06)
    out = os.path.join(ROOT, "paper", "fig", "law_forest.pdf")
    fig.savefig(out)
    print(f"RESULT exp=law_forest cells={n_cells} misses={n_miss} rows={len(rows)} out={os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
