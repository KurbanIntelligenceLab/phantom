#!/usr/bin/env python3
"""Fig. 5, robust accuracy against the number of queries (author's pick, 2026-11-03: two rows, both benchmarks), from
results_csv/threat_model.csv (analysis/threat_model.py). In Fig. 2's look: one panel per detector, a bold letter and
the detector's name in its colour over each panel, the searches that keep their gains in ink with diamonds and the
random draws in steel blue with squares, as in Figs. 2 and 4.

    python paper/figsrc/threat_figs.py      -> paper/fig/queries.pdf
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matplotlib import patheffects as pe  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from style import MIN_FS, PIPE, PIPE_INK, PIPE_LABEL, ROOT, plt, save  # noqa: E402
import spear_figs as sf  # noqa: E402

PIPES = ("stream_mv", "mv_cnn", "mv_mobile", "codec_mv")          # Fig. 3's order
INK, DRAW = "#2b2b2b", "#4f7fb0"
# attacker -> (key label, colour, marker, filled); Square with 10,000 queries replaces the 1,000-query trace where it ran
# on all the panel's clips, and on a subset its own (fresh) trace is drawn from 1,000 queries on, dashed with an open diamond
ATTACKERS = {"score_q": ("Square (scores)", INK, "D", True),
             "label_rand": ("random draws (labels)", DRAW, "s", True),
             "label_hsja": ("HopSkipJump (labels)", "#2e933c", "^", False)}
SQ10K = dict(color=INK, lw=1.2, ls=(0, (3, 1.6)), marker="D", ms=3.8, mfc="white", mec=INK, mew=0.9)
# RayS ran on 50 clips per benchmark only, so it is compared in the text on its own clips (threat_model.cmp_keys),
# not drawn against lines over all clips.


def wilson(p: np.ndarray, n: np.ndarray, z: float = 1.96):
    """95% Wilson interval of a share p of n clips."""
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(budget: int = 1) -> pd.DataFrame:
    t = pd.read_csv(os.path.join(ROOT, "results_csv", "threat_model.csv"))
    t = t[t.budget == budget].copy()
    # the 10,000-query Square runs replace the 1,000-query trace only where they cover the evaluator's clips; on a subset
    # (MV-MobileNet's GVB clips 0-49) they stay score_q10k and panel() draws them past 1,000 queries only
    ev = t[t.attacker == "evaluator"].set_index(["pipe", "dataset"]).n
    for (p, ds), g in t[t.attacker == "score_q10k"].groupby(["pipe", "dataset"]):
        if g.n.max() == ev.get((p, ds), -1):
            t = t[~((t["pipe"] == p) & (t.dataset == ds) & (t.attacker == "score_q"))]
            t.loc[(t["pipe"] == p) & (t.dataset == ds) & (t.attacker == "score_q10k"), "attacker"] = "score_q"
    # a subset trace is comparable with the full one only on an unselected subset (MV-MobileNet's first 50 GVB clips);
    # the partial runs on the clips that all attacks leave flagged are the hardest clips, so the text reports them
    keep = (t.attacker != "score_q10k") | ((t["pipe"] == "mv_mobile") & (t.dataset == "gvb"))
    return t[keep]


def panel(ax, t: pd.DataFrame, p: str, ds: str, ylab: bool, fs=MIN_FS) -> int:
    g = t[(t["pipe"] == p) & (t.dataset == ds)]
    for a, ls, c in (("evaluator", (0, (4, 2)), PIPE[p]), ("score_all", (0, (1, 1.6)), "#6b6b6b")):
        r = g[g.attacker == a]
        if len(r):
            ax.axhline(100 * r.robust.iloc[0], color=c, lw=1.1, ls=ls, zorder=2)
    for a, (_, c, mk, filled) in ATTACKERS.items():
        r = g[g.attacker == a].dropna(subset=["queries"]).sort_values("queries")
        if not len(r):
            continue
        x, y = r.queries.to_numpy(), 100 * r.robust.to_numpy()
        lo, hi = wilson(r.robust.to_numpy(), r.n.to_numpy())
        for xi, l, h in zip(x, 100 * lo, 100 * hi):
            ax.plot([xi, xi], [l, h], color=c, lw=0.7, zorder=3.5, solid_capstyle="butt")
        ln, = ax.plot(x, y, color=c, lw=1.4, marker=mk, ms=3.8, mfc=c if filled else "white",
                      mec="white" if filled else c, mew=0.5 if filled else 0.9, zorder=4)
        ln.set_path_effects([pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()])
    # Square with 10,000 queries on a subset of the clips: from its own 1,000-query value (next to the full trace's
    # diamond) to 10,000 queries, with the interval and an open diamond at the end only
    r = g[(g.attacker == "score_q10k") & (g.queries >= 1000)].sort_values("queries")
    if len(r) > 1:
        lo, hi = wilson(r.robust.to_numpy()[-1:], r.n.to_numpy()[-1:])
        ax.plot([r.queries.iloc[-1]] * 2, [100 * lo[0], 100 * hi[0]], color=INK, lw=0.7, zorder=3.4,
                solid_capstyle="butt")
        ln, = ax.plot(r.queries, 100 * r.robust, markevery=[len(r) - 1], zorder=3.9, **SQ10K)
        ln.set_path_effects([pe.Stroke(linewidth=2.4, foreground="white"), pe.Normal()])
    ax.set_xscale("log"); ax.set_xlim(7, 14000); ax.set_ylim(0, 104)
    ax.set_xticks([10, 100, 1000, 10000]); ax.set_xticklabels(["10", "100", "1k", "10k"], fontsize=fs)
    ax.minorticks_off()
    ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels(["0", "", "50", "", "100"] if ylab else [], fontsize=fs)
    sf._clean_axes(ax)
    return int(g.n.max()) if len(g) else 0


def fig_queries(out="queries.pdf"):
    t = load()
    W, H = 7.0, 3.0
    fig = plt.figure(figsize=(W, H))
    x0, wd, gap, ht = 0.66, 1.42, 0.20, 0.86
    for r, (ds, name) in enumerate((("gvb", "GenVidBench"), ("aigvd", "AIGVDBench"))):
        yb = 1.66 - r * 1.24
        for k, p in enumerate(PIPES):
            ax = fig.add_axes([(x0 + k * (wd + gap)) / W, yb / H, wd / W, ht / H])
            n = panel(ax, t, p, ds, ylab=k == 0)
            if k == 0:
                ax.set_ylabel("still flagged (%)", fontsize=MIN_FS, labelpad=2)
            sf._hdr(fig, ax, "abcdefgh"[4 * r + k], PIPE_LABEL[p], f"{n} clips", W, H, name_color=PIPE_INK[p],
                    fs=sf.L_HDR, sub_fs=sf.L_SUB, dy=0.06)
        fig.text(0.10 / W, (yb + ht / 2) / H, name, rotation=90, va="center", ha="center", fontsize=sf.L_HDR,
                 fontweight="bold", color=INK)
    fig.text((x0 + (4 * wd + 3 * gap) / 2) / W, 0.05 / H, "queries per clip (log scale), at 1/255", ha="center",
             fontsize=MIN_FS + 0.2, color="#333333")
    g = "#6b6b6b"
    have = [a for a in ATTACKERS if (t.attacker == a).any()]          # the key lists only attackers with data
    hs = [Line2D([], [], color=c, lw=1.4, marker=mk, ms=3.8, mfc=c if f else "white", mec="white" if f else c,
                 mew=0.5 if f else 0.9) for _, c, mk, f in (ATTACKERS[a] for a in have)]
    names = [ATTACKERS[a][0] for a in have]
    sub = t[t.attacker == "score_q10k"]
    if len(sub):                                                   # Square on a subset, after Square
        hs.insert(1, Line2D([], [], **SQ10K)); names.insert(1, f"Square, {int(sub.n.max())} clips")
    hs += [Line2D([], [], color=g, lw=1.1, ls=(0, (4, 2))), Line2D([], [], color=g, lw=1.1, ls=(0, (1, 1.6)))]
    names += ["gradient evaluation", "all attacks"]
    fig.legend(hs, names, loc="upper center", ncol=len(names), frameon=False, fontsize=sf.L_KEY, bbox_to_anchor=(0.5, 1.0),
               handlelength=2.0, columnspacing=0.9, handletextpad=0.4, borderaxespad=0.05)
    save(fig, out)
    return fig


if __name__ == "__main__":
    os.chdir(ROOT)
    fig_queries()
