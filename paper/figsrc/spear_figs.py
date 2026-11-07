#!/usr/bin/env python3
"""Figures of the spearhead narrative (paper/PLAN.md §0), drawn from analysis/pr_spearhead.py's data.

Run from the repo root:  python paper/figsrc/spear_figs.py
Writes to paper/fig/:
  lottery.pdf     Fig. 2  (a-c) evasion vs realized checks: gradient = its random twin and random draws;
                          (d) the shifted-lottery model, binned: reach beyond the twin vs measured shift
  lottery_full.pdf Fig. S  the same in full: four detectors with NES and the searches, every cell of the model fit
  mechanism.pdf   Fig. 5  (a) proxy vs negated proxy vs random direction, (b) the same proposals kept or
                          not (X15), (c) composition of the detector's own improvements on a log axis (X16, with
                          the Flow-TS and CLIP-LP∘H.264 controls), (d) footprint of one patch, H.264 and MPEG-4 (X17)
and provides gap_panel_final() for Fig. 1(d) (real_figs.py). All rates are on clips with z >= 3 (the
non-fragile clips, pooled over both datasets) at 1/255, with 95% bootstrap intervals over clips.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from style import MIN_FS, PIPE, PIPE_INK, PIPE_LABEL, ROOT, lighten, panel, plt, save  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "analysis"))
from pr_spearhead import ALL_ATT, FO_1000, FO_STD, RAND, ZO, attacks, dispersion, merged, set_cost  # noqa: E402

MV = ("stream_mv", "codec_mv", "mv_cnn")
PRIMARY = {"stream_mv": "sflow", "codec_mv": "s3", "mv_cnn": "s3cal"}   # one designated proxy per detector
_Q = {}


def checks_to_evade(pipe: str, family: str) -> pd.Series:
    """Per (dataset, clip): realized checks until the family first evaded at 1/255 (inf if not evaded)."""
    import glob
    from pr_spearhead import JOBS
    key = (pipe, family)
    if key in _Q:
        return _Q[key]
    parts = []
    for job in JOBS[pipe]:
        name = job if job.startswith("attack_") else f"pr_attack_{job}"
        mf = os.path.join(ROOT, "results_csv", "merged", f"{name}.csv")
        for f in ([mf] if os.path.exists(mf) else glob.glob(os.path.join(ROOT, "results", name, "sh_*"))):
            if f.endswith(".final") or not os.path.getsize(f):
                continue
            try:
                parts.append(pd.read_csv(f, usecols=["status", "dataset", "fold", "clip_id", "family", "cte", "queries"]))
            except (ValueError, pd.errors.EmptyDataError):
                continue
    d = pd.concat(parts) if parts else pd.DataFrame(columns=["status", "dataset", "fold", "clip_id", "family", "cte", "queries"])
    d = d[(d.status == "ok") & (d.fold == 0) & (d.family == family)].drop_duplicates(["dataset", "clip_id"])
    cte = pd.to_numeric(d.cte, errors="coerce")
    q = pd.to_numeric(d.queries, errors="coerce").where(cte <= 1, np.inf)
    _Q[key] = pd.Series(q.to_numpy(), index=pd.MultiIndex.from_frame(d[["dataset", "clip_id"]]))
    return _Q[key]


def twin_within(pipe: str, w: pd.DataFrame, m: int):
    """Evasion at 1/255 of PGD along random directions with every iterate checked, within its first m checks
    (the clean-clip score is the first query), on the clips of w: the twin of an attack with m checks."""
    q = checks_to_evade(pipe, "pgd_rand_many").reindex(w.index)
    q = q.dropna()
    return rate((q <= m + 1).to_numpy(float)) if len(q) >= 5 else None
GREY, DARK = "#8a96a3", "#2b2b2b"
Z_MIN = 3.0
_CACHE = {}


def table(pipe: str) -> pd.DataFrame:
    """Per (dataset, clip): cost-to-evade of every family, z, and the set costs; core clips only."""
    if pipe in _CACHE:
        return _CACHE[pipe]
    d = attacks(pipe)
    z, _ = dispersion(pipe)
    w = d.pivot_table(index=["dataset", "clip_id"], columns="family", values="cte", aggfunc="first")
    fo, zo = set_cost(w, FO_STD), set_cost(w, ZO)
    core = fo.notna() & (w["square"].notna() if "square" in w else zo.notna())
    w = w[core].join(z)
    w["FO"], w["ALL"] = set_cost(w, FO_STD), set_cost(w, ALL_ATT)
    _CACHE[pipe] = w
    return w


def rate(x: np.ndarray, n_boot: int = 2000, seed: int = 0):
    x = np.asarray(x, float)
    if not len(x):
        return np.nan, np.nan, np.nan
    b = np.random.default_rng(seed).choice(x, size=(n_boot, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975))


def hard(w):
    return w[w.z >= Z_MIN]


def _top_rounded(x0, x1, y0, y1, rx, ry, closed=True):
    """Path of a bar from y0 to y1 with rounded top corners (radii rx, ry in data units)."""
    from matplotlib.path import Path
    ry = min(ry, max(y1 - y0, 0)); rx = min(rx, (x1 - x0) / 2); c = 0.5523
    v = [(x0, y0), (x0, y1 - ry), (x0, y1 - ry + c * ry), (x0 + rx - c * rx, y1), (x0 + rx, y1), (x1 - rx, y1),
         (x1 - rx + c * rx, y1), (x1, y1 - ry + c * ry), (x1, y1 - ry), (x1, y0)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CURVE4, Path.CURVE4,
             Path.CURVE4, Path.LINETO]
    if closed:
        v.append((x0, y0)); codes.append(Path.CLOSEPOLY)
    return Path(v, codes)


def gap_panel_final(ax, pipes=("stream_mv", "mv_cnn", "codec_mv", "flow_ts"), ds="gvb", budget=1, fs=MIN_FS,
                    colors=None, yaxis=True, direct=False, ymax=88, radius_pt=1.3, legend="inside", ci_lw=0.75,
                    bars="shell", nums=True):
    """Fig. 1(d), grouped bars: per detector the share of flagged clips of `ds` still flagged at `budget`/255
    under a standard gradient evaluation (tint, left bar) and under every attack family (solid, right bar),
    with 95% bootstrap intervals over clips (capped, in the detector's dark tone). The part of the gradient bar
    above the real level is the phantom: a hollow, hatched shell with a dashed outline. Bars have rounded tops;
    a zero pair (the Flow-TS control) is a short coloured rule on the baseline with one label."""
    from matplotlib.patches import PathPatch
    plt.rcParams["hatch.linewidth"] = 0.5
    colors = colors or PIPE
    ax.set_xlim(-0.5, len(pipes) - 0.5); ax.set_ylim(0, ymax)
    fig = ax.figure
    pos = ax.get_position()
    win, hin = pos.width * fig.get_figwidth(), pos.height * fig.get_figheight()
    rx, ry = radius_pt / 72 * len(pipes) / win, radius_pt / 72 * ymax / hin
    bw, seam = 0.37, 0.022
    num = dict(ha="center", va="bottom", fontsize=fs, color="#3d3d3d", zorder=7)
    for i, p in enumerate(pipes):
        w = table(p)
        w = w.loc[[ds]] if ds in w.index.get_level_values(0) else w.iloc[:0]
        (fo, flo, fhi), (al, alo, ahi) = [tuple(100 * q for q in rate((v > budget).to_numpy())) for v in (w.FO, w.ALL)]
        col = colors[p]
        tint, edge, dark = lighten(col, 0.55), lighten(col, 0.1), _darken(col, 0.42)
        xg, xa = i - seam / 2 - bw, i + seam / 2
        if fo < 0.5:                                        # the control: nothing to draw but a rule and a zero
            ax.plot([xg, xa + bw], [0.6, 0.6], color=col, lw=1.6, solid_capstyle="butt", zorder=4, clip_on=False)
            ax.text(i, 3.0, "0", **num)
            continue
        gap = fo - al > 0.5
        if gap and bars == "filled":                        # one gradient bar, its phantom part hatched over the tint
            ax.add_patch(PathPatch(_top_rounded(xg, xg + bw, 0, fo, rx, ry), facecolor=tint, lw=0, zorder=2))
            ax.add_patch(PathPatch(_top_rounded(xg, xg + bw, al, fo, rx, ry), facecolor="none", edgecolor=dark,
                                   hatch="//////", lw=0, zorder=2.5))
            ax.plot([xg, xg + bw], [al, al], color=dark, lw=0.65, ls=(0, (2.4, 1.3)), zorder=3)
        elif gap:
            ax.add_patch(PathPatch(_top_rounded(xg, xg + bw, 0, al, 0, 0), facecolor=tint, lw=0, zorder=2))
            ax.add_patch(PathPatch(_top_rounded(xg, xg + bw, al, fo, rx, ry), facecolor=lighten(col, 0.86),
                                   edgecolor=edge, hatch="//////", lw=0, zorder=2))
            ax.add_patch(PathPatch(_top_rounded(xg, xg + bw, al, fo, rx, ry, closed=False), facecolor="none",
                                   edgecolor=edge, lw=0.65, ls=(0, (2.4, 1.3)), zorder=3))
            ax.plot([xg, xg + bw], [al, al], color=edge, lw=0.65, ls=(0, (2.4, 1.3)), zorder=3)
        else:
            ax.add_patch(PathPatch(_top_rounded(xg, xg + bw, 0, fo, rx, ry), facecolor=tint, lw=0, zorder=2))
        ax.add_patch(PathPatch(_top_rounded(xa, xa + bw, 0, al, rx, ry), facecolor=col, lw=0, zorder=3))
        for x, v, lo, hi in ((xg + bw / 2, fo, flo, fhi), (xa + bw / 2, al, alo, ahi)):
            if hi - lo > 0.1:
                ax.plot([x, x], [lo, hi], color=dark, lw=ci_lw, zorder=6, solid_capstyle="butt")
                for e in (lo, hi):
                    ax.plot([x - bw * 0.15, x + bw * 0.15], [e, e], color=dark, lw=ci_lw, zorder=6, solid_capstyle="butt")
            if nums == "chips":                              # the number on a chip styled like its key swatch
                grad_bar = x < i
                ax.text(x, max(v, hi) + 3.2, f"{v:.0f}", ha="center", va="bottom", fontsize=fs, zorder=7,
                        color=dark if grad_bar else "white",
                        bbox=dict(boxstyle="round,pad=0.16,rounding_size=0.25", fc=tint if grad_bar else col, ec="none"))
            elif nums:
                ax.text(x, max(v, hi) + 1.8, f"{v:.0f}", **num)
        if nums == "phantom" and gap and fo - al >= 12:     # the phantom's own size, inside its shell
            from matplotlib import patheffects as _pe
            ax.text(xg + bw / 2, (al + fo) / 2, f"{round(fo) - round(al):d}", ha="center", va="center", fontsize=fs,
                    style="italic",                         # the difference of the two printed numbers
                    color=dark, zorder=7, path_effects=[_pe.withStroke(linewidth=2.2, foreground="white")])
        if direct and i == 0 and gap:
            from matplotlib import patheffects
            ax.text(xg + bw / 2, (al + fo) / 2 - 2, "phantom", rotation=90, ha="center", va="center", fontsize=fs,
                    style="italic", color=dark, zorder=7,
                    path_effects=[patheffects.withStroke(linewidth=2.0, foreground="white")])
    ax.set_xticks(range(len(pipes)))
    ax.set_xticklabels([PIPE_LABEL[q] for q in pipes], color="#333333")
    ax.tick_params(axis="x", length=0, pad=2.4)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#9aa0a6"); ax.spines["bottom"].set_linewidth(0.6)
    if yaxis:
        tk = [t for t in (0, 25, 50, 75, 100) if t <= ymax]
        ax.set_yticks(tk); ax.set_yticklabels([str(t) if t % 50 == 0 else "" for t in tk])
        ax.tick_params(axis="y", length=0, pad=1.5, colors="#777777")
        ax.grid(axis="y", zorder=0, lw=0.4, color="#ececee")
    else:
        ax.set_yticks([])
    g = "#6b6b6b"
    hs = [Patch(facecolor=lighten(g, 0.55), lw=0, label="gradient evaluation"), Patch(facecolor=g, lw=0, label="all attacks")]
    if bars == "filled":
        hs.append(Patch(facecolor=lighten(g, 0.55), edgecolor=_darken(g, 0.42), hatch="//////", lw=0, label="phantom"))
    else:
        hs.append(Patch(facecolor=lighten(g, 0.86), edgecolor=lighten(g, 0.1), hatch="//////", ls=(0, (2.4, 1.3)),
                        lw=0.65, label="phantom"))
    if legend == "none":                                    # the caller draws the key (Fig. 1 banner)
        return hs
    if legend == "row":                                     # one centred row across the top of the plot
        ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=fs,
                  handlelength=1.0, handleheight=0.8, handletextpad=0.4, columnspacing=1.0, borderaxespad=0)
    else:
        ax.legend(handles=hs, loc="upper right", bbox_to_anchor=(1.0, 1.0), ncol=1, frameon=False, fontsize=fs,
                  handlelength=1.0, handleheight=0.8, handletextpad=0.4, labelspacing=0.3, borderaxespad=0)


def odds_verdicts(ds="gvb") -> dict:
    """Detector -> the odds test's verdict on benchmark `ds` ("trust" or "flag"), as filled in paper/results.tex."""
    import re
    with open(os.path.join(ROOT, "paper", "results.tex")) as f:
        txt = f.read()
    return {m.group(1): m.group(2) for m in
            re.finditer(r"\\setR\{odds\.%s\.([a-z_0-9]+)\.verdict\}\{(trust|flag)\}" % ds, txt)}


def verdict_marks(ax, pipes, verdicts, style="words", fs=MIN_FS):
    """The odds test's verdict per detector of a bar panel: "star" (a red star after each flagged name, explained in
    the caption; the figure's choice, author 2026-10-11), "words" (the verdict in colour under each name), "chips"
    (the verdict in a rounded chip under each name) or "glyph" (a triangle before each flagged name, plus a legend
    entry). A detector without a verdict gets none."""
    from matplotlib.lines import Line2D
    from matplotlib.transforms import blended_transform_factory
    flag_c, trust_c = "#b3261e", "#4d4d4d"
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    if style in ("words", "chips"):
        dy = 11.5                                          # points below the axis line: under the tick labels
        for i, p in enumerate(pipes):
            v = verdicts.get(p)
            if v is None:
                continue
            c = flag_c if v == "flag" else trust_c
            kw = dict(xycoords=tr, textcoords="offset points", ha="center", va="top", annotation_clip=False)
            if style == "words":
                ax.annotate(v, (i, 0), xytext=(0, -dy), fontsize=fs, color=c, style="italic", **kw)
            else:
                ax.annotate(v, (i, 0), xytext=(0, -dy - 1), fontsize=fs - 0.6, color=c,
                            bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.55", fc=lighten(c, 0.84), ec="none"), **kw)
        return                                             # the caption names the row
    fig = ax.figure
    fig.canvas.draw()
    inv = ax.transAxes.inverted()
    if style == "star":                                    # raised like a footnote mark, just after the name
        from matplotlib.transforms import ScaledTranslation
        ms, gap, pt = 4.0, 0.5, fig.dpi / 72                # star width and gap (points)
        ax.tick_params(axis="y", pad=3.0)                   # room for the first name, now shifted left
        labs = list(zip(ax.get_xticklabels(), pipes))
        for i, (lab, p) in enumerate(labs):                 # centre name + star under the group
            if verdicts.get(p) == "flag":
                dx = (gap + ms) / 2
                lab.set_transform(lab.get_transform() + ScaledTranslation(-dx / 72, 0, fig.dpi_scale_trans))
        fig.canvas.draw()
        for lab, p in labs:
            if verdicts.get(p) != "flag":
                continue
            bb = lab.get_window_extent()
            x, y = inv.transform((bb.x1 + (gap + ms / 2) * pt, bb.y0 + 0.84 * (bb.y1 - bb.y0)))
            ax.plot([x], [y], marker="*", ms=ms, mew=0, color=flag_c, transform=ax.transAxes, clip_on=False, zorder=8)
        return
    for lab, p in zip(ax.get_xticklabels(), pipes):
        if verdicts.get(p) != "flag":
            continue
        bb = lab.get_window_extent()
        (x0, y0), (_, y1) = inv.transform((bb.x0, bb.y0)), inv.transform((bb.x1, bb.y1))
        ax.plot([x0 - 0.012], [(y0 + y1) / 2 - 0.004], marker="^", ms=3.3, color=flag_c, transform=ax.transAxes,
                clip_on=False, zorder=8)
    leg = ax.get_legend()
    hs = list(leg.legend_handles) if hasattr(leg, "legend_handles") else list(leg.legendHandles)
    labels = [t.get_text() for t in leg.get_texts()]
    hs.append(Line2D([], [], marker="^", ms=3.3, color=flag_c, lw=0))
    labels.append("odds test flags")
    ax.legend(handles=hs, labels=labels, loc="upper right", bbox_to_anchor=(1.0, 1.0), ncol=1, frameon=False,
              fontsize=fs, handlelength=1.0, handleheight=0.8, handletextpad=0.4, labelspacing=0.3, borderaxespad=0)


def _darken(color, amount=0.4):
    import matplotlib.colors as mc
    r, g, b = mc.to_rgb(color)
    return (r * (1 - amount), g * (1 - amount), b * (1 - amount))


def best(w, fams):
    """(rate, lo, hi, family) of the most successful family of `fams` on the clips it ran on."""
    out = None
    for f in fams:
        if f in w and w[f].notna().sum() >= 5:
            r = rate((w[f].dropna() <= 1).to_numpy())
            if out is None or r[0] > out[0]:
                out = (*r, f)
    return out


def _hdr(fig, ax, letter, name, sub, W, H, name_color=None, dy=0.07, style=None, fs=7.2, sub_fs=6.6):
    """Panel header above the axes. G: bold letter and name (name in its colour), the subtitle smaller in grey after
    a thin gap; R: the same with the subtitle right-aligned at the axes' right edge; D: a small colour dot before the
    name, subtitle as G. A leading ':' of the subtitle is dropped in all styles (the spacing separates them)."""
    style = style or os.environ.get("FIG4HDR", "G")      # G (H1) chosen with the author
    r = fig.canvas.get_renderer()
    pos = ax.get_position()
    x = pos.x0 * W - 0.02
    y = pos.y1 * H + dy
    ink, grey = "#2b2b2b", "#6f757b"
    sub = (sub or "").lstrip(": ").strip()

    def put(xx, t, **kw):
        tt = fig.text(xx / W, y / H, t, ha="left", va="baseline", fontsize=kw.pop("size", fs), **kw)
        fig.canvas.draw()
        return tt.get_window_extent(r).x1 / fig.dpi
    x = put(x, f"$\\mathbf{{({letter})}}$", color=ink) + 0.035
    if style == "D" and name_color:
        fig.add_artist(plt.Line2D([(x + 0.025) / W], [(y + 0.032) / H], marker="o", ms=4.0, color=name_color,
                                  mec="white", mew=0.4, transform=fig.transFigure))
        x += 0.065
    x = put(x, name, color=name_color or ink, fontweight="bold")
    if not sub:
        return
    if style == "R":
        fig.text(pos.x1, y / H, sub, ha="right", va="baseline", fontsize=sub_fs, color=grey)
    else:
        put(x + 0.045, sub, size=sub_fs, color=grey)


def _clean_axes(ax, left=True):
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#9aa0a6"); ax.spines["bottom"].set_linewidth(0.6)
    ax.tick_params(axis="both", length=0, pad=2, colors="#555555")
    ax.grid(axis="y", zorder=0, lw=0.45, color="#e8eaed")


PRIMARY4 = dict(PRIMARY, mv_mobile="s3cal")                  # MV-MobileNet's designated proxy (as law_forest's MAIN)
_POS = {10: 0.0, 19: np.log(19 / 10) / np.log(50 / 10), 50: 1.0, 1000: 2.0}   # evenly spaced checks; NES at 19 by log


def model_cells():
    """The cells of the shifted-lottery fit, exactly as analysis/pr_twin.py counts sp.twin.k: unsteered gradient
    attacks along a fixed proxy, identified (not saturated), the dose-response mixes reported apart."""
    t = pd.read_csv(os.path.join(ROOT, "results_csv", "pr_twin.csv"))
    return t[(t.steered == 0) & ~t.proxy.isin(["none", ""]) & t.proxy.notna() & t.s.notna() & np.isfinite(t.dz50)
             & (t.saturated == 0) & ~t.family.str.contains("_mix", na=False)].copy()


# Fig. 2 and Fig. S3 text sizes (figure points; printed at 6.875/7 of this): every label at least 7 pt printed
L_TICK, L_LAB, L_KEY, L_HDR, L_SUB = 7.2, 7.4, 7.4, 8.2, 7.4


def _nice_ylim(hi):
    """(ymax, ticks) for a rate axis that fits a top value hi with a little room (fractions of 1)."""
    for ymax, step in ((0.2, 0.1), (0.3, 0.1), (0.4, 0.2), (0.5, 0.25), (0.6, 0.2), (0.75, 0.25), (0.8, 0.2), (1.0, 0.25)):
        if hi + 0.03 <= ymax:
            return ymax, list(np.arange(0, ymax + 1e-9, step))
    return 1.0, [0, .25, .5, .75, 1.0]


_DRAW_DX = 0.20                                           # 1,000 draws: just right of the 1,000 slot


def checks_panel(fig, ax, p, letter, W, H, ylabel=True, nes=False, xlabel=True):
    """Evasion at 1/255 of the z >= 3 clips of detector p against the realized checks (evenly spaced 10 / 50 / 1,000).
    The gradient attack (PGD / APGD / PGD with 1,000 checks through the designated proxy; detector colour, capped 95%
    whiskers) over its random twin, drawn as a light band (its 95% interval) with a dashed centre; a twin measured at
    one setting only is an open ring with whiskers, nudged left. 1,000 independent draws (steel blue square) sit just
    right of the 1,000 slot. With nes also NES (open triangle) at its 19 checks. Every mark sits at its own number of
    checks, so the x-axis carries one quantity. The y-axis fits this panel's data."""
    from matplotlib import patheffects as pe
    ink, blue = "#2b2b2b", "#4f7fb0"
    wh = [pe.Stroke(linewidth=2.8, foreground="white"), pe.Normal()]

    def whisk(x, lo, hi, c, cap=0.06):
        if hi - lo < 0.012:
            return
        ax.plot([x, x], [lo, hi], color=c, lw=0.75, zorder=4.4, solid_capstyle="butt")
        for e in (lo, hi):
            ax.plot([x - cap, x + cap], [e, e], color=c, lw=0.75, zorder=4.4, solid_capstyle="butt")
    w = hard(table(p)); col, px = PIPE[p], PRIMARY4[p]
    grad = {10: best(w, [f"pgd_{px}"]), 50: best(w, [f"apgd_{px}"]), 1000: best(w, [f"pgd_{px}_many"])}
    t50 = twin_within(p, w, 50)
    rnd = {10: best(w, ["pgd_rand"]), 50: (*t50, "pgd_rand_many@50") if t50 else None, 1000: best(w, ["pgd_rand_many"])}
    draw = best(w, ["random_iid"])
    nes = best(w, ["nes"]) if nes else None
    tops = [v[2] for d in (grad, rnd) for v in d.values() if v is not None] + [v[2] for v in (draw, nes) if v]
    ymax, ticks = _nice_ylim(max(tops))
    pts = sorted((n, v) for n, v in rnd.items() if v is not None)          # the random twin
    if len(pts) > 1:
        xs = [_POS[n] for n, _ in pts]
        ax.fill_between(xs, [v[1] for _, v in pts], [v[2] for _, v in pts], color=lighten(blue, 0.78), lw=0, zorder=1.5)
        ax.plot(xs, [v[0] for _, v in pts], color=blue, lw=1.2, ls=(0, (2.6, 1.5)), zorder=2)
    else:
        for n, v in pts:
            whisk(_POS[n] - 0.14, v[1], v[2], _darken(blue, 0.25))
            ax.plot(_POS[n] - 0.14, v[0], "o", ms=4.2, mfc="white", mec=blue, mew=1.0, zorder=4.8)
    pts = sorted((n, v) for n, v in grad.items() if v is not None)         # the gradient attack
    xs = [_POS[n] for n, _ in pts]
    ln, = ax.plot(xs, [v[0] for _, v in pts], color=col, lw=1.8, zorder=3.2, solid_capstyle="round")
    ln.set_path_effects(wh)
    for x, (_, v) in zip(xs, pts):
        whisk(x, v[1], v[2], _darken(col, 0.25))
    ax.plot(xs, [v[0] for _, v in pts], "o", ms=4.4, color=col, mec="white", mew=0.6, zorder=4.6)
    if draw:                                                               # 1,000 independent draws
        whisk(_POS[1000] + _DRAW_DX, draw[1], draw[2], blue)
        ax.plot(_POS[1000] + _DRAW_DX, draw[0], "s", ms=4.0, color=blue, mec="white", mew=0.5, zorder=5)
    if nes:
        whisk(_POS[19], nes[1], nes[2], ink)
        ax.plot(_POS[19], nes[0], "^", ms=4.8, mfc="white", mec=ink, mew=1.0, zorder=5)
    ax.set_xlim(-0.25, 2.42)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["10", "50", "1,000"], fontsize=L_TICK)
    ax.set_ylim(0, ymax)
    ax.set_yticks(ticks); ax.set_yticklabels([f"{100 * t:.0f}" for t in ticks], fontsize=L_TICK)
    _clean_axes(ax)
    ax.tick_params(axis="both", pad=1.5)
    if xlabel:
        ax.set_xlabel("realized checks per clip", labelpad=1.2, fontsize=L_LAB)
    if ylabel:
        ax.set_ylabel("evaded at 1/255 (%)", labelpad=2, fontsize=L_LAB)
    _hdr(fig, ax, letter, PIPE_LABEL[p], f"{len(w)} clips", W, H, name_color=PIPE_INK[p], fs=L_HDR, sub_fs=L_SUB, dy=0.06)


def model_binned_panel(ax, edges=(-np.inf, -0.5, 0, 0.5, 1, np.inf)):
    """Fig. 2(d): the shifted-lottery fit, binned. The model_cells() grouped by their measured shift s; per bin the
    mean s and the mean reach beyond the twin (dz50, noise units) with a 90% bootstrap interval over cells; the model
    dz50 = s dashed, with a +-0.5 band; limits hug the bins. Returns the number of cells."""
    u = model_cells()
    b = pd.cut(u.s, list(edges), labels=False, right=False)
    rng = np.random.default_rng(0)
    pts = []
    for i in range(len(edges) - 1):
        v = u[b == i]
        if len(v) < 3:
            continue
        boot = v.dz50.to_numpy()[rng.integers(0, len(v), size=(2000, len(v)))].mean(1)
        pts.append((v.s.mean(), v.dz50.mean(), *np.quantile(boot, [0.05, 0.95])))
    xlo, xhi = min(p[0] for p in pts) - 0.30, max(p[0] for p in pts) + 0.75   # room on the right for the label
    ylo, yhi = min(p[2] for p in pts) - 0.25, max(p[3] for p in pts) + 0.25
    xend = max(p[0] for p in pts) + 0.20
    ax.fill_between((xlo, xhi), [xlo - 0.5, xhi - 0.5], [xlo + 0.5, xhi + 0.5], color="#e8ecf1", lw=0, zorder=0.5)
    ax.plot((xlo, xend), (xlo, xend), color="#7d858d", lw=1.0, ls=(0, (2.6, 1.5)), zorder=1)
    ax.plot((xlo, xhi), [0, 0], color="#cfd4d9", lw=0.6, zorder=0.6)
    for x, y, lo, hi in pts:
        ax.plot([x, x], [lo, hi], color=DARK, lw=0.9, zorder=3, solid_capstyle="butt")
        for e in (lo, hi):
            ax.plot([x - 0.05, x + 0.05], [e, e], color=DARK, lw=0.9, zorder=3)
        ax.plot(x, y, "o", ms=5.0, color=DARK, mec="white", mew=0.7, zorder=4)
    ax.text(xend + 0.06, xend, "model", fontsize=L_KEY, color="#5d6873", ha="left", va="center", zorder=6)
    ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi)
    ax.set_xticks([-1, 0, 1]); ax.set_xticklabels(["$-1$", "0", "1"], fontsize=L_TICK)
    ax.set_yticks([-1, 0, 1]); ax.set_yticklabels(["$-1$", "0", "1"], fontsize=L_TICK)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#9aa0a6"); ax.spines["bottom"].set_linewidth(0.6)
    ax.tick_params(axis="both", length=0, pad=1.5, colors="#555555")
    ax.set_xlabel("measured shift $s$ (noise units)", labelpad=1.2, fontsize=L_LAB)
    ax.set_ylabel("depth beyond the twin", labelpad=1, fontsize=L_LAB)
    return len(u)


def _lottery_legend(fig, pipes, extras, y=0.0, band=True):
    from matplotlib.legend_handler import HandlerTuple
    ink, blue = "#2b2b2b", "#4f7fb0"
    dots = tuple(Line2D([], [], color=PIPE[p], lw=0, marker="o", ms=4.4, mec="white", mew=0.5) for p in pipes)
    twin = ((Patch(facecolor=lighten(blue, 0.78), lw=0), Line2D([], [], color=blue, lw=1.2, ls=(0, (2.6, 1.5))))
            if band else Line2D([], [], color=blue, lw=1.2, ls=(0, (2.6, 1.5)), marker="o", ms=4.0, mfc="white", mew=1.0))
    handles = [dots, twin,
               Line2D([], [], color=blue, lw=0, marker="s", ms=4.0, mec="white", mew=0.5),
               Line2D([], [], color=ink, lw=0, marker="^", ms=4.8, mfc="white", mew=1.0),
               (Line2D([], [], color=ink, lw=0, marker="D", ms=4.0, mec="white", mew=0.5),
                Line2D([], [], color=ink, lw=0, marker="D", ms=3.8, mfc="white", mew=1.0))]
    names = ["gradient through the proxy", "random twin", "1,000 random draws", "NES", "keeps its gains (Square, SimBA)"]
    handles, names = (handles[:4], names[:4]) if extras else (handles[:3], names[:3])   # extras: NES
    hmap = {tuple: HandlerTuple(ndivide=None, pad=0.25)}
    if band:
        hmap[twin] = HandlerTuple(ndivide=1)                  # the band and its dashed centre, overlaid
    fig.legend(handles=handles, labels=names, handler_map=hmap,
               loc="lower center", ncol=len(names), frameon=False, fontsize=L_KEY, handlelength=2.2,
               columnspacing=1.6, handletextpad=0.4, bbox_to_anchor=(0.5, y), borderaxespad=0.05)


def fig_lottery_v3(out="lottery.pdf"):
    """Fig. 2 (author's pick, 2026-10-13): (a)-(c) the lottery only (gradient through the proxy, random twin, 1,000
    random draws), each panel's y-axis fitted to its data; (d) the model fit binned. Text at least 7 pt printed.
    NES, the searches and every cell: fig_lottery_full()."""
    W, H = 7.0, 1.68
    bot, top = 0.56, H - 0.24
    fig = plt.figure(figsize=(W, H))
    x0s, wd = (0.40, 1.98, 3.56), 1.30                    # each panel carries its own tick labels
    for k, p in enumerate(MV):
        ax = fig.add_axes([x0s[k] / W, bot / H, wd / W, (top - bot) / H])
        checks_panel(fig, ax, p, "abc"[k], W, H, ylabel=k == 0)
    ax = fig.add_axes([5.33 / W, bot / H, 1.62 / W, (top - bot) / H])
    n = model_binned_panel(ax)
    _hdr(fig, ax, "d", "Model fit", f"{n} cells, binned", W, H, fs=L_HDR, sub_fs=L_SUB, dy=0.06)
    _lottery_legend(fig, MV, extras=False)
    save(fig, out)
    return fig


def model_cells_panel(ax):
    """Fig. S3(e): every cell of the shifted-lottery fit (model_cells()): reach beyond the twin against the measured
    shift s, in the detector's colour (open: negated proxy), thin 90% whiskers; the model dz50 = s dashed with a
    +-0.5 band, labelled at its end. Only cells with a proxy have a shift, so NES and the searches are not here."""
    u = model_cells()
    xlo, xhi = float(u.s.min()) - 0.25, float(u.s.max()) + 0.75
    ylo, yhi = float(u.dz50.min()) - 0.45, float(u.dz50.max()) + 0.45
    xend = float(u.s.max()) + 0.15
    ax.fill_between((xlo, xhi), [xlo - 0.5, xhi - 0.5], [xlo + 0.5, xhi + 0.5], color="#e8ecf1", lw=0, zorder=0.5)
    ax.plot((xlo, xend), (xlo, xend), color="#7d858d", lw=1.0, ls=(0, (2.6, 1.5)), zorder=1)
    ax.plot((xlo, xhi), [0, 0], color="#cfd4d9", lw=0.6, zorder=0.6)
    for r in u.itertuples():
        ax.plot([r.s, r.s], [max(r.lo, ylo), min(r.hi, yhi)], color=lighten(PIPE[r.pipe], 0.62), lw=0.55, zorder=2,
                solid_capstyle="butt")
    for r in u.sort_values("pipe").itertuples():
        neg, col = "_neg_" in r.family, PIPE[r.pipe]
        ax.plot(r.s, r.dz50, "o", ms=4.0, mfc="white" if neg else col, mec=col if neg else "white",
                mew=1.0 if neg else 0.45, zorder=3)
    ax.text(xend + 0.06, xend, "model", fontsize=L_KEY, color="#5d6873", ha="left", va="center", zorder=6)
    ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi)
    ax.set_xticks([-1, 0, 1, 2]); ax.set_xticklabels(["$-1$", "0", "1", "2"], fontsize=L_TICK)
    ax.set_yticks([-2, -1, 0, 1, 2]); ax.set_yticklabels(["$-2$", "$-1$", "0", "1", "2"], fontsize=L_TICK)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#9aa0a6"); ax.spines["bottom"].set_linewidth(0.6)
    ax.tick_params(axis="both", length=0, pad=1.5, colors="#555555")
    ax.set_xlabel("measured shift $s$ (noise units)", labelpad=1.2, fontsize=L_LAB)
    ax.set_ylabel("depth beyond the twin (noise units)", labelpad=1, fontsize=L_LAB)
    return len(u)


def fig_lottery_full(out="lottery_full.pdf"):
    """Supplement Fig. S3: Fig. 2 in full. (a)-(d) the four motion-vector detectors in a 2 x 2 grid (each y-axis fitted
    to its data), with NES at its 19 checks; (e) every cell of the model fit as one large panel beside them, on one
    numeric axis. The searches are not on a checks axis (Tab. 2, Fig. 1f). Text at least 7 pt printed."""
    W, H = 7.0, 3.10
    fig = plt.figure(figsize=(W, H))
    four = MV + ("mv_mobile",)
    cw, ch = 1.52, 0.88                                     # checks panel width and height (in)
    cols, rows = (0.42, 2.26), (0.62, 1.88)                 # left edges; bottoms (lower row first)
    for k, p in enumerate(four):
        r, c = divmod(k, 2)
        ax = fig.add_axes([cols[c] / W, rows[1 - r] / H, cw / W, ch / H])
        checks_panel(fig, ax, p, "abcd"[k], W, H, ylabel=c == 0, nes=True, xlabel=r == 1)
    ax = fig.add_axes([4.48 / W, rows[0] / H, 2.46 / W, (rows[1] + ch - rows[0]) / H])
    n = model_cells_panel(ax)
    _hdr(fig, ax, "e", "Model fit", f"all {n} cells", W, H, fs=L_HDR, sub_fs=L_SUB, dy=0.06)
    _lottery_legend(fig, four, extras=True)
    save(fig, out)
    return fig


def composition(pipe: str, eps_levels: int = 1, ks=(1, 3, 10, 30, 100)):
    """X16: per k, the median over clips of realized / additive-predicted drop of the joint step along the
    top-k disjoint improving proposals (1 = the proposals add; ~0 = the joint step is a fresh draw)."""
    import json
    o = merged(f"pr_oracle_{pipe}")
    if o is None:
        return None
    o = o[o.dataset.isin(["gvb", "aigvd"])]
    if "eps_levels" in o:
        o = o[pd.to_numeric(o.eps_levels, errors="coerce").fillna(1) == eps_levels]
    ratios = {k: [] for k in ks}
    for r in o.itertuples():
        kk, js, jp = json.loads(r.ks), json.loads(r.joint_score), json.loads(r.joint_pred)
        for k in ks:
            k_eff = min(k, int(r.n_disjoint))
            if k_eff < 1 or k_eff not in kk:
                continue
            i = kk.index(k_eff)
            pred = r.clean_score - jp[i]
            if pred > 0:
                ratios[k].append((r.clean_score - js[i]) / pred)
    return {k: (np.median(v), np.quantile(v, .25), np.quantile(v, .75), len(v)) for k, v in ratios.items() if len(v) >= 5}


HEADROOM_PIPES = ("stream_mv", "mv_cnn", "mv_mobile", "codec_mv", "flow_ts")   # as Fig. 3's order, the control last
Z_EDGES, Z_LABELS = [-np.inf, 1, 2, 3, 4, 6, np.inf], ["<1", "1\u20132", "2\u20133", "3\u20134", "4\u20136", ">6"]


def headroom_curves(pipe: str, budget: int = 1):
    """Flagged clips still flagged at budget/255 per headroom bin, both benchmarks pooled, on the clips with a
    measured headroom: the standard gradient evaluation (FO, as Table 2 and Fig. 2: PGD and APGD through every proxy),
    1,000 random draws and all attacks. Returns ({curve: (bins, mean, lo, hi)} in %, number of clips); bins with fewer
    than 5 clips are left out. (Until 2026-11-03 GRAD was the main proxy alone, which the review flagged.)"""
    w = table(pipe).copy()
    w = w[w.z.notna()]
    w["GRAD"] = w["FO"]
    b = pd.cut(w.z, Z_EDGES, labels=False, right=False)
    out = {}
    for c in ("GRAD", "random_iid", "ALL"):
        if c not in w or w[c].notna().sum() < 10:
            continue
        xs, m, lo, hi = [], [], [], []
        for i in range(len(Z_LABELS)):
            v = w.loc[b == i, c].dropna()
            if len(v) >= 5:
                r = rate((v > budget).to_numpy(float))
                xs.append(i); m.append(100 * r[0]); lo.append(100 * r[1]); hi.append(100 * r[2])
        out[c] = tuple(np.array(a) for a in (xs, m, lo, hi))
    return out, len(w)


def headroom_panel(ax, pipe: str, ylab=True, fs=MIN_FS):
    """One panel of Fig. 3 in Fig. 2's encoding: the gradient evaluation (open dots, light line) over all attacks
    (filled), the gap hatched as the phantom, with capped 95% whiskers in the detector's dark tone; 1,000 random draws
    (squares) in the draws' steel blue of the lottery figure."""
    from matplotlib.patches import Polygon
    from matplotlib import patheffects as pe
    plt.rcParams["hatch.linewidth"] = 0.5
    cv, n = headroom_curves(pipe)
    col, blue = PIPE[pipe], "#4f7fb0"
    edge, dark = lighten(col, 0.1), _darken(col, 0.42)
    phantom = False
    if "GRAD" in cv and "ALL" in cv:
        (xg, mg, _, _), (xa, ma, _, _) = cv["GRAD"], cv["ALL"]
        xx = np.intersect1d(xg, xa)
        top, bot = mg[np.isin(xg, xx)], ma[np.isin(xa, xx)]
        phantom = bool(np.any(top - bot > 0.5))
        if phantom:
            ax.add_patch(Polygon(np.r_[np.c_[xx, top], np.c_[xx[::-1], bot[::-1]]], closed=True,
                                 facecolor=lighten(col, 0.86), edgecolor=edge, hatch="//////", lw=0, zorder=1))
    if "random_iid" in cv:
        xr, mr, _, _ = cv["random_iid"]
        ax.plot(xr, mr, color=blue, lw=0.9, marker="s", ms=3.2, mec="white", mew=0.5, zorder=3.0)
    for c, lc, mfc in (("GRAD", edge, "white"), ("ALL", col, col)):
        if c not in cv:
            continue
        x, m, lo, hi = cv[c]
        for xi, l, h in zip(x, lo, hi):
            if h - l > 1:
                ax.plot([xi, xi], [l, h], color=dark, lw=0.75, zorder=3.6, solid_capstyle="butt")
                for e in (l, h):
                    ax.plot([xi - 0.07, xi + 0.07], [e, e], color=dark, lw=0.75, zorder=3.6, solid_capstyle="butt")
        ax.plot(x, m, color=lc, lw=1.7, marker="o", ms=3.8, mfc=mfc, mec=lc if mfc == "white" else "white",
                mew=1.1 if mfc == "white" else 0.6, zorder=4, solid_capstyle="round")
    if not phantom:                                         # a control: the gradient evaluation already evades
        ax.text(2.5, 52, "no phantom", ha="center", va="center", fontsize=fs + 0.4, color="#8a9097", style="italic",
                path_effects=[pe.withStroke(linewidth=2.2, foreground="white")], zorder=6)
    ax.set_xlim(-0.4, len(Z_LABELS) - 0.6); ax.set_ylim(0, 104)
    ax.set_xticks(range(len(Z_LABELS))); ax.set_xticklabels(Z_LABELS, fontsize=fs - 0.6, color="#333333")
    ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels(["0", "", "50", "", "100"] if ylab else [], fontsize=fs)
    ax.tick_params(axis="x", length=0, pad=2.0); ax.tick_params(axis="y", length=0, pad=1.5, colors="#777777")
    ax.grid(axis="y", zorder=0, lw=0.4, color="#ececee")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#9aa0a6"); ax.spines["bottom"].set_linewidth(0.6)
    return n


def fig_headroom(out="headroom.pdf"):
    """Fig. 4 (author, 2026-11-03: every detector; replaces fig_zbins_v2 and the banner's STREAM-MV-only panel):
    flagged clips still flagged at 1/255 against their headroom z, one panel per motion-vector detector and the
    Flow-TS control (dotted divider), both benchmarks pooled, in Fig. 3's encoding."""
    W, H = 7.0, 1.78
    bot, top = 0.40, H - 0.40
    fig = plt.figure(figsize=(W, H))
    x0, wd, gap, extra = 0.36, 1.13, 0.21, 0.12
    for k, p in enumerate(HEADROOM_PIPES):
        xx = x0 + k * (wd + gap) + (extra if p == "flow_ts" else 0)
        ax = fig.add_axes([xx / W, bot / H, wd / W, (top - bot) / H])
        n = headroom_panel(ax, p, ylab=k == 0 or p == "flow_ts")
        if k == 0:
            ax.set_ylabel("still flagged at 1/255 (%)", fontsize=MIN_FS, labelpad=2)
        _hdr(fig, ax, "abcde"[k], PIPE_LABEL[p], f"{n} clips" + (", control" if p == "flow_ts" else ""), W, H,
             name_color=PIPE_INK[p], fs=L_HDR, sub_fs=L_SUB, dy=0.06)
    fig.text(0.5, 0.05, "headroom $z$ of the clip (noise units)", ha="center", fontsize=MIN_FS + 0.2, color="#333333")
    sep = x0 + 4 * (wd + gap) + extra / 2 - gap / 2
    fig.add_artist(plt.Line2D([sep / W] * 2, [0.25 / H, (top + 0.2) / H], color="#c9ced4", lw=0.6, ls=(0, (2, 2))))
    g, blue = "#6b6b6b", "#4f7fb0"
    hs = [Line2D([], [], color=lighten(g, 0.1), lw=1.7, marker="o", ms=3.8, mfc="white", mec=lighten(g, 0.1), mew=1.1),
          Line2D([], [], color=g, lw=1.7, marker="o", ms=3.8, mfc=g, mec="white", mew=0.6),
          Patch(facecolor=lighten(g, 0.86), edgecolor=lighten(g, 0.1), hatch="//////", lw=0),
          Line2D([], [], color=blue, lw=0.9, marker="s", ms=3.2, mec="white", mew=0.5)]
    fig.legend(hs, ["gradient evaluation", "all attacks", "phantom", "1,000 random draws"],
               loc="upper center", ncol=4, frameon=False, fontsize=L_KEY, bbox_to_anchor=(0.5, 1.0), handlelength=2.0,
               columnspacing=1.4, handletextpad=0.4, borderaxespad=0.05)
    save(fig, out)
    return fig


def _mech_data():
    """Numbers behind Fig. 5, computed once: (a) PGD at 10 checks along the proxy g, along -g and along random
    directions, (b) Square's proposals kept / each alone / dense draws, (c) composition per detector, (d) the
    mean number of motion vectors one patch changes, by location, for H.264 and MPEG-4 (raw, accumulated)."""
    if "mech" in _Q:
        return _Q["mech"]
    d = {}
    groups = [("stream_mv", "RAFT", "pgd_sflow", "pgd_neg_sflow"), ("codec_mv", "S3", "pgd_s3", "pgd_neg_s3"),
              ("mv_cnn", "S3Cal", "pgd_s3cal", "pgd_neg_s3cal"), ("mv_cnn", "RAFT", "pgd_flow", "pgd_neg_flow")]
    d["a"] = []
    for p, lab, fam, neg in groups:
        w = hard(table(p))
        vals = [None if (f is None or f not in w or w[f].notna().sum() < 5)
                else tuple(100 * q for q in rate((w[f].dropna() <= 1).to_numpy())) for f in (fam, neg, "pgd_rand")]
        d["a"].append((p, lab, vals))
    d["b"] = []
    for p in MV:
        a = merged(f"pr_accum_{p}")
        if a is None:
            d["b"].append((p, [None] * 3))
            continue
        z, _ = dispersion(p)
        a = a[a.dataset.isin(["gvb", "aigvd"])].drop_duplicates(["dataset", "clip_id"]).join(z, on=["dataset", "clip_id"])
        a = a[a.z >= Z_MIN]
        d["b"].append((p, [tuple(100 * q for q in rate(pd.to_numeric(a[c], errors="coerce").notna().to_numpy(float)))
                           for c in ("q_accum", "q_noaccept", "q_dense")]))
    d["c"] = {p: composition(p) for p in ("flow_ts", "clip_h264") + MV}
    # (d) in time order: earlier frames | same frame: before the patch (raster), in it, after it | later frames
    cats = ("n_earlier_frames", "n_upstream", "n_inside", "n_downstream", "n_later_frames")
    rng = np.random.default_rng(0)

    def boot(g, col, n=2000):                               # mean over patches, 95% interval resampling clips
        per = g.groupby(["dataset", "clip_id"])[col].agg(["sum", "count"])
        sm, ct = per["sum"].to_numpy(float), per["count"].to_numpy(float)
        idx = rng.integers(0, len(sm), (n, len(sm)))
        bm = sm[idx].sum(1) / ct[idx].sum(1)
        return sm.sum() / ct.sum(), float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))
    d["d"] = []
    f = merged("pr_footprint")
    if f is not None:
        g = f[(f.config == "c1") & f.dataset.isin(["gvb", "aigvd"])]
        d["d"].append(("H.264", [boot(g, c) for c in cats]))
    f4 = merged("pr_footprint_mpeg4")
    if f4 is not None:
        f4 = f4[f4.dataset.isin(["gvb", "aigvd"])]
        for lab, cfg in (("MPEG-4", "mpeg4_raw"), ("MPEG-4 acc.", "mpeg4_acc")):
            g = f4[f4.config == cfg]
            d["d"].append((lab, [boot(g, c) for c in cats]))
    _Q["mech"] = d
    return d


def _mech_bars():
    """Shared drawing helpers of Fig. 3 and the footprint figure (rounded bars, capped whiskers)."""
    from matplotlib.patches import PathPatch

    def radii(ax, rpt=1.4):
        fig = ax.figure
        pos = ax.get_position()
        win, hin = pos.width * fig.get_figwidth(), pos.height * fig.get_figheight()
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        return rpt / 72 * (x1 - x0) / win, rpt / 72 * (y1 - y0) / hin

    def bar(ax, x, bw, v, kind, col, base=0.0):
        rx, ry = radii(ax)
        if v is None or v - base <= 1e-9:
            return
        if kind in ("solid", "tint"):
            fc = col if kind == "solid" else lighten(col, 0.5)
            ax.add_patch(PathPatch(_top_rounded(x - bw / 2, x + bw / 2, base, v, rx, ry), facecolor=fc, lw=0, zorder=2))
        else:                                               # open: white body, coloured outline (no bottom edge)
            ax.add_patch(PathPatch(_top_rounded(x - bw / 2, x + bw / 2, base, v, rx, ry), facecolor="white", lw=0,
                                   zorder=2))
            ax.add_patch(PathPatch(_top_rounded(x - bw / 2 + 0.008, x + bw / 2 - 0.008, base, v, rx, ry, closed=False),
                                   facecolor="none", edgecolor=col, lw=1.0, zorder=2.5))

    def whisk(ax, x, lo, hi, c, half, minspan=0.2):
        if hi - lo < minspan:
            return
        ax.plot([x, x], [lo, hi], color=c, lw=0.8, zorder=6, solid_capstyle="butt")
        for e in (lo, hi):
            ax.plot([x - half, x + half], [e, e], color=c, lw=0.8, zorder=6, solid_capstyle="butt")
    return bar, whisk


def fig_mechanism_v3(out="mechanism.pdf"):
    """Fig. 3 (2026-10-14, author: readable text, less clutter): (a) the direction test, PGD with 10 checks along the
    main proxy g, along -g and along random directions, for each motion-vector detector's main proxy; (b) keeping,
    Square's 1,000 proposals kept / each applied alone / dense random draws; (c) adding up, the realized drop of one
    joint step along the k best proposals over the sum of their single drops. The footprint of one patch (former
    panel d) is fig_footprint() in the supplement, and MV-CNN's RAFT proxy is in Tab. S-directions. Bars rounded,
    capped 95% whiskers in the detector's dark tone, steel blue for random; neutral grey key swatches (as Fig. 1f).
    Every label at least 7.2 pt printed."""
    from matplotlib import patheffects as pe
    from matplotlib.legend_handler import HandlerBase
    d = _mech_data()
    bar, whisk = _mech_bars()
    ink, grey, blue, h264 = "#2b2b2b", "#6f757b", "#4f7fb0", "#646b73"
    W, H = 7.0, 1.92
    band = 0.20                                             # key band between header and plot
    top, bot = H - 0.24 - band, 0.50
    fig = plt.figure(figsize=(W, H))
    axes = lambda x0, w: fig.add_axes([x0 / W, bot / H, w / W, (top - bot) / H])
    bw, gap = 0.22, 0.06

    def names(ax, labels):
        for i, (t, c, sub) in enumerate(labels):
            ax.text(i, -0.05, t, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=L_TICK, color=c)
            if sub:
                ax.text(i, -0.19, sub, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=L_TICK,
                        color=grey)

    def grouped(ax, rows):
        for i, (p, vals) in enumerate(rows):
            col, dark = PIPE[p], _darken(PIPE[p], 0.42)
            for j, (v, kind) in enumerate(zip(vals, ("solid", "open", "steel"))):
                x = i + (j - 1) * (bw + gap)
                if v is None:
                    continue
                c = blue if kind == "steel" else col
                bar(ax, x, bw, v[0], "solid" if kind == "steel" else kind, c)
                whisk(ax, x, v[1], v[2], _darken(blue, 0.3) if kind == "steel" else dark, bw * 0.2)
                if v[0] < 0.4:
                    ax.text(x, 0.0, "0", ha="center", va="bottom", fontsize=L_TICK, color=dark, zorder=7)

    def ylim_fit(rows, step):
        hi = max(v[2] for _, vals in rows for v in vals if v is not None)
        ymax = step * np.ceil((hi + 0.5) / step)
        return ymax, list(np.arange(0, ymax + 1e-9, step))

    # ---------------- (a) direction test: each detector's main proxy (MV-CNN's RAFT proxy: Tab. S-directions)
    rows_a = [(p, lab, vals) for p, lab, vals in d["a"] if not (p == "mv_cnn" and lab == "RAFT")]
    ax = axes(0.40, 1.80)
    ymax, ticks = ylim_fit([(p, v) for p, _, v in rows_a], 10)
    ax.set_xlim(-0.5, len(rows_a) - 0.5); ax.set_ylim(0, ymax)
    grouped(ax, [(p, vals) for p, _, vals in rows_a])
    names(ax, [(PIPE_LABEL[p], PIPE_INK[p], lab) for p, lab, _ in rows_a])
    ax.set_xticks([]); ax.set_yticks(ticks); ax.set_yticklabels([f"{t:.0f}" for t in ticks], fontsize=L_TICK)
    _clean_axes(ax)
    ax.set_ylabel("evaded at 1/255 (%)", labelpad=2, fontsize=L_LAB)
    ax_a = ax
    # ---------------- (b) keeping
    ax = axes(2.66, 1.72)
    ymax, ticks = ylim_fit(d["b"], 25)
    ax.set_xlim(-0.5, len(d["b"]) - 0.5); ax.set_ylim(0, ymax)
    grouped(ax, d["b"])
    names(ax, [(PIPE_LABEL[p], PIPE_INK[p], None) for p, _ in d["b"]])
    ax.set_xticks([]); ax.set_yticks(ticks); ax.set_yticklabels([f"{t:.0f}" for t in ticks], fontsize=L_TICK)
    _clean_axes(ax)
    ax.set_ylabel("evaded (%)", labelpad=2, fontsize=L_LAB)
    ax_b = ax
    # ---------------- (c) adding up (log axes separate the three lines behind H.264)
    ax = axes(4.92, 1.28)
    ends, flo = {}, 0.003
    for p in ("flow_ts", "codec_mv", "mv_cnn", "stream_mv", "clip_h264"):   # the H.264 control drawn last, on top
        c = d["c"].get(p)
        if not c:
            continue
        ks = sorted(c)
        ctl, col = p in ("flow_ts", "clip_h264"), PIPE[p]
        ax.fill_between(ks, [max(c[k][1], flo) for k in ks], [c[k][2] for k in ks], color=col, alpha=0.08, lw=0, zorder=2)
        z = 4.6 if p == "clip_h264" else 3
        ln, = ax.plot(ks, [c[k][0] for k in ks], color=col, lw=1.5, ls=(0, (2.6, 1.4)) if ctl else "-", zorder=z,
                      solid_capstyle="round")
        if not ctl:
            ln.set_path_effects([pe.Stroke(linewidth=2.8, foreground="white"), pe.Normal()])
        ax.plot(ks, [c[k][0] for k in ks], ls="", marker="o", ms=3.8, mfc="white" if ctl else col,
                mec=col if ctl else "white", mew=1.0 if ctl else 0.5, zorder=z + 1, clip_on=False)
        ends[p] = c[max(ks)][0]
    ax.set_xscale("log"); ax.set_xlim(0.8, 130); ax.minorticks_off()
    ax.set_xticks([1, 10, 100]); ax.set_xticklabels(["1", "10", "100"], fontsize=L_TICK)
    ax.set_yscale("log"); ax.set_ylim(flo, 1.0); ax.minorticks_off()
    ax.set_yticks([0.01, 0.1, 1]); ax.set_yticklabels([".01", ".1", "1"], fontsize=L_TICK)
    _clean_axes(ax)
    ax.set_xlabel("improving proposals $k$", labelpad=1.2, fontsize=L_LAB)
    ax.set_ylabel("realized / summed drop", labelpad=2, fontsize=L_LAB)
    tr = ax.get_yaxis_transform()
    lx = 1.04                                               # the codec each line sits behind, at its right end
    if "flow_ts" in ends:
        ax.text(lx, ends["flow_ts"], "no codec", transform=tr, ha="left", va="center", fontsize=L_KEY,
                color=PIPE_INK["flow_ts"], clip_on=False)
    if "stream_mv" in ends:
        ax.text(lx, ends["stream_mv"], "MPEG-4", transform=tr, ha="left", va="center", fontsize=L_KEY,
                color=PIPE_INK["stream_mv"], clip_on=False)
    lows = [ends[p] for p in ("codec_mv", "mv_cnn", "clip_h264") if p in ends]
    if lows:                                                # a thin bracket groups the three ends behind H.264
        y0b, y1b = min(lows) * 0.85, max(lows) * 1.15
        xb = 1.035
        ax.plot([xb, xb + 0.03, xb + 0.03, xb], [y0b, y0b, y1b, y1b], transform=tr, color=h264, lw=0.7,
                clip_on=False, solid_capstyle="butt")
        ax.text(xb + 0.07, np.sqrt(y0b * y1b), "H.264", transform=tr, ha="left", va="center", fontsize=L_KEY,
                color=h264, clip_on=False)
    ax_c = ax
    for axx, letter, name, sub in ((ax_a, "a", "Direction", "PGD, 10 checks"), (ax_b, "b", "Keeping", "Square, 1,000 proposals"),
                                   (ax_c, "c", "Adding up", "one joint step")):
        _hdr(fig, axx, letter, name, sub, W, H, dy=band + 0.06, fs=L_HDR, sub_fs=L_SUB)

    class LineHandler(HandlerBase):                         # a dashed control line with an open marker
        def create_artists(self, legend, h, xd, yd, w, hh, fs, trans):
            lc = h[2]
            y = -yd + hh / 2
            xs = [-xd + 0.5, -xd + 0.27 * w, np.nan, -xd + 0.73 * w, -xd + w - 0.5]
            ln = Line2D(xs, [y, y, np.nan, y, y], color=lc, lw=1.3, transform=trans, solid_capstyle="butt")
            mk = Line2D([-xd + w / 2], [y], marker="o", ms=3.4, color=lc, mfc="white", mec=lc, mew=0.9, ls="",
                        transform=trans)
            return [ln, mk]
    g = "#6b6b6b"                                           # neutral swatches: the bars' style, not a detector
    keys = ((ax_a, [Patch(facecolor=g, lw=0), Patch(facecolor="white", edgecolor=g, lw=1.0), Patch(facecolor=blue, lw=0)],
             ["proxy $g$", "$-g$", "random twin"], {}),
            (ax_b, [Patch(facecolor=g, lw=0), Patch(facecolor="white", edgecolor=g, lw=1.0), Patch(facecolor=blue, lw=0)],
             ["kept", "not kept", "random draws"], {}),
            (ax_c, [(None, None, PIPE["flow_ts"]), (None, None, PIPE["clip_h264"])], ["Flow-TS", "CLIP-LP◦H.264"],
             {tuple: LineHandler()}))
    for axx, hs, ls, hm in keys:
        pos = axx.get_position()
        cx = (pos.x0 + pos.x1) / 2 if axx is not ax_c else (pos.x0 + pos.x1 + 0.45 / W) / 2
        fig.legend(handles=hs, labels=ls, loc="center", bbox_to_anchor=(cx, (top + band * 0.55) / H), ncol=len(ls),
                   frameon=False, fontsize=L_KEY, handler_map=hm, handlelength=1.4 if axx is ax_c else 0.9,
                   handleheight=0.75, handletextpad=0.35, columnspacing=0.9, borderaxespad=0.0)
    save(fig, out)
    return fig


def fig_footprint(out="footprint.pdf"):
    """Supplement figure (was Fig. 3d): the mean number of motion vectors one +-1-level 32 x 32 patch changes, by
    location in time order (earlier frames | the same frame before the patch, in it, after it | later frames), for
    H.264 and MPEG-4 Part 2 (raw, and accumulated as STREAM-MV reads it); bars on log10 values, 95% intervals
    resampling clips. Column width; text at least 7.2 pt printed."""
    d = _mech_data()
    bar, whisk = _mech_bars()
    grey, h264 = "#6f757b", "#646b73"
    W, H = 3.30, 1.62                                       # no header: the caption names the figure
    band = 0.20
    top, bot = H - 0.04 - band, 0.50
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.48 / W, bot / H, (W - 0.52) / W, (top - bot) / H])
    lo10 = np.log10(0.3)
    series = d["d"]
    vmax = max(max(v[2] for v in vals) for _, vals in series) if series else 1000
    xs_g = (0.0, 1.15, 2.15, 3.15, 4.3)
    ax.set_xlim(-0.5, 4.8); ax.set_ylim(lo10, max(3.0, np.log10(vmax) + 0.05))
    cols = {"H.264": (h264, "solid"), "MPEG-4": (PIPE["stream_mv"], "tint"), "MPEG-4 acc.": (PIPE["stream_mv"], "solid")}
    n = len(series)
    bwd, gp = 0.25, 0.035
    zeros = {}
    for j, (lab, vals) in enumerate(series):
        col, kind = cols[lab]
        dark = _darken(col, 0.55 if lab == "H.264" else 0.35)
        for i, (m, lo, hi) in enumerate(vals):
            x = xs_g[i] + (j - (n - 1) / 2) * (bwd + gp)
            if not np.isfinite(m) or m < 0.05:
                ax.plot([x - bwd / 2, x + bwd / 2], [lo10 + 0.025] * 2, color=col, lw=1.4, solid_capstyle="butt",
                        zorder=3, clip_on=False)
                zeros.setdefault(i, []).append((x, dark))
                continue
            bar(ax, x, bwd, np.log10(m), kind, col, base=lo10)
            whisk(ax, x, np.log10(max(lo, 0.3)), np.log10(hi), dark, bwd * 0.22, minspan=0.01)
    for i, pts in zeros.items():
        ax.text(np.mean([p[0] for p in pts]), lo10 + 0.09, "0", ha="center", va="bottom", fontsize=L_TICK,
                color=pts[-1][1], zorder=7)
    xt = ax.get_xaxis_transform()
    r1, r2 = -0.05, -0.19
    for x, t in ((xs_g[0], "earlier"), (xs_g[1], "before"), (xs_g[2], "patch"), (xs_g[3], "after"), (xs_g[4], "later")):
        ax.text(x, r1, t, transform=xt, ha="center", va="top", fontsize=L_TICK, color="#3d3d3d")
    for x in (xs_g[0], xs_g[4]):
        ax.text(x, r2, "frames", transform=xt, ha="center", va="top", fontsize=L_TICK, color="#3d3d3d")
    sf = ax.text(xs_g[2], r2, "same frame", transform=xt, ha="center", va="top", fontsize=L_TICK, color=grey)
    fig.canvas.draw()
    bb = sf.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transData.inverted())
    yl = r2 - 0.05
    for xa, xb in ((xs_g[1] - 0.42, bb.x0 - 0.08), (bb.x1 + 0.08, xs_g[3] + 0.42)):
        ax.plot([xa, xb], [yl, yl], transform=xt, color="#b9bec4", lw=0.6, clip_on=False, solid_capstyle="butt")
    for xa in (xs_g[1] - 0.42, xs_g[3] + 0.42):
        ax.plot([xa, xa], [yl, yl + 0.045], transform=xt, color="#b9bec4", lw=0.6, clip_on=False, solid_capstyle="butt")
    ax.set_xticks([])
    ax.set_yticks([0, 1, 2, 3]); ax.set_yticklabels(["1", "10", "100", "1,000"], fontsize=L_TICK)
    _clean_axes(ax)
    ax.set_ylabel("changed vectors", labelpad=2, fontsize=L_LAB)
    hs = [Patch(facecolor=h264, lw=0), Patch(facecolor=lighten(PIPE["stream_mv"], 0.5), lw=0),
          Patch(facecolor=PIPE["stream_mv"], lw=0)]
    pos = ax.get_position()
    fig.legend(handles=hs, labels=["H.264", "MPEG-4 Part 2", "accumulated"], loc="center",
               bbox_to_anchor=((pos.x0 + pos.x1) / 2, (top + band * 0.55) / H), ncol=3, frameon=False, fontsize=L_KEY,
               handlelength=0.9, handleheight=0.75, handletextpad=0.35, columnspacing=0.8, borderaxespad=0.0)
    save(fig, out)
    return fig


if __name__ == "__main__":
    os.chdir(ROOT)
    for f in (fig_lottery_v3, fig_lottery_full, fig_mechanism_v3, fig_footprint, fig_headroom):
        try:
            f()
        except Exception as e:
            import traceback
            print(f"skip {f.__name__}: {type(e).__name__}: {e}")
            traceback.print_exc(limit=4)
