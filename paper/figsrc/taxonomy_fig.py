#!/usr/bin/env python3
"""Fig. 2: pipeline classes and what they leave a first-order attacker, on real clips.

(a) the three pipeline classes, f = h . phi . S . Q, with the first-order signal each one leaves and the
detectors that belong to it; (b) CLIP-LP and (c) Codec-MV realized score slices around a flagged clip of
median margin (the data of results/pr_landscape, drawn by real_figs.slice_panel); one shared key.
Same design language as Fig. 1 (tab headers, faint frames, palette of style.py).

    python paper/figsrc/taxonomy_fig.py        # writes paper/fig/taxonomy.pdf
Design choices (2026-10-07, with the author): panel (a) is the original schematic with plain-language
signals and a colour key (TEXTS["X1"], legend "C3"); headers "H1" (bold letter and title, regular tag); key "K2"
(marks labelled inside (b), colour bar below). Explored alternatives: archive/paper/figsrc_fig2_candidates_2026-10-07/.
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import MIN_FS, PIPE, PIPE_INK, PIPE_LABEL, ROOT, SCORE_CMAP, lighten, plt, save  # noqa: E402
import real_figs as rf  # noqa: E402

INK, GREY = "#262626", "#666666"
OK, NO = "#2e7d32", "#b3261e"
def frame(fig, x0, y0, x1, y1, W, H):
    fig.add_artist(FancyBboxPatch((x0 / W, y0 / H), (x1 - x0) / W, (y1 - y0) / H, transform=fig.transFigure,
                                  boxstyle="square,pad=0", fc="none", ec="#d3d7dc", lw=0.6, zorder=-5))


TEXTS = {   # panel (a) wording variants: column heads, signal head, the three signals, legend line
    "X0": (("8-bit", r"stage $S$", "features", "readout"), "first-order signal",
           (r"exact $\nabla f$", r"BPDA, $g=\mathrm{id}$", r"BPDA, learned $g$"),
           r"$E$: H.264 encode     $D$: decode to pixels     $P$: read motion vectors"),
    "X1": (("8-bit", r"stage $S$", "features", "readout"), "attacker's gradient",
           ("exact", "identity proxy", "approximate proxy"),     # the main motion-vector proxies are not learned
           r"$E$ H.264 encoder  $\cdot$  $D$ decoder  $\cdot$  $P$ motion-vector parser"),
    "X2": (("8-bit", r"stage $S$", "features", "readout"), "attacker's gradient",
           (r"exact $\nabla f$", "BPDA, identity", "BPDA, learned proxy"),
           r"$E$ H.264 encoder  $\cdot$  $D$ decoder  $\cdot$  $P$ motion-vector parser"),
    "X3": (("", r"stage $S$", "", ""), "attacker's gradient",
           ("exact", "identity proxy", "learned proxy"),
           r"$E$ H.264 encoder  $\cdot$  $D$ decoder  $\cdot$  $P$ motion-vector parser"),
}


def panel_a_original(fig, x0, y0, w, h, W, H, dy=0.47, text=None, leg=None):
    """Panel (a), the original schematic (paper/figsrc/pipeline_schematic.py), polished: the three classes as
    Q -> S -> phi -> h -> f chains with lighter arrows that stop short of the boxes, the first-order signal, and
    the E/D/P legend; column heads and legend at the paper's minimum type size."""
    import pipeline_schematic as ps
    ax = fig.add_axes([x0 / W, y0 / H, w / W, h / H])
    leg = leg or os.environ.get("FIG2LEG", "C3")
    form = os.environ.get("FIG2AF", "T")                   # where the formula f = h.phi.S.Q goes: B below, T on top
    extra = (0.25 if leg == "C2" else 0.0) + (0.26 if form == "B" else 0.0)
    top = 0.44 + (0.26 if form == "T" else 0.0)
    ax.set_xlim(-0.95, 9.75); ax.set_ylim(-2 * dy - 0.50 - extra, top); ax.axis("off")
    ftxt = r"$f = h\circ\phi\circ S\circ Q$"
    if form == "T":
        ax.text((-0.95 + 9.75) / 2, 0.60, ftxt, ha="center", va="center", fontsize=7.4, color=GREY)
    ink, grey = "#262626", "#5f5f5f"

    def arrow(xa, xb, y):
        ax.annotate("", xy=(xb - 0.03, y), xytext=(xa + 0.02, y), zorder=1,
                    arrowprops=dict(arrowstyle="-|>", lw=0.6, color=ink, shrinkA=0, shrinkB=0, mutation_scale=4.6))
    xs_sig = 6.9
    heads, sig_head, signals, legend = TEXTS[text or os.environ.get("FIG2TXT", "X1")]
    for key, x in ps.COLS.items():
        t = heads[list(ps.COLS).index(key)]
        if t:
            ax.text(x, 0.335, t, ha="center", va="center", fontsize=MIN_FS + 0.4, color=grey)
    ax.text(xs_sig - 0.12, 0.335, sig_head, ha="left", va="center", fontsize=MIN_FS + 0.4, color=grey)
    for i, (label, stage, fill, signal, ok) in enumerate(ps.ROWS):
        y = -i * dy
        ax.text(1.55, y, label, ha="right", va="center", fontsize=7.4, color=ink)
        for key, x in ps.COLS.items():
            ax.add_patch(FancyBboxPatch((x - ps.W / 2, y - ps.H / 2), ps.W, ps.H, boxstyle="round,pad=0,rounding_size=0.05",
                                        lw=0.65, ec=ink, fc=fill if key == "S" else "white", zorder=2))
            ax.text(x, y, stage if key == "S" else ps.TEXT[key], ha="center", va="center", color=ink, zorder=3,
                    fontsize=7.4 if (key == "S" and stage != r"$\mathrm{id}$") else 7.6)
        keys = list(ps.COLS)
        for a, b in zip(keys, keys[1:]):
            arrow(ps.COLS[a] + ps.W / 2, ps.COLS[b] - ps.W / 2, y)
        arrow(ps.COLS["h"] + ps.W / 2, ps.COLS["h"] + ps.W / 2 + ps.GAP, y)
        ax.text(ps.COLS["h"] + ps.W / 2 + ps.GAP + 0.04, y, r"$f$", ha="left", va="center", fontsize=7.4, color=ink)
        ax.text(xs_sig, y, "\u2713" if ok else "\u2717", ha="center", va="center", fontfamily="DejaVu Sans",
                color="#2e7d32" if ok else "#c0392b", fontsize=7.8)
        ax.text(xs_sig + 0.30, y, signals[i], ha="left", va="center", fontsize=7.4, color=ink)
    yl = -2 * dy - 0.385
    if form == "B":                                         # the formula between the chains and the colour key
        ax.text((-0.95 + 9.75) / 2, yl, ftxt, ha="center", va="center", fontsize=7.4, color=GREY)
        yl -= 0.26
    r = fig.canvas.get_renderer()

    def swatch_line(y, entries):
        """Centred line of (fill colour, text) entries, each a small stage-box swatch then its text."""
        sw, sh, tg, sep = 0.30, 0.20, 0.10, 0.45
        widths = []
        for _, t in entries:
            p = ax.text(0, y, t, fontsize=MIN_FS); fig.canvas.draw()
            bb = p.get_window_extent(r).transformed(ax.transData.inverted()); widths.append(bb.x1 - bb.x0); p.remove()
        total = sum(sw + tg + wd for wd in widths) + sep * (len(entries) - 1)
        x = (-0.95 + 9.75) / 2 - total / 2
        for (fc, t), wd in zip(entries, widths):
            ax.add_patch(FancyBboxPatch((x, y - sh / 2), sw, sh, boxstyle="round,pad=0,rounding_size=0.04", lw=0.6,
                                        ec=ink, fc=fc, zorder=2))
            ax.text(x + sw + tg, y, t, ha="left", va="center", fontsize=MIN_FS + 0.4, color=grey)
            x += sw + tg + wd + sep
    if leg == "C3":                                         # colour key only; the caption defines E, D, P
        swatch_line(yl, (("white", "differentiable"), ("#e8e8e8", "returns to pixels"), ("#f6d5d1", "leaves pixels")))
    elif leg == "C1":                                       # colours and symbols in one line
        swatch_line(yl, (("#e8e8e8", r"$D\circ E$: H.264 encode, decode"),
                         ("#f6d5d1", r"$P\circ E$: H.264 encode, read motion vectors")))
    else:
        ax.text((ps.COLS["Q"] + ps.COLS["h"]) / 2, yl, legend, ha="center", va="center", fontsize=MIN_FS + 0.4, color=grey)
        if leg == "C2":
            swatch_line(yl - 0.25, (("white", "differentiable"), ("#e8e8e8", "returns to pixels"),
                                    ("#f6d5d1", "leaves pixels")))
    return ax


def hdr(fig, style, x, w, rule_y, letter, title, tag, color, W, H, fs=7.8, center=False):
    """Panel header. T: Fig. 1's tab header; H1: classic bold (letter) and title, tag after a colon;
    H2: bold (letter) and title over a grey hairline, tag right-aligned in grey; H3: bold (letter), the title in
    the panel's colour, tag after a grey dot, no rule."""
    if style == "T":
        rf.header(fig, x, w, rule_y, letter, title, tag, accent=color, W=W, H=H, fs=fs)
        return
    r = fig.canvas.get_renderer()
    base = rule_y + 0.035
    def put(xx, t, **kw):
        a = fig.text(xx / W, base / H, t, ha="left", va="baseline", fontsize=kw.pop("size", fs), **kw)
        fig.canvas.draw()
        return a.get_window_extent(r).x1 / fig.dpi
    if style == "H1":                                       # bold letter and title, the tag in regular weight
        sub = os.environ.get("FIG2ASUB", "F2") if letter == "a" else None
        sep = ("  " if letter == "a" else ": ")
        parts = [fig.text(x / W, base / H, rf"$\mathbf{{({letter})}}$", ha="left", va="baseline", fontsize=fs, color=INK),
                 fig.text(x / W, base / H, title, ha="left", va="baseline", fontsize=fs, color=INK, fontweight="bold")]
        if sub is None or sub == "F0":
            parts.append(fig.text(x / W, base / H, sep + tag, ha="left", va="baseline", fontsize=fs,
                                  color=GREY if letter == "a" else INK))
        elif sub == "F1":                                   # the formula right-aligned at the panel's edge
            fig.text((x + w) / W, base / H, tag, ha="right", va="baseline", fontsize=fs - 0.4, color=GREY)
        elif sub == "F3":                                   # the formula under the title, centred, on the column-head line
            fig.text((x + w / 2) / W, (base - 0.12) / H, tag, ha="center", va="baseline", fontsize=fs - 0.6, color=GREY)
        fig.canvas.draw()
        widths = [p.get_window_extent(r).width / fig.dpi for p in parts]
        gaps = [0.03, 0.0][:len(parts) - 1]
        total = sum(widths) + sum(gaps)
        xx = x + (w - total) / 2 if center else x
        for p, wd, g in zip(parts, widths, gaps + [0.0]):   # F2: no formula (Eq. 1 and the caption give it)
            p.set_x(xx / W)
            xx += wd + g
    elif style == "H2":
        put(x, rf"$\mathbf{{({letter})}}$ {title}", color=INK)
        fig.text((x + w) / W, base / H, tag, ha="right", va="baseline", fontsize=7.4, color=GREY)
        fig.add_artist(plt.Line2D([x / W, (x + w) / W], [(rule_y + 0.005) / H] * 2, color="#c9cdd2", lw=0.6))
    else:
        xe = put(x, rf"$\mathbf{{({letter})}}$", color=INK)
        xe = put(xe + 0.035, title, color=color if letter != "a" else INK)
        if letter == "a":
            fig.text((x + w) / W, base / H, tag, ha="right", va="baseline", fontsize=7.4, color=GREY)
        else:
            put(xe + 0.03, f"\u00b7 {tag}", color=GREY, size=7.4)


def colour_key(fig, ax, W, yc, style="G1", fs=MIN_FS + 0.1, bw=1.55, cx=None):
    """Custom score colour key on one line (inches, in the key axes ax). G1: a rounded gradient pill with a crisp
    threshold tick, labels at its ends; G2: two pills split at the threshold, the gap marking tau; G3: discrete
    rounded swatches like the map's tiles, darker away from the threshold."""
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.path import Path
    r = fig.canvas.get_renderer()
    def width(t, size=fs):
        p = ax.text(0, yc, t, fontsize=size); fig.canvas.draw()
        bb = p.get_window_extent(r).transformed(ax.transData.inverted()); p.remove(); return bb.x1 - bb.x0
    hb = 0.062                                              # bar height (in)
    lw_, rw_ = width("evades"), width("detected")
    tg = 0.06
    total = lw_ + tg + bw + tg + rw_
    x0 = (W / 2 if cx is None else cx) - total / 2 + lw_ + tg
    x1 = x0 + bw
    ink = "#333333"
    ax.text(x0 - tg, yc, "evades", ha="right", va="center", fontsize=fs, color="#1f4e8c")
    ax.text(x1 + tg, yc, "detected", ha="left", va="center", fontsize=fs, color="#9e1b1b")
    def pill(xa, xb, cmap_lo, cmap_hi):
        box = FancyBboxPatch((xa, yc - hb / 2), xb - xa, hb, boxstyle=f"round,pad=0,rounding_size={hb / 2}",
                             fc="none", ec="none", zorder=2)
        ax.add_patch(box)
        im = ax.imshow(np.linspace(cmap_lo, cmap_hi, 256)[None, :], cmap=SCORE_CMAP, vmin=0, vmax=1, aspect="auto",
                       extent=(xa, xb, yc - hb / 2, yc + hb / 2), zorder=1, interpolation="bilinear")
        im.set_clip_path(box)
    xm = (x0 + x1) / 2
    if style in ("S1", "S2", "S3"):                       # G1 with a stroke, customised
        pill(x0, x1, 0, 1)
        ax.add_patch(FancyBboxPatch((x0, yc - hb / 2), x1 - x0, hb, boxstyle=f"round,pad=0,rounding_size={hb / 2}",
                                    fc="none", ec="#333333", lw=0.55, zorder=3))
        ax.plot([xm, xm], [yc - hb / 2, yc + hb / 2], color="white", lw=1.4, solid_capstyle="butt", zorder=3.5)
        ax.plot([xm, xm], [yc - hb / 2 - 0.026, yc + hb / 2 + 0.026], color=ink, lw=0.8, solid_capstyle="butt", zorder=4)
        if style == "S2":                                   # outward chevrons: further out = more evasive / more detected
            for xe, sgn, col in ((x0, -1, "#1f4e8c"), (x1, 1, "#9e1b1b")):
                cx = xe + sgn * 0.035
                ax.plot([cx - sgn * 0.012, cx + sgn * 0.010, cx - sgn * 0.012], [yc + 0.022, yc, yc - 0.022], color=col,
                        lw=0.9, solid_joinstyle="miter", solid_capstyle="butt", zorder=4)
            for t in ax.texts[-2:]:
                x_, y_ = t.get_position()
                t.set_position((x_ + (-0.04 if t.get_ha() == "right" else 0.04), y_))
        if style == "S3":                                   # a ruler: minor ticks along the bar, tau in a small tag
            for f_ in np.linspace(0, 1, 9)[1:-1]:
                if abs(f_ - 0.5) < 1e-6:
                    continue
                xt = x0 + f_ * (x1 - x0)
                ax.plot([xt, xt], [yc - hb / 2 - 0.016, yc - hb / 2 - 0.004], color="#666666", lw=0.5, zorder=4)
            ax.text(xm, yc - hb / 2 - 0.05, r"$\tau$", ha="center", va="top", fontsize=fs + 0.2, color="white", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.16,rounding_size=0.35", fc="#2b2b2b", ec="none"))
        else:
            ax.text(xm, yc - hb / 2 - 0.03, r"$\tau$", ha="center", va="top", fontsize=fs + 0.3, color=ink)
    elif style == "G1":
        pill(x0, x1, 0, 1)
        ax.plot([xm, xm], [yc - hb / 2 - 0.022, yc + hb / 2 + 0.022], color=ink, lw=0.9, solid_capstyle="butt", zorder=4)
        ax.text(xm, yc - hb / 2 - 0.03, r"$\tau$", ha="center", va="top", fontsize=fs + 0.3, color=ink)
    elif style == "G2":
        g = 0.035
        pill(x0, xm - g / 2, 0, 0.5); pill(xm + g / 2, x1, 0.5, 1)
        ax.text(xm, yc - hb / 2 - 0.03, r"$\tau$", ha="center", va="top", fontsize=fs + 0.3, color=ink)
    else:
        n, gap = 10, 0.018
        sw = (bw - (n - 1) * gap - 0.03) / n
        for i in range(n):
            xa = x0 + i * (sw + gap) + (0.03 if i >= n // 2 else 0)
            v = (i + 0.5) / n
            ax.add_patch(FancyBboxPatch((xa, yc - hb / 2), sw, hb, boxstyle="round,pad=0,rounding_size=0.012",
                                        fc=SCORE_CMAP(v), ec="none", zorder=2))
        ax.plot([xm, xm], [yc - hb / 2 - 0.022, yc + hb / 2 + 0.022], color=ink, lw=0.9, solid_capstyle="butt", zorder=4)
        ax.text(xm, yc - hb / 2 - 0.03, r"$\tau$", ha="center", va="top", fontsize=fs + 0.3, color=ink)


def key_row(fig, style, W, H, key_h, fs=MIN_FS + 0.1):
    """Key under (b), (c). K0: the original three-column key; K1: two rows across the width, the marks in one
    line and a full-width colour bar with its labels; K2: colour bar only (the marks are labelled inside (b))."""
    if style == "K0":
        rf.slice_key(fig, W / 2, 0.01, W, H, fs=fs, gap=0.06, cw=0.95)
        return
    ax = fig.add_axes([0, 0, 1, key_h / H]); ax.set_xlim(0, W); ax.set_ylim(0, key_h); ax.axis("off")
    r = fig.canvas.get_renderer()
    def colourbar(x0, x1, yb, hb):
        cax = fig.add_axes([x0 / W, yb / H, (x1 - x0) / W, hb / H])
        cax.imshow(np.linspace(0, 1, 256)[None, :], cmap=SCORE_CMAP, aspect="auto", extent=(0, 1, 0, 1))
        cax.set_xticks([]); cax.set_yticks([])
        for sp in cax.spines.values():
            sp.set_linewidth(0.4); sp.set_color("#666666")
        cax.plot([0.5, 0.5], [0, 1], color="#555555", lw=0.6, transform=cax.transAxes)
        ty = yb - 0.012
        ax.text(x0, ty, "evades", ha="left", va="top", fontsize=fs, color="#333333")
        ax.text((x0 + x1) / 2, ty, r"$\tau$", ha="center", va="top", fontsize=fs + 0.4, color="#333333")
        ax.text(x1, ty, "detected", ha="right", va="top", fontsize=fs, color="#333333")
    if style == "K2":
        cb = os.environ.get("FIG2CB", "S2")
        if cb == "G0":
            colourbar(0.55, W - 0.55, 0.115, 0.055)
        else:
            colour_key(fig, ax, W, key_h - 0.085, cb)   # bar centre: same distance below the maps for every style
        return
    # K1: marks line (top), colour bar (bottom)
    y = key_h - 0.06
    items = []
    def width(t):
        p = ax.text(0, y, t, fontsize=fs); fig.canvas.draw()
        bb = p.get_window_extent(r).transformed(ax.transData.inverted()); p.remove(); return bb.x1 - bb.x0
    entries = (("diamond", "budget"), ("dot", "clean clip"), ("step", "gradient step"),
               ("axes", r"$u$ attacker's step, $v$ random"))
    icon, tg, sep = 0.10, 0.04, 0.13
    wds = [width(t) for _, t in entries]
    total = sum(icon + tg + wd for wd in wds) + sep * (len(entries) - 1)
    x = W / 2 - total / 2
    for (kind, t), wd in zip(entries, wds):
        cx = x + icon / 2
        if kind == "diamond":
            rr = 0.035
            pts = ([cx + rr, cx, cx - rr, cx, cx + rr], [y, y + rr, y, y - rr, y])
            ax.plot(*pts, lw=2.0, c="white", zorder=3); ax.plot(*pts, ls=(0, (2, 1.2)), lw=0.8, c="#111111", zorder=4)
        elif kind == "dot":
            ax.plot(cx, y, "o", ms=3.4, color="#111111", mec="white", mew=0.6, zorder=4)
        elif kind == "step":
            ax.plot(cx, y, "o", ms=5.6, color="#111111", zorder=4)
            ax.plot(cx, y, "o", ms=4.2, color="#8a8a8a", mec="white", mew=0.7, zorder=5)
        else:
            arrow = dict(arrowstyle="-|>", lw=0.7, color="#333333", shrinkA=0, shrinkB=0, mutation_scale=4)
            ox, oy = cx - 0.045, y - 0.035
            ax.annotate("", xy=(ox + 0.085, oy), xytext=(ox, oy), arrowprops=arrow)
            ax.annotate("", xy=(ox, oy + 0.075), xytext=(ox, oy), arrowprops=arrow)
        ax.text(x + icon + tg, y, t, ha="left", va="center", fontsize=fs, color="#333333")
        x += icon + tg + wd + sep
    colourbar(0.30, W - 0.30, 0.105, 0.05)


def label_marks(ax, fs=MIN_FS):
    """K2: label the slice's marks inside panel (b): the budget along its upper-right edge, the clean clip and the
    first-order step under their dots with an arrow from one to the other, and the u, v axes at the bottom-right."""
    from matplotlib import patheffects as pe
    halo = [pe.withStroke(linewidth=1.8, foreground="white")]
    ax.text(0.56, 0.56, "budget", rotation=-45, ha="center", va="bottom", fontsize=fs, color="#111111", path_effects=halo,
            zorder=8)
    ax.text(0, -0.13, "clean clip", ha="center", va="top", fontsize=fs, color="#111111", path_effects=halo, zorder=8)
    ax.text(1.0, -0.16, "gradient\nstep", ha="center", va="top", fontsize=fs, color="#111111", linespacing=0.95,
            path_effects=halo, zorder=8)
    step = ax.annotate("", xy=(1.0 - 0.105, 0), xytext=(0.075, 0), zorder=7,     # the first-order step, clean -> step
                       arrowprops=dict(arrowstyle="-|>", lw=1.0, color="#111111", shrinkA=0, shrinkB=0,
                                       mutation_scale=6.5))
    step.arrow_patch.set_path_effects([pe.Stroke(linewidth=2.6, foreground="white"), pe.Normal()])
    arrow = dict(arrowstyle="-|>", lw=0.8, color="white", shrinkA=0, shrinkB=0, mutation_scale=4.5)
    o = (0.82, 0.06)
    ax.annotate("", xy=(o[0] + 0.12, o[1]), xytext=o, xycoords="axes fraction", textcoords="axes fraction",
                arrowprops=arrow, zorder=8)
    ax.annotate("", xy=(o[0], o[1] + 0.12), xytext=o, xycoords="axes fraction", textcoords="axes fraction",
                arrowprops=arrow, zorder=8)
    # letters as the other in-map labels: dark ink on a white halo
    ax.text(o[0] + 0.135, o[1], r"$u$", transform=ax.transAxes, ha="left", va="center", fontsize=fs + 0.6,
            color="#111111", path_effects=halo, zorder=8)
    ax.text(o[0], o[1] + 0.135, r"$v$", transform=ax.transAxes, ha="center", va="bottom", fontsize=fs + 0.6,
            color="#111111", path_effects=halo, zorder=8)

def build(out="taxonomy.pdf", style=None, frames=False, head=None, key=None):
    head = head or os.environ.get("FIG2HDR", "H1")
    key = key or os.environ.get("FIG2KEY", "K2")
    style = style or os.environ.get("FIG2A", "orig")
    lkey = "C2" if (style == "orig" and os.environ.get("FIG2LEG") == "C2") else style
    sys.path.insert(0, os.path.join(ROOT, "analysis"))
    from landscape_data import landscape_rows                # pr_landscape with any swapped (pipe, quantile)
    d = landscape_rows()
    th = rf.load_thumbs()
    sel = lambda p, q: d[(d["pipe"] == p) & (d["quantile"] == q)]
    W = 3.32
    P, G = 0.03, 0.06
    S = (W - 2 * (2 * P) - G - 0.008) / 2                   # slice side so both frames fill the width
    ah = 0.43 * (2 * 0.47 + (1.15 if lkey == "C2" else 0.90) + (0.26 if os.environ.get("FIG2AF", "T") in ("B", "T") else 0))
    key_h, hblk = {"K0": 0.30, "K1": 0.32, "K2": {"G0": 0.21, "S3": 0.255}.get(os.environ.get("FIG2CB", "S2"), 0.225)}[key], 0.17   # key strip, header block above a frame's content
    yb_bottom = key_h                                       # (b),(c) frames start above the key
    fb_h = P + S + 0.03 + hblk                              # frame height of (b),(c)
    ya = yb_bottom + fb_h + G                               # (a) frame bottom
    H = ya + P + ah + hblk + 0.01
    fig = plt.figure(figsize=(W, H))
    # (a)
    if frames:
        frame(fig, 0.004, ya, W - 0.004, H - 0.006, W, H)
    rule_a = ya + P + ah + 0.02
    hdr(fig, head, P, W - 2 * P, rule_a, "a", "Pipeline classes", r"$f = h\circ\phi\circ S\circ Q$", INK, W, H,
        center=os.environ.get("FIG2ACENTER", "1") == "1")
    panel_a_original(fig, P, ya + P, W - 2 * P, ah, W, H)
    # (b), (c)
    for k, (p, kind) in enumerate((("clip_lp", "direction"), ("codec_mv", "no direction"))):
        x0 = 0.004 + k * (S + 2 * P + G)
        if frames:
            frame(fig, x0, yb_bottom, x0 + S + 2 * P, yb_bottom + fb_h, W, H)
        ax = fig.add_axes([(x0 + P) / W, (yb_bottom + P) / H, S / W, S / H])
        share, ok = rf.slice_panel(ax, sel(p, 0.5), p, letter=None, thumb=th.get(f"{p}_0.5"), fs=MIN_FS + 0.1)
        hdr(fig, head, x0 + P, S, yb_bottom + P + S + 0.03, "bc"[k], PIPE_LABEL[p], kind, PIPE_INK[p] if head != "T" else PIPE[p],
            W, H)
        if key == "K2" and k == 0:
            label_marks(ax)
        print(f"  fig2 {p}: {share:.0%} of budget evades; step {'evades' if ok else 'flagged'}")
    key_row(fig, key, W, H, key_h)
    save(fig, out)
    return fig


if __name__ == "__main__":
    os.chdir(ROOT)
    build()
