#!/usr/bin/env python3
"""Figures drawn from real clips: Fig. 2 (bottom) score slices, Fig. 1 (a)-(c) teaser strip, Fig. S3.

Run from the repo root after `slurmboard sync pull pr_landscape` and `... pr_render`:
    python paper/figsrc/real_figs.py
Writes paper/fig/landscape_real.pdf (Fig. 2), landscape_supp.pdf (all slices), teaser.pdf (Fig. 1) and
gallery_gvb.pdf / gallery_aigvd.pdf. Panels whose inputs are missing are skipped and named.
"""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd
from matplotlib.collections import PolyCollection
from matplotlib.colors import TwoSlopeNorm, hsv_to_rgb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import FAMILY, FIG, MIN_FS, PIPE, PIPE_LABEL, ROOT, SCORE_CMAP, panel, plt, save  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "third_party", "vidaudit"))
KIND = {"clip_lp": "direction", "codec_mv": "dispersion", "mv_cnn": "no direction"}
STEP = {"clip_lp": "gradient step", "codec_mv": "S3 step", "mv_cnn": "S3 step"}
GEN = {"ms": "ModelScope", "pika": "Pika", "t2vz": "Text2Video-Zero", "vc2": "VideoCrafter2", "AccVideo": "AccVideo",
       "Cogvideox1.5": "CogVideoX 1.5", "HunyuanVideo": "HunyuanVideo", "Open-Sora": "Open-Sora",
       "Pyramid-Flow": "Pyramid-Flow", "Wan2.1": "Wan 2.1"}


# ---------------------------------------------------------------- Fig. 2 (bottom): real score slices
EVADE, FLAG = "#2c6fb4", "#c9252b"


def cell_table(g):
    """Score per realized cell. With eps = E gray levels, the realized clip x0 + eps (a u + b v) depends on
    (a, b) only through round(E(a+b)) and round(E(a-b)) (pixels with u = +-v) and round(E b) (pixels where
    the gradient sign u is 0), so the score is constant on the cells these roundings cut out. Grid points
    on a rounding tie (a measure-zero line where pixels round either way) are left out; every other grid
    point of a cell must carry the same score, else None (the caller then draws the raw grid)."""
    E = float(g.eps_levels.iloc[0])
    a, b, s = (g[c].to_numpy(float) for c in ("a", "b", "score"))
    tie = lambda x: np.abs(x - np.floor(x) - 0.5) < 1e-6
    P, Q, B = E * (a + b), E * (a - b), E * b
    ok = ~(tie(P) | tie(Q) | tie(B))
    table = {}
    for k, v in zip(map(tuple, np.c_[np.round(P), np.round(Q), np.round(B)][ok].astype(int)), s[ok]):
        if k in table and not (table[k] == v or abs(table[k] - v) <= 1e-6 * max(1.0, abs(v))):
            return None
        table[k] = v
    return table


def clip_poly(poly, nx, ny, c):
    """Clip a convex polygon to the half-plane nx * x + ny * y <= c (Sutherland-Hodgman)."""
    out = []
    for k in range(len(poly)):
        p, q = poly[k], poly[(k + 1) % len(poly)]
        fp, fq = nx * p[0] + ny * p[1] - c, nx * q[0] + ny * q[1] - c
        if fp <= 0:
            out.append(p)
        if fp * fq < 0:
            t = fp / (fp - fq)
            out.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
    return out


def cell_polygons(g):
    """Every realized cell of the slice as an exact polygon (a diamond of the a +- b roundings cut by its
    band of the b rounding, clipped to the plotted square) with its score; cells that no grid point
    samples (border slivers) take the score of the grid point nearest their centre. None if the cell
    model does not hold."""
    table = cell_table(g)
    if table is None:
        return None
    E = float(g.eps_levels.iloc[0])
    lo, hi = float(g.a.min()), float(g.a.max())
    pts = g[["a", "b"]].to_numpy(float)
    polys, vals = [], []
    for s_ in range(int(np.floor(2 * E * lo)) - 1, int(np.ceil(2 * E * hi)) + 2):
        for t_ in range(int(np.floor(2 * E * lo)) - 1, int(np.ceil(2 * E * hi)) + 2):
            P0, P1, Q0, Q1 = (s_ - .5) / E, (s_ + .5) / E, (t_ - .5) / E, (t_ + .5) / E
            diamond = [((P + Q) / 2, (P - Q) / 2) for P, Q in ((P0, Q0), (P1, Q0), (P1, Q1), (P0, Q1))]
            for r_ in range(int(np.floor(E * lo)) - 1, int(np.ceil(E * hi)) + 2):
                poly = diamond
                for nx, ny, c in ((0, -1, -(r_ - .5) / E), (0, 1, (r_ + .5) / E),
                                  (-1, 0, -lo), (1, 0, hi), (0, -1, -lo), (0, 1, hi)):
                    poly = clip_poly(poly, nx, ny, c)
                    if len(poly) < 3:
                        break
                if len(poly) < 3:
                    continue
                xy = np.array(poly)
                area = 0.5 * abs(np.dot(xy[:, 0], np.roll(xy[:, 1], 1)) - np.dot(xy[:, 1], np.roll(xy[:, 0], 1)))
                if area < 1e-9:
                    continue
                v = table.get((s_, t_, r_))
                if v is None:
                    v = g.score.to_numpy(float)[np.argmin(((pts - xy.mean(0)) ** 2).sum(1))]
                polys.append(xy); vals.append(v)
    return polys, np.array(vals, float)


def thumbnail(img, size=144):
    f = img.shape[0] // size
    return img[:f * size, :f * size].reshape(size, f, size, f, 3).mean((1, 3)).astype(np.uint8) if f > 1 else img


def ink_label(ax, x, y, s, fs, corner="bl", pad_pt=1.25, fc="black", alpha=0.65, color="white"):
    """A dark label whose box is drawn around the text's INK (TextPath extents), not its font box, so the padding is
    equal on every side whether or not the text has descenders. (x, y): the box's outer corner in axes fraction;
    corner: which corner that is (bl, br, tl, tr)."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import FancyBboxPatch
    from matplotlib.textpath import TextPath
    fp = FontProperties(family=plt.rcParams["font.serif"][0], size=fs)
    ext = TextPath((0, 0), s, size=fs, prop=fp).get_extents()   # points, baseline at y = 0
    fig = ax.figure
    p = ax.get_position()
    aw, ah = p.width * fig.get_figwidth() * 72, p.height * fig.get_figheight() * 72   # axes size in points
    bw, bh = (ext.width + 2 * pad_pt) / aw, (ext.height + 2 * pad_pt) / ah
    x0 = x if corner[1] == "l" else x - bw
    y0 = y if corner[0] == "b" else y - bh
    rr = 1.0 / ah                                               # 1 pt corner radius (axes-height units)
    ax.add_patch(FancyBboxPatch((x0, y0), bw, bh, transform=ax.transAxes, boxstyle=f"round,pad=0,rounding_size={rr}",
                                mutation_aspect=aw / ah, fc=fc, ec="none", alpha=alpha, zorder=7))
    ax.text(x0 + (pad_pt - ext.x0) / aw, y0 + (pad_pt - ext.y0) / ah, s, transform=ax.transAxes, ha="left",
            va="baseline", fontsize=fs, color=color, zorder=8)


def slice_panel(ax, g, pipe, letter=None, thumb=None, fs=5.8, share_label=True, note=None):
    tau = float(g.tau.iloc[0])
    ext = (g.a.min(), g.a.max(), g.b.min(), g.b.max())
    cells = cell_polygons(g)
    if cells is None:                                           # cell model did not hold: raw grid
        axis = np.sort(g.a.unique())
        z = g.pivot_table(index="b", columns="a", values="score").reindex(index=axis, columns=axis).to_numpy()
        print(f"warning: {pipe} q={g['quantile'].iloc[0]}: cell model failed, drawing the raw grid")
        vals = z.ravel()
    else:
        polys, vals = cells
    fin = vals[np.isfinite(vals)]
    hi, lo = fin[fin > tau] - tau, tau - fin[fin < tau]          # colour scale per side of the threshold
    up = np.quantile(hi, 0.97) if len(hi) else None
    dn = np.quantile(lo, 0.97) if len(lo) else None
    up, dn = max(up or dn or 1e-9, 1e-9), max(dn or up or 1e-9, 1e-9)
    norm = TwoSlopeNorm(vcenter=tau, vmin=tau - dn, vmax=tau + up)
    if cells is None:
        ax.imshow(np.where(np.isfinite(z), z, tau + up), origin="lower", extent=ext, cmap=SCORE_CMAP,
                  interpolation="nearest", norm=norm)
    else:                                                       # vector tiles, one uniform hairline border
        colours = SCORE_CMAP(norm(np.where(np.isfinite(vals), vals, tau + up)))
        ax.add_collection(PolyCollection(polys, facecolors=colours, edgecolors=(1, 1, 1, 0.32), linewidths=0.25,
                                         zorder=1))
    from matplotlib import patheffects as pe
    diamond = ([1, 0, -1, 0, 1], [0, 1, 0, -1, 0])                        # l_inf budget section:
    ax.plot(*diamond, lw=2.4, c="white", alpha=0.9, solid_joinstyle="miter", zorder=3)   # white band under
    ax.plot(*diamond, ls=(0, (3, 1.6)), lw=1.0, c="#111111", zorder=3.1)  # black dashes, legible on any tile
    inb = (g.a.abs() + g.b.abs()) <= 1 + 1e-9
    share = float((g.score[inb] < tau).mean())
    tip = g.loc[((g.a - 1) ** 2 + g.b ** 2).idxmin()]
    ok = bool(tip.score < tau)
    # the first-order step always lands at (1, 0), the budget's right corner, since u is its direction:
    # mark only where it lands and whether it evades, and the clean clip at the centre
    ax.plot([0], [0], "o", ms=3.6, color="#111111", mec="white", mew=0.7, zorder=5)
    ax.plot([1], [0], "o", ms=6.6, color="#111111", zorder=6)                       # dark ring: visible on any tile
    ax.plot([1], [0], "o", ms=5.0, color=EVADE if ok else FLAG, mec="white", mew=0.9, zorder=7)   # step outcome
    if share_label:
        ink_label(ax, 0.025, 0.025, f"{share:.0%} of budget evades", fs, corner="bl")   # share of the budget that evades
    if note:
        ink_label(ax, 0.025, 0.025, note, fs, corner="bl")
    if thumb is not None:                                       # the clip itself, outside the budget section
        ins = ax.inset_axes([0.025, 0.695, 0.28, 0.28])
        if isinstance(thumb, str):                              # withheld: placeholder instead of the frame
            ins.set_facecolor("#d9d9d9")
            ins.text(0.5, 0.5, "frame\nnot\nshown", ha="center", va="center", fontsize=fs,
                     color="#444444", linespacing=0.9, transform=ins.transAxes)
        else:
            ins.imshow(thumbnail(thumb), interpolation="lanczos")
        ins.set_xticks([]); ins.set_yticks([])
        for sp in ins.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.8); sp.set_color("white")
    ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:])
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.6); sp.set_color("#333333")
    ax.set_aspect("equal")
    if letter:
        panel(ax, letter, x=0.0, y=1.03, title=f"{PIPE_LABEL[pipe]}: {KIND[pipe]}")
    return share, ok


# Frames that are not reproduced in the paper (the slice is still shown): reason per key.
WITHHELD = {}      # 2026-10-07: codec_mv_0.1 (a real public figure) is replaced by the next clip in margin order


def load_thumbs():
    f = os.path.join(ROOT, "results", "thumbs", "thumbs.npz")              # v1.1: withheld clips swapped
    if not os.path.exists(f):
        f = os.path.join(ROOT, "results", "pr_thumbs", "thumbs.npz")
    if not os.path.exists(f):
        print("no thumbnails (results/pr_thumbs/thumbs.npz); slices drawn without them")
        return {}
    z = np.load(f)
    return {k: ("withheld" if k in WITHHELD else z[k]) for k in z.files}


def slice_key(fig, cx, y, W, H, fs=5.8, k=1.0, gap=0.09, cw=0.95):
    """Shared key under the slices: three columns with equal gaps, centred on cx (inches; y = bottom edge;
    k scales every size): the axes of the slice as a small coordinate frame (u: the attacker's step
    direction, v: a random direction); the marks (dashed: the l_inf budget; ringed dot: where the
    first-order step lands); the colour scale (blue: accepted as real, white: the threshold, red: flagged)."""
    A, B, h = 1.25 * k, 0.9 * k, 0.26 * k                     # column widths, key height
    x0 = cx - (A + B + cw + 2 * gap) / 2
    ax = fig.add_axes([x0 / W, y / H, (A + B + 2 * gap) / W, h / H]); ax.axis("off")
    ax.set_xlim(0, A + B + 2 * gap); ax.set_ylim(0, h)
    arrow = dict(arrowstyle="-|>", lw=0.9 * k, color="#333333", shrinkA=0, shrinkB=0, mutation_scale=5 * k)
    o = (0.05 * k, 0.03 * k)                                    # the slice's axes, drawn as a coordinate frame
    ax.annotate("", xy=(o[0] + 0.15 * k, o[1]), xytext=o, arrowprops=arrow)
    ax.annotate("", xy=(o[0], o[1] + 0.13 * k), xytext=o, arrowprops=arrow)
    ax.text(o[0] + 0.17 * k, o[1], "$u$", ha="left", va="center", fontsize=fs)
    ax.text(o[0] + 0.035 * k, o[1] + 0.13 * k, "$v$", ha="left", va="center", fontsize=fs)
    ax.text(0.36 * k, 0.17 * k, "$u$: attacker's step", ha="left", va="center", fontsize=fs)
    ax.text(0.36 * k, 0.05 * k, "$v$: random direction", ha="left", va="center", fontsize=fs)
    mx, r = A + gap, 0.045 * k                                  # marks column; dashed diamond icon
    cxi, cy = mx + r + 0.01 * k, 0.17 * k
    ax.plot([cxi + r, cxi, cxi - r, cxi, cxi + r], [cy, cy + r, cy, cy - r, cy], lw=2.0 * k, c="white", zorder=3)
    ax.plot([cxi + r, cxi, cxi - r, cxi, cxi + r], [cy, cy + r, cy, cy - r, cy], ls=(0, (2, 1.2)), lw=0.8 * k,
            c="#111111", zorder=4)
    ax.text(mx + 0.14 * k, cy, "budget", ha="left", va="center", fontsize=fs)
    ax.plot([cxi], [0.05 * k], "o", ms=6.0 * k, color="#111111", zorder=4)
    ax.plot([cxi], [0.05 * k], "o", ms=4.4 * k, color="#8a8a8a", mec="white", mew=0.8 * k, zorder=5)
    ax.text(mx + 0.14 * k, 0.05 * k, "gradient step", ha="left", va="center", fontsize=fs)
    bh = 0.075 * k                                              # colour bar, centred on the first text line
    cax = fig.add_axes([(x0 + A + B + 2 * gap) / W, (y + 0.17 * k - bh / 2) / H, cw / W, bh / H])
    cax.imshow(np.linspace(0, 1, 256)[None, :], cmap=SCORE_CMAP, aspect="auto", extent=(0, 1, 0, 1))
    cax.set_xticks([]); cax.set_yticks([])
    for sp in cax.spines.values():
        sp.set_linewidth(0.4); sp.set_color("#666666")
    lab = (0.05 * k - (0.17 * k - bh / 2)) / bh                 # second text line, in bar coordinates
    for xx, txt, ha in ((0, "evades", "left"), (0.5, "$\\tau$", "center"), (1, "detected", "right")):
        cax.text(xx, lab, txt, transform=cax.transAxes, ha=ha, va="center", fontsize=fs)
    cax.plot([0.5, 0.5], [0, 1], color="#666666", lw=0.5, transform=cax.transAxes)


def landscapes():
    sys.path.insert(0, os.path.join(ROOT, "analysis"))
    from landscape_data import landscape_rows                # pr_landscape with any swapped (pipe, quantile)
    d = landscape_rows()
    if d is None:
        print("skip landscapes (no results/pr_landscape)")
        return
    th = load_thumbs()
    sel = lambda p, q: d[(d["pipe"] == p) & (d["quantile"] == q)]
    two = [p for p in ("clip_lp", "codec_mv") if len(sel(p, 0.5))]
    if two:
        W, H, S = 3.32, 2.0, 1.56                              # inches: figure, square panel
        for k, p in enumerate(two):
            if k == 0:
                fig = plt.figure(figsize=(W, H))
            ax = fig.add_axes([(0.02 + k * (S + 0.18)) / W, 0.3 / H, S / W, S / H])
            share, ok = slice_panel(ax, sel(p, 0.5), p, letter="ab"[k], thumb=th.get(f"{p}_0.5"), fs=MIN_FS + 0.1)
            print(f"  fig2 {p}: {share:.0%} of budget evades; step {'evades' if ok else 'flagged'}")
        slice_key(fig, W / 2, 0.0, W, H, fs=MIN_FS + 0.1, gap=0.06, cw=0.95)
        save(fig, "landscape_real.pdf")
    slices_supp(d, th)


SUPP_KIND = {"clip_lp": "direction", "codec_mv": "no direction", "mv_cnn": "no direction"}     # as Fig. 2 names them


def slices_supp(d, th, out="landscape_supp.pdf"):
    """Fig. S1 in the language of Fig. 2: five flagged clips per pipeline (columns: margin quantile), drawn by
    slice_panel; Fig. 2's headers (bold detector name, regular kind) as row labels; the clip's headroom in the same
    dark label as the share that evades; one key row under the grid: the marks (budget, clean clip, first-order
    step, the slice's axes) and Fig. 2's colour key. The in-map arrow and labels of Fig. 2(b) are not repeated."""
    import taxonomy_fig as tx
    INK, GREY = "#262626", "#666666"
    sel = lambda p, q: d[(d["pipe"] == p) & (d["quantile"] == q)]
    pipes = [p for p in ("clip_lp", "codec_mv", "mv_cnn") if p in set(d["pipe"])]
    qs = sorted(d["quantile"].unique())
    fs, hfs = MIN_FS + 0.1, 7.2
    W, L, G, R = 6.9, 0.22, 0.06, 0.01                     # width, row-label strip, gap between maps, right margin
    S = (W - L - R - (len(qs) - 1) * G) / len(qs)
    key_h, head_h = 0.40, 0.20
    H = key_h + len(pipes) * S + (len(pipes) - 1) * G + head_h
    fig = plt.figure(figsize=(W, H))
    r = fig.canvas.get_renderer()
    box = dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.65)

    def group(parts, x, y, rot=0):
        """Place [(text, kw)] as one run centred on (x, y) inches, horizontally or rotated 90 degrees."""
        ts = [fig.text(0, 0, t, fontsize=hfs, rotation=rot, ha="left" if not rot else "center",
                       va="baseline" if not rot else "bottom", rotation_mode="anchor", **kw) for t, kw in parts]
        fig.canvas.draw()
        ext = [(t.get_window_extent(r).height if rot else t.get_window_extent(r).width) / fig.dpi for t in ts]
        gaps = [0.035 if not rot else 0.0] * (len(ts) - 1) + [0.0]
        pos = (x if not rot else y) - (sum(ext) + sum(gaps)) / 2
        for t, e, g in zip(ts, ext, gaps):
            t.set_position(((pos / W, y / H) if not rot else (x / W, pos / H)))
            if rot:
                t.set_ha("left")
            pos += e + g
    for i, p in enumerate(pipes):
        y0 = key_h + (len(pipes) - 1 - i) * (S + G)
        for j, q in enumerate(qs):
            g, x0 = sel(p, q), L + j * (S + G)
            ax = fig.add_axes([x0 / W, y0 / H, S / W, S / H])
            if not len(g):
                ax.axis("off")
                continue
            slice_panel(ax, g, p, thumb=th.get(f"{p}_{q:g}"), fs=fs)
            m = float(g.clean_score.iloc[0] - g.tau.iloc[0])
            ink_label(ax, 0.975, 0.975, f"$m$ = {m:.2g}", fs, corner="tr")
        group([(PIPE_LABEL[p], dict(color=INK, fontweight="bold")), (f": {SUPP_KIND[p]}", dict(color=INK))],
              L - 0.07, y0 + S / 2, rot=90)
    yh = key_h + len(pipes) * S + (len(pipes) - 1) * G + 0.06
    for j, q in enumerate(qs):
        group([("headroom quantile", dict(color=GREY)), (f"{q:g}", dict(color=INK, fontweight="bold"))],
              L + j * (S + G) + S / 2, yh)
    # key row: the marks, then Fig. 2's colour key, centred as one line
    kax = fig.add_axes([0, 0, 1, key_h / H]); kax.set_xlim(0, W); kax.set_ylim(0, key_h); kax.axis("off")
    yc = key_h - 0.19

    def width(t):
        a = kax.text(0, yc, t, fontsize=fs); fig.canvas.draw()
        bb = a.get_window_extent(r).transformed(kax.transData.inverted()); a.remove(); return bb.x1 - bb.x0
    uv = (r"$v$: random direction", r"$u$: attacker's step")      # two lines beside the slice's axes, as before
    entries = (("diamond", "budget"), ("dot", "clean clip"), ("step", "gradient step"), ("axes", uv))
    icon = {"diamond": 0.10, "dot": 0.07, "step": 0.17, "axes": 0.20}
    tg, sep, bigsep, bw = 0.045, 0.16, 0.36, 1.30
    wds = [max(width(u) for u in t) if isinstance(t, tuple) else width(t) for _, t in entries]
    marks_w = sum(icon[k] + tg + w for (k, _), w in zip(entries, wds)) + sep * (len(entries) - 1)
    pill_w = width("evades") + width("detected") + 2 * 0.06 + bw + 2 * 0.06
    x = W / 2 - (marks_w + bigsep + pill_w) / 2
    for (kind, t), wd in zip(entries, wds):
        cxi = x + icon[kind] / 2
        if kind == "diamond":
            rr = 0.038
            pts = ([cxi + rr, cxi, cxi - rr, cxi, cxi + rr], [yc, yc + rr, yc, yc - rr, yc])
            kax.plot(*pts, lw=2.2, c="white", zorder=3)
            kax.plot(*pts, ls=(0, (2, 1.2)), lw=0.85, c="#111111", zorder=4)
        elif kind == "dot":
            kax.plot(cxi, yc, "o", ms=3.6, color="#111111", mec="white", mew=0.7, zorder=4)
        elif kind == "step":                                # the step's outcome: blue evades, red detected
            for dx, col in ((-0.045, EVADE), (0.045, FLAG)):
                kax.plot(cxi + dx, yc, "o", ms=6.2, color="#111111", zorder=4)
                kax.plot(cxi + dx, yc, "o", ms=4.6, color=col, mec="white", mew=0.8, zorder=5)
        else:                                               # the slice's axes as a small frame, tips lettered
            arrow = dict(arrowstyle="-|>", lw=0.8, color="#333333", shrinkA=0, shrinkB=0, mutation_scale=5)
            ox, oy = x + 0.01, yc - 0.06
            kax.annotate("", xy=(ox + 0.13, oy), xytext=(ox, oy), arrowprops=arrow)
            kax.annotate("", xy=(ox, oy + 0.12), xytext=(ox, oy), arrowprops=arrow)
            kax.text(ox + 0.145, oy, "$u$", ha="left", va="center", fontsize=fs + 0.4, color="#333333")
            kax.text(ox + 0.025, oy + 0.12, "$v$", ha="left", va="center", fontsize=fs + 0.4, color="#333333")
        if isinstance(t, tuple):                            # v on the upper line, u on the lower, beside their arrows
            kax.text(x + icon[kind] + tg, yc + 0.055, t[0], ha="left", va="center", fontsize=fs, color="#333333")
            kax.text(x + icon[kind] + tg, yc - 0.055, t[1], ha="left", va="center", fontsize=fs, color="#333333")
        else:
            kax.text(x + icon[kind] + tg, yc, t, ha="left", va="center", fontsize=fs, color="#333333")
        x += icon[kind] + tg + wd + sep
    x += bigsep - sep
    tx.colour_key(fig, kax, W, yc, "S2", fs=fs, bw=bw, cx=x + pill_w / 2)
    save(fig, out)


# ---------------------------------------------------------------- Fig. 1 (a)-(c) and Fig. S3: renders
def flow(mv):
    """One frame's block displacements as an HSV image: hue = direction, value = magnitude."""
    from phantom import temporalspec
    dx, dy = temporalspec.displacements(np.asarray(mv)[None])
    dx, dy = np.asarray(dx, float)[0], np.asarray(dy, float)[0]
    mag = np.hypot(dx, dy)
    hsv = np.stack([(np.arctan2(dy, dx) / (2 * np.pi)) % 1, np.full_like(mag, 0.85), np.clip(0.12 + mag / 6, 0, 1)], -1)
    return hsv_to_rgb(hsv), dx, dy


def changed(mv_a, mv_b):
    _, xa, ya = flow(mv_a)
    _, xb, yb = flow(mv_b)
    return (xa != xb) | (ya != yb)


def outline(ax, mask, color="white", lw=0.3):
    for (i, j) in zip(*np.nonzero(mask)):
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=color, lw=lw))


def amplified(zo, clean, gain=20):
    return np.clip(128 + gain * (zo.astype(int) - clean.astype(int)), 0, 255).astype(np.uint8)


def show(ax, img, **kw):
    ax.imshow(img, interpolation="nearest", **kw)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color("#444444")


def outline_changes(ax, adv, clean, lw=1.25):
    """Yellow outline (dark halo) around the pixels where adv differs from clean; holes (pixels that
    could not move, e.g. pure black) get a thinner outline. Returns the largest change in gray levels."""
    from matplotlib import patheffects as pe
    from scipy import ndimage
    d = adv.astype(int) - clean.astype(int)
    mask = ndimage.binary_closing((d != 0).any(-1), structure=np.ones((5, 5)))
    outer = ndimage.binary_fill_holes(mask)
    for region, w in ((outer, lw), (outer & ~mask, lw * 0.5)):
        if region.any():
            cs = ax.contour(region.astype(float), levels=[0.5], colors=["#ffe100"], linewidths=w)
            cs.set_path_effects([pe.Stroke(linewidth=w + 1.5, foreground="black"), pe.Normal()])
    return int(np.abs(d).max())


def changed_bbox(adv, clean):
    """(col0, row0, col1, row1) of the outlined region, in pixel coordinates (rows grow downward)."""
    from scipy import ndimage
    d = adv.astype(int) - clean.astype(int)
    outer = ndimage.binary_fill_holes(ndimage.binary_closing((d != 0).any(-1), structure=np.ones((5, 5))))
    rows, cols = np.nonzero(outer)
    return cols.min(), rows.min(), cols.max(), rows.max()


def outline_tag(ax, adv, clean, levels, glyph="A", lw=1.25, fs=6.6):
    """A folder tab fused to the yellow change outline (outline_changes) at its top-left corner. Built from the
    outline's own stroke geometry: the tab's black border continues the outline's black edge without a break,
    and its yellow fill merges into the outline's yellow stroke. Label: +-levels; glyph A: math (STIX) +-,
    B: sans-serif bold, C: a +- drawn from strokes. Pixel coordinates, rows grow downward."""
    from matplotlib.patches import Rectangle
    c0, r0, c1, r1 = changed_bbox(adv, clean)
    fig = ax.figure
    p = ax.get_position()
    ppt = adv.shape[1] / (p.width * fig.get_figwidth() * 72)          # image pixels per point
    xl, yt = c0 - 0.5, r0 - 0.5                                         # centre lines of the outline's left/top
    st, ha = lw * ppt, (lw + 1.5) * ppt                                 # yellow stroke / black halo widths (px)
    b = (ha - st) / 2                                                   # black border width (px)
    padx, pady = 1.5 * ppt, 1.1 * ppt
    cap = 0.70 * fs * ppt                                               # cap height (px)
    # label width: measure the rendered text (A, B) or the drawn glyph (C)
    if glyph == "C":
        g = 0.62 * fs * ppt                                             # drawn +- glyph width (px)
        t1 = ax.text(0, 0, f"{levels}", fontsize=fs, fontweight="bold", alpha=0)
        fig.canvas.draw()
        w1 = t1.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi * 72 * ppt
        t1.remove()
        lab_w = g + 0.8 * ppt + w1
    else:
        txt = f"$\\pm${levels}" if glyph == "A" else f"\u00b1{levels}"
        kw = dict(fontsize=fs, fontweight="bold") if glyph == "A" else dict(fontsize=fs - 0.4, fontweight="bold",
                                                                            family="DejaVu Sans")
        t1 = ax.text(0, 0, txt, alpha=0, **kw)
        fig.canvas.draw()
        lab_w = t1.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi * 72 * ppt
        t1.remove()
    X0 = xl - ha / 2                                                    # outer left edge, flush with the outline's
    X1 = X0 + b + padx + lab_w + padx + b
    Ytop = yt - st / 2 - pady - cap - pady - b                          # outer top edge
    z = 4
    # black border, ending at the bottom of the outline's yellow top stroke: its left edge runs into the
    # outline's outer-left edge, its right edge lands on the outline's upper black band
    ax.add_patch(Rectangle((X0, Ytop), X1 - X0, (yt + st / 2) - Ytop, fc="black", ec="none", zorder=z))
    # yellow body, merging into the outline's yellow stroke (left and top)
    ax.add_patch(Rectangle((X0 + b, Ytop + b), X1 - X0 - 2 * b, (yt + st / 2) - (Ytop + b), fc="#ffe100", ec="none",
                           zorder=z + 0.1))
    # restore the yellow of the outline's top stroke where the black right border would cut it
    ax.add_patch(Rectangle((X1 - b, yt - st / 2), b + 0.5, st, fc="#ffe100", ec="none", zorder=z + 0.1))
    base = Ytop + b + pady + cap                                         # text baseline (px, downward)
    tx = X0 + b + padx
    if glyph == "C":
        g = 0.62 * fs * ppt
        cy, arm, lwg = base - cap * 0.62, g / 2, 0.9
        ax.plot([tx, tx + g], [cy, cy], color="black", lw=lwg, solid_capstyle="butt", zorder=z + 0.3)
        ax.plot([tx + g / 2, tx + g / 2], [cy - arm * 0.92, cy + arm * 0.92 - 0.30 * cap], color="black", lw=lwg,
                solid_capstyle="butt", zorder=z + 0.3)
        ax.plot([tx, tx + g], [base - 0.02 * cap, base - 0.02 * cap], color="black", lw=lwg, solid_capstyle="butt",
                zorder=z + 0.3)
        ax.text(tx + g + 0.8 * ppt, base, f"{levels}", ha="left", va="baseline", fontsize=fs, fontweight="bold",
                color="black", zorder=z + 0.3)
    else:
        ax.text(tx, base, txt, ha="left", va="baseline", color="black", zorder=z + 0.3, **kw)


RED, BLUE, INK = "#b3261e", "#1f5aa6", "#262626"


def _pill(ax, x0, x1, th, rr, asp, fc, z=1.0):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x0, -th), x1 - x0, 2 * th, boxstyle=f"round,pad=0,rounding_size={rr}",
                                mutation_aspect=asp, fc=fc, ec="none", zorder=z))


def gauge(fig, x0, w, yc, score, tau, clean=None, lo=0.6, hi=4.3, W=7.0, H=1.45, cols=None):
    """Score gauge under a frame (inches). Back to front: track (blue below the threshold tau, red above, white
    seam at tau) < trail < threshold tick < clean-score dot < score dot. The trail is one smooth gradient
    clipped to a curved taper, transparent at the clean score and the verdict colour at the attacked score,
    ending under the score dot so trail and dot read as one comet."""
    from matplotlib.patches import Polygon, Rectangle
    import matplotlib.colors as mc
    h = 0.08
    ax = fig.add_axes([x0 / W, (yc - h / 2) / H, w / W, h / H])
    ax.set_xlim(lo, hi); ax.set_ylim(-1, 1); ax.axis("off")
    upt, ypt = (hi - lo) / (w * 72), 2.0 / (h * 72)        # data units per point (x, y)
    asp = ypt / upt
    below, above, ev_col, det_col = cols or ("#9dbde6", "#e9a399", BLUE, RED)   # track below / above tau, verdicts
    vcol = ev_col if score < tau else det_col
    th = 1.35 * ypt                                         # track half-height
    rr = th / asp
    _pill(ax, lo, hi, th, rr, asp, above)
    _pill(ax, lo, tau, th, rr, asp, below, z=1.1)
    ax.add_patch(Rectangle((tau - 2 * rr, -th), 2 * rr, 2 * th, fc=below, lw=0, zorder=1.1))
    ax.plot([tau, tau], [-th, th], color="white", lw=0.9, zorder=1.2)
    ms_s, ms_c = 4.4, 3.8
    if clean is not None:
        head, tail = (ms_s / 2) * 0.92 * ypt, 0.12 * ypt
        t = np.linspace(0, 1, 120)
        xs, wt = clean + (score - clean) * t, tail + (head - tail) * t ** 1.6
        poly = Polygon(np.r_[np.c_[xs, wt], np.c_[xs[::-1], -wt[::-1]]], closed=True, fc="none", ec="none")
        ax.add_patch(poly)
        rgba = np.zeros((1, 512, 4)); rgba[0, :, :3] = mc.to_rgb(vcol)
        rgba[0, :, 3] = np.clip((np.linspace(lo, hi, 512) - clean) / (score - clean), 0, 1) ** 1.4 * 0.95
        ax.imshow(rgba, extent=(lo, hi, -head, head), aspect="auto", origin="lower", interpolation="bilinear",
                  zorder=2).set_clip_path(poly)
    ax.plot([tau, tau], [-1.15, 1.15], color="#2b2b2b", lw=0.75, solid_capstyle="butt", zorder=3, clip_on=False)
    if clean is not None:
        ax.plot(clean, 0, marker="o", ms=ms_c, mfc="white", mec="#8c8c8c", mew=0.8, zorder=4)
    ax.plot(score, 0, marker="o", ms=ms_s, mfc=vcol, mec=tuple(c * 0.62 for c in mc.to_rgb(vcol)), mew=0.75, zorder=5)
    return ax


def header(fig, x, w, rule_y, letter, title, tag=None, accent=INK, W=7.0, H=1.45, fs=7.2, tag_fs=6.2, clear_desc=False):
    """Panel header (inches): a thin accent rule across the panel at rule_y, a tab growing from its left end with
    the letter reversed out, the title, and an optional tag right-aligned. Letter, title and tag share ONE
    baseline; the tab is sized so the letter sits optically centred in it, and the tag's pill is drawn from the
    tag's ink outline (not the font box), so it clears the rule while staying on that baseline."""
    from matplotlib.patches import Rectangle, FancyBboxPatch
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    lw_in = 1.5 / 72
    if clear_desc:                                          # descenders (p, g, y) clear the rule by 0.01 in
        base = rule_y + lw_in / 2 + 0.22 * fs / 72 + 0.010
        tab_top = base + 0.662 * fs / 72 + 0.013            # cap height plus the same top padding as before
    else:
        base = rule_y + 0.036                               # shared baseline
        tab_top = base + 0.094
    tw = 0.12
    # the tab ends on the rule's centre line and the rule is drawn over it, so no two edges coincide (no seam)
    fig.add_artist(Rectangle((x / W, rule_y / H), tw / W, (tab_top - rule_y) / H, transform=fig.transFigure,
                             fc=accent, ec="none", zorder=2))
    fig.add_artist(plt.Line2D([x / W, (x + w) / W], [rule_y / H] * 2, color=accent, lw=1.5, solid_capstyle="butt",
                              zorder=3))
    fpb = FontProperties(family=plt.rcParams["font.serif"][0], size=fs, weight="bold")
    le = TextPath((0, 0), letter, size=fs, prop=fpb).get_extents()          # the letter's ink box (points)
    cy = (rule_y + lw_in / 2 + tab_top) / 2                                 # visible tab, between rule and top
    fig.text((x + tw / 2 - (le.x0 + le.x1) / 2 / 72) / W, (cy - (le.y0 + le.y1) / 2 / 72) / H, letter, ha="left",
             va="baseline", fontsize=fs, color="white", fontweight="bold")
    fig.text((x + tw + 0.04) / W, base / H, title, ha="left", va="baseline", fontsize=fs, color=INK)
    if tag:
        tfs = tag_fs
        fp = FontProperties(family=plt.rcParams["font.serif"][0], size=tfs)
        ext = TextPath((0, 0), tag, size=tfs, prop=fp).get_extents()   # ink box in points, baseline at 0
        pad = 1.1 / 72
        x1 = x + w
        x0 = x1 - ext.width / 72 - 2 * pad
        lo, hi = base + ext.y0 / 72 - pad, base + ext.y1 / 72 + pad
        fig.add_artist(FancyBboxPatch((x0 / W, lo / H), (x1 - x0) / W, (hi - lo) / H, transform=fig.transFigure,
                                      boxstyle="round,pad=0,rounding_size=0.004", fc="#eceef1", ec="none",
                                      mutation_aspect=W / H))
        fig.text((x0 + pad - ext.x0 / 72) / W, base / H, tag, ha="left", va="baseline", fontsize=tfs, color="#555555")


def mv_key(fig, ax, x, S, y0, n_changed, style="M1", W=7.0, H=1.45):
    """Key for the motion-vector map: a swatch drawn like the map's changed-block mark (dark block, white
    outline) and a short label. M1: on the caption line; M2: inside the map's bottom-right corner, in the same
    dark box as its top-left note; M3: on the caption line with the number of changed vectors."""
    from matplotlib.patches import Rectangle
    sw, yk = 0.075, y0 - 0.113 - 0.045                     # swatch side (in), caption-line centre (in)
    if style == "M2":
        ax.text(0.97, 0.03, "      vector changed", transform=ax.transAxes, ha="right", va="bottom", fontsize=MIN_FS,
                color="white", bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.65))
        fig.canvas.draw()
        t = ax.texts[-1].get_window_extent(fig.canvas.get_renderer())
        bx = t.x0 / fig.dpi + 0.035; by = (t.y0 + t.y1) / 2 / fig.dpi
        fig.add_artist(Rectangle(((bx) / W, (by - sw / 2) / H), sw / W, sw / H, transform=fig.transFigure,
                                 fc="#1a0606", ec="white", lw=0.6, zorder=10))
        return
    label = (f"{n_changed} vectors changed" if style == "M3" else "changed motion vector")
    t = fig.text(0, 0, label, fontsize=6.4, color="#444444", va="center", ha="left")
    fig.canvas.draw()
    tw = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    t.remove()
    total = sw + 0.05 + tw
    x0 = x + (S - total) / 2
    fig.add_artist(Rectangle((x0 / W, (yk - sw / 2) / H), sw / W, sw / H, transform=fig.transFigure,
                             fc="#1a0606", ec="white", lw=0.6))
    fig.add_artist(Rectangle(((x0 - 0.012) / W, (yk - sw / 2 - 0.012) / H), (sw + 0.024) / W, (sw + 0.024) / H,
                             transform=fig.transFigure, fc="#1a0606", ec="none", zorder=-1))
    fig.text((x0 + sw + 0.05) / W, yk / H, label, ha="left", va="center", fontsize=6.4, color="#444444")


def frame_chip(fig, ax, t, n_frames=11, style="F1", accent=BLUE, W=7.0, H=1.45):
    """Frame-number chip in an image's top-right corner, built to measure (inches). F1: dark chip; F2: chip in
    the panel's accent colour; F3: dark chip holding the label and a mini timeline of the clip's frames with the
    shown frame filled."""
    from matplotlib.patches import FancyBboxPatch, Rectangle
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    p = ax.get_position()
    ix1, iy1 = p.x1 * W, p.y1 * H
    fs, pad = MIN_FS, 0.022
    label = f"frame {t}"
    ext = TextPath((0, 0), label, size=fs, prop=FontProperties(family=plt.rcParams["font.serif"][0], size=fs)).get_extents()
    tw, cap = ext.width / 72, 0.66 * fs / 72
    sq, gap = 0.017, 0.007
    tl = (n_frames * sq + (n_frames - 1) * gap + 0.04) if style == "F3" else 0.0
    cw, ch = tw + tl + 2 * pad, cap + 2 * pad + 0.006
    x1, y1 = ix1 - 0.03, iy1 - 0.03
    x0, y0c = x1 - cw, y1 - ch
    fc, a = (accent, 1.0) if style == "F2" else ("black", 0.65)
    fig.add_artist(FancyBboxPatch((x0 / W, y0c / H), cw / W, ch / H, transform=fig.transFigure, fc=fc, ec="none",
                                  alpha=a, boxstyle="round,pad=0,rounding_size=0.006", mutation_aspect=W / H, zorder=10))
    base = y0c + pad + 0.003
    fig.text((x0 + pad - ext.x0 / 72) / W, base / H, label, ha="left", va="baseline", fontsize=fs, color="white",
             zorder=11)
    if style == "F3":
        sx = x0 + pad + tw + 0.04
        yc = base + cap / 2
        for i in range(n_frames):
            on = i == t
            fig.add_artist(Rectangle(((sx + i * (sq + gap)) / W, (yc - sq / 2) / H), sq / W, sq / H,
                                     transform=fig.transFigure, fc="white" if on else "none", ec="white",
                                     lw=0.45, alpha=1.0 if on else 0.75, zorder=11))


def fig_teaser(m, avail, load, verdict_style=None, out="teaser.pdf", pipes=None, ymax=88, legend="inside", wheel=False):
    """Fig. 1 as one figure, so frames and chart share one height. (a) a generated clip, (b) PGD through S3Cal
    at 8/255, (c) Square at 1/255 (yellow: the pixels it changed) and the motion field of a frame it did not
    touch (white: changed blocks); under each frame a gauge of the detector's score against its threshold tau,
    with a trail from the clean score. (d) flagged GVB clips still detected at 1/255 under gradient attacks and
    under every attack family (spear_figs.gap_panel_final); with verdict_style, the odds test's verdict per detector
    under its name (spear_figs.verdict_marks; "words" and "chips" add a row at the bottom)."""
    teas = [k for k in avail if m.loc[k, "role"] == "teaser"]
    if not teas:
        print("skip teaser (no teaser render)")
        return
    k = next((t for t in teas if m.loc[t, "t_untouched"] >= 0), teas[0])
    z = load(k); tau = float(z["tau"]); sc = z["scores"]
    t_show = int(z["frames"][0]); t_un = int(z["frames"][1]) if len(z["frames"]) > 1 else t_show
    extra = 0.085 if verdict_style in ("words", "chips") else 0.0   # room for a verdict row under (d)
    W, H, S, y0 = 7.0, 1.45 + extra, 1.06, 0.212 + extra   # inches: figure, image side, image bottom
    P, G = 0.03, 0.06                                       # padding inside a panel frame, gap between frames
    fig = plt.figure(figsize=(W, H))
    box = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
    xa = P
    xb = xa + S + 2 * P + G
    xc = xb + S + 2 * P + G
    xs = (xa, xb, xc, xc + S + 0.03)
    dbox = xs[3] + S + P + G                                # left edge of (d)'s frame
    hy = y0 + S + 0.016                                     # header rule (the header sits on it)
    fb, ft = y0 - 0.198 - extra, hy + 0.146                 # frame bottom / top (in)

    def frame(x0, x1):                                      # faint frame around one panel
        from matplotlib.patches import FancyBboxPatch
        fig.add_artist(FancyBboxPatch((x0 / W, fb / H), (x1 - x0) / W, (ft - fb) / H, transform=fig.transFigure,
                                      boxstyle="square,pad=0", fc="none", ec="#d3d7dc", lw=0.6, zorder=-5))
    frame(xa - P, xa + S + P)
    frame(xb - P, xb + S + P)
    frame(xc - P, xs[3] + S + P)
    frame(dbox, W - 0.004)
    frames = ((xs[0], "a", "Generated clip", None, z["clean"][0], sc[0]),
              (xs[1], "b", "Gradient attack", "8/255", z["fo"][0], sc[1]),
              (xs[2], "c", "Search attack", "1/255", z["zo"][0], sc[2]))
    for x, letter, title, tag, img, f in frames:
        ax = box(x, y0, S, S)
        show(ax, img)
        ok = f < tau
        # (c) owns the motion-vector map next to it, so its header spans both images
        header(fig, x, (2 * S + 0.03) if letter == "c" else S, hy, letter, title, tag, accent=BLUE if ok else RED, W=W, H=H)
        gx, gw = x + 0.02, S - 0.04
        gauge(fig, gx, gw, y0 - 0.056, f, tau, clean=None if letter == "a" else float(sc[0]), W=W, H=H)
        fig.text((gx + gw * (tau - 0.6) / 3.7) / W, (y0 - 0.104) / H, "$\\tau$", ha="center", va="top", fontsize=6.6,
                 color="#2b2b2b")
        word = {"a": "detected", "b": "still detected", "c": "evades"}[letter]
        fig.text((gx + gw) / W, (y0 - 0.104) / H, f"{word} \u00b7 {f:.2f}", ha="right", va="top", fontsize=6.4,
                 color=BLUE if ok else RED)
        if letter == "c":                                   # where the search changed pixels, and by how much
            levels = outline_changes(ax, z["zo"][0], z["clean"][0])
            frame_chip(fig, ax, t_show, style="F2", W=W, H=H)
            outline_tag(ax, z["zo"][0], z["clean"][0], levels, glyph="B")   # "+-1" tab fused to the outline
    ax = box(xs[3], y0, S, S)
    rgb, _, _ = flow(z["mv_zo"][t_un])
    show(ax, rgb)
    outline(ax, changed(z["mv_clean"][t_un], z["mv_zo"][t_un]), lw=0.35)
    frame_chip(fig, ax, t_un, style="F2", W=W, H=H)
    ax.text(0.03, 0.97, "H.264 MVs", transform=ax.transAxes, ha="left", va="top", fontsize=MIN_FS,
            color="white", bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.65))
    mask = changed(z["mv_clean"][t_un], z["mv_zo"][t_un])
    mv_key(fig, ax, xs[3], S, y0, int(np.asarray(mask).sum()), "M2", W, H)
    if wheel:                                               # direction key: hue = direction, brightness = length
        wa = fig.add_axes([(xs[3] + 0.035) / W, (y0 + 0.035) / H, 0.19 / W, 0.19 / H])
        g = np.linspace(-1, 1, 121); X, Y = np.meshgrid(g, -g); R = np.hypot(X, Y)
        hsv = np.stack([(np.arctan2(Y, X) / (2 * np.pi)) % 1, np.full_like(R, 0.85), np.clip(0.12 + R * 0.88, 0, 1)], -1)
        rgba = np.concatenate([hsv_to_rgb(hsv), (R <= 1)[..., None].astype(float)], -1)
        wa.imshow(rgba, interpolation="bilinear"); wa.set_axis_off()
    # optically on the gauge line of (c): baseline set so the lowercase body is centred on the bar
    fig.text((xs[3] + S / 2) / W, (y0 - 0.056 - 0.236 * 6.4 / 72) / H, "no pixel changed", ha="center",
             va="baseline", fontsize=6.4,
             color="#555555")
    # (d) reported vs. real: grouped bars with the phantom as a hatched shell
    import spear_figs as sf
    dx0 = dbox + P + 0.17                                   # room for the y-axis labels
    ax = box(dx0, y0, W - dx0 - P - 0.01, S)
    pipes = pipes or ("stream_mv", "mv_cnn", "codec_mv", "flow_ts")
    sf.gap_panel_final(ax, pipes=pipes, ds="gvb", yaxis=True, ymax=ymax, legend=legend)
    if verdict_style:
        sf.verdict_marks(ax, pipes, sf.odds_verdicts("gvb"), verdict_style)
    header(fig, dbox + P, W - dbox - 2 * P - 0.004, hy, "d", "Still detected (%)", "GenVidBench \u00b7 1/255", W=W, H=H)
    save(fig, out)


def renders():
    base = os.path.join(ROOT, "results", "pr_render")
    meta = sorted(glob.glob(os.path.join(base, "sh_*.csv")))
    if not meta:
        print("skip renders (no results/pr_render)")
        return
    m = pd.concat([pd.read_csv(f) for f in meta], ignore_index=True).set_index("task")
    avail = [k for k in m.index if os.path.exists(os.path.join(base, f"render_{k:02d}.npz"))]
    load = lambda k: np.load(os.path.join(base, f"render_{k:02d}.npz"))
    fig_teaser(m, avail, load, verdict_style="star")    # red star: the odds test flags the detector (author, 2026-10-11)
    # --- gallery: one row per generator
    for ds, out in (("gvb", "gallery_gvb.pdf"), ("aigvd", "gallery_aigvd.pdf")):
        gallery_v2([k for k in avail if m.loc[k, "role"] == "gallery" and m.loc[k, "dataset"] == ds], m, load, out)


def gallery_v2(gal, m, load, out, variant=None, hmax=8.15):
    """Figs. S2-S3 in the language of Fig. 1: one strip per generator (rows), (a) the generated clip, (b) PGD
    through S3Cal at 8/255 and (c) Square at its cost-to-evade, the attacks each with the motion field of the frame
    the search changed most (white: changed blocks). Under every frame Fig. 1's gauge of the
    detector's score against tau, with a trail from the clean score; on Square's frame the yellow outline of the
    pixels it changed (no +-levels tab, the caption gives them); one key row at the bottom. G1: rows on a white page; G2: each row on a
    faint card, with a loupe showing Square's change amplified 20x."""
    from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
    if not gal:
        return
    variant = variant or os.environ.get("FIGGAL", "G1")      # G1 chosen with the author (2026-10-07)
    rows = []
    for k in gal:
        z = load(k)
        t = int(np.argmax([changed(z["mv_clean"][u], z["mv_zo"][u]).sum() for u in range(len(z["mv_clean"]))]))
        rows.append((k, z, t))
    tau = float(rows[0][1]["tau"])
    allsc = np.r_[np.concatenate([np.asarray(r[1]["scores"], float) for r in rows]), tau]
    span = allsc.max() - allsc.min()
    lo, hi = allsc.min() - 0.07 * span, allsc.max() + 0.07 * span
    n = len(rows)
    W, L, GG, g = 6.9, 0.24, 0.11, 0.03                     # width, row-label strip, gap between groups / in a pair
    GB, RG, HB, KH = 0.2, 0.1 if variant == "G1" else 0.14, 0.2, 0.26   # gauge band, row gap, header, key row
    S = min((W - L - 2 * GG - 2 * g - 0.02) / 5, (hmax - HB - KH - n * GB - (n - 1) * RG) / n)
    used = L + 5 * S + 2 * GG + 2 * g
    xL = (W - used) / 2
    H = KH + n * (S + GB) + (n - 1) * RG + HB
    fig = plt.figure(figsize=(W, H))
    box = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
    c0 = xL + L
    xs = (c0, c0 + S + GG, c0 + 2 * S + GG + g, c0 + 3 * S + 2 * GG + g, c0 + 4 * S + 2 * GG + 2 * g)
    acc = (RED, RED, BLUE)
    top_img = KH + (n - 1) * (S + GB + RG) + GB + S
    hy = top_img + 0.016
    header(fig, xs[0], S, hy, "a", "Generated clip", None, accent=RED, W=W, H=H, tag_fs=7.4)
    header(fig, xs[1], 2 * S + g, hy, "b", "Gradient attack", "PGD via S3Cal · 8/255", accent=RED, W=W, H=H, tag_fs=7.4)
    header(fig, xs[3], 2 * S + g, hy, "c", "Search attack", "Square · cost-to-evade", accent=BLUE, W=W, H=H, tag_fs=7.4)
    halo = dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.65)
    for i, (k, z, t) in enumerate(rows):
        sc = np.asarray(z["scores"], float)
        y0 = KH + (n - 1 - i) * (S + GB + RG) + GB
        if variant == "G2":                                 # a faint card behind the row
            fig.add_artist(FancyBboxPatch(((xL + 0.02) / W, (y0 - GB - 0.01) / H), (used - 0.02) / W,
                                          (S + GB + 0.04) / H, transform=fig.transFigure, boxstyle="square,pad=0",
                                          fc="#f7f8fa", ec="#d3d7dc", lw=0.6, zorder=-5))
        name = GEN.get(m.loc[k, "generator"], m.loc[k, "generator"])
        fig.text((c0 - 0.075) / W, (y0 + S / 2) / H, name, rotation=90, ha="center", va="center", fontsize=7.2,
                 color=INK, fontweight="bold")
        frames = ((xs[0], z["clean"][0], sc[0], "a"), (xs[1], z["fo"][0], sc[1], "b"), (xs[3], z["zo"][0], sc[2], "c"))
        for x, img, f, letter in frames:
            ax = box(x, y0, S, S)
            show(ax, img)
            ok = f < tau
            gx, gw = x + 0.02, S - 0.04
            gauge(fig, gx, gw, y0 - 0.056, f, tau, clean=None if letter == "a" else float(sc[0]), lo=lo, hi=hi, W=W, H=H)
            word = "evades" if ok else "detected"              # the supplement says plain "detected"
            vt = fig.text((gx + gw) / W, (y0 - 0.104) / H, f"{word} · {f:.2f}", ha="right", va="top", fontsize=7.4,
                          color=BLUE if ok else RED)
            fig.canvas.draw()
            xt = gx + gw * (tau - lo) / (hi - lo)
            if xt + 0.05 < vt.get_window_extent(fig.canvas.get_renderer()).x0 / fig.dpi:   # tau's label where it fits
                fig.text(xt / W, (y0 - 0.104) / H, "$\\tau$", ha="center", va="top", fontsize=7.4, color="#2b2b2b")
            if letter == "c":
                outline_changes(ax, z["zo"][0], z["clean"][0], lw=1.1)     # no +-levels tab: the caption gives them
                if variant == "G2":                         # loupe: the change amplified 20x, centred on it
                    c0_, r0_, c1_, r1_ = changed_bbox(z["zo"][0], z["clean"][0])
                    amp = amplified(z["zo"][0], z["clean"][0], gain=20)
                    cx, cy = (c0_ + c1_) / 2, (r0_ + r1_) / 2
                    half = max(c1_ - c0_, r1_ - r0_) / 2 + 12
                    D = 0.36 * S
                    corner = (x + S - D - 0.03, y0 + 0.03) if cy < img.shape[0] / 2 else (x + S - D - 0.03, y0 + S - D - 0.03)
                    la = box(corner[0], corner[1], D, D)
                    la.imshow(amp, interpolation="nearest")
                    la.set_xlim(cx - half, cx + half); la.set_ylim(cy + half, cy - half)
                    la.set_xticks([]); la.set_yticks([])
                    la.patch.set_visible(False)                 # no square behind the round loupe
                    for sp in la.spines.values():
                        sp.set_visible(False)
                    clip = Circle((0.5, 0.5), 0.5, transform=la.transAxes)
                    for im in la.images:
                        im.set_clip_path(clip)
                    la.add_patch(Circle((0.5, 0.5), 0.5, transform=la.transAxes, fc="none", ec="black", lw=2.2, zorder=5))
                    la.add_patch(Circle((0.5, 0.5), 0.5, transform=la.transAxes, fc="none", ec="white", lw=1.1, zorder=6))
                    la.text(0.5, 0.06, "×20", transform=la.transAxes, ha="center", va="bottom", fontsize=MIN_FS,
                            color="white", fontweight="bold", bbox=halo, zorder=7)
        for x, key_, col in ((xs[2], "mv_fo", RED), (xs[4], "mv_zo", BLUE)):
            ax = box(x, y0, S, S)
            rgb, _, _ = flow(z[key_][t])
            show(ax, rgb)
            mask = changed(z["mv_clean"][t], z[key_][t])
            outline(ax, mask, lw=0.3)
            nchg = int(np.asarray(mask).sum())
            fig.text((x + S / 2) / W, (y0 - 0.104) / H, f"{nchg} vectors changed", ha="center", va="top",
                     fontsize=7.4, color="#555555")             # on the verdict line, clear of the map
    # key row: the gauge, the outline of changed pixels, a changed motion vector
    kfs, yk = 7.4, KH / 2 + 0.01
    items = []
    t1 = "detector score against $\\tau$ (open dot: the clean clip)"
    t2 = "pixels the search changed"
    t3 = "motion vector changed"
    r = fig.canvas.get_renderer()

    def tw(s):
        a = fig.text(0, 0, s, fontsize=kfs); fig.canvas.draw()
        w_ = a.get_window_extent(r).width / fig.dpi; a.remove(); return w_
    gw_, sw_, ig, sep = 0.42, 0.11, 0.05, 0.3
    total = gw_ + ig + tw(t1) + sep + sw_ + ig + tw(t2) + sep + sw_ + ig + tw(t3)
    x = (W - total) / 2
    gauge(fig, x, gw_, yk, lo + 0.25 * (hi - lo), lo + 0.5 * (hi - lo), clean=lo + 0.85 * (hi - lo), lo=lo, hi=hi, W=W, H=H)
    x += gw_ + ig
    fig.text(x / W, yk / H, t1, ha="left", va="center", fontsize=kfs, color="#333333"); x += tw(t1) + sep
    fig.add_artist(Rectangle((x / W, (yk - sw_ / 2) / H), sw_ / W, sw_ / H, transform=fig.transFigure, fc="none",
                             ec="black", lw=2.4))
    fig.add_artist(Rectangle((x / W, (yk - sw_ / 2) / H), sw_ / W, sw_ / H, transform=fig.transFigure, fc="none",
                             ec="#ffe100", lw=1.1))
    x += sw_ + ig
    fig.text(x / W, yk / H, t2, ha="left", va="center", fontsize=kfs, color="#333333"); x += tw(t2) + sep
    fig.add_artist(Rectangle(((x - 0.012) / W, (yk - sw_ / 2 - 0.012) / H), (sw_ + 0.024) / W, (sw_ + 0.024) / H,
                             transform=fig.transFigure, fc="#1a0606", ec="none"))
    fig.add_artist(Rectangle((x / W, (yk - sw_ / 2) / H), sw_ / W, sw_ / H, transform=fig.transFigure, fc="#1a0606",
                             ec="white", lw=0.6))
    x += sw_ + ig
    fig.text(x / W, yk / H, t3, ha="left", va="center", fontsize=kfs, color="#333333")
    save(fig, out)




# ---------------------------------------------------------------------------------------------------------------
# Fig. 1 as a two-row banner (2026-10-13, layout A picked by the author). Rows by scope, one visual language:
#   row 1, one GenVidBench clip against STREAM-MV at 1/255: (a) the clip, (b) the gradient attack, (c) a search that
#          keeps its gains, (d) STREAM-MV's realized score around the clip, (e) the motion vectors STREAM-MV reads in a
#          frame the search left untouched;
#   row 2, every flagged GenVidBench clip at 1/255: (f) still detected per detector (gradient evaluation vs every
#          family, phantom hatched), (g) STREAM-MV's by headroom, with PGD along random directions.
# Five equal squares in row 1, two equal charts in row 2. Under each square a two-line slot (a score gauge, or the
# panel's key); each chart has its key in a band under its header.
BANNER_CLIP = "vc-28c788ae-3d5d-53ae-9a79-8fe39ea71527"    # the author's pick among 13 candidates by rule (2026-10-13)
BANNER_PIPES = ("stream_mv", "mv_cnn", "mv_mobile", "codec_mv", "stream")   # by phantom size, control last (2026-10-14)
TWIN_C = "#8f969d"
CI_LW = 1.0                                                   # 95% interval whiskers in both charts of the banner


def margin_panel(ax, pipe="stream_mv", ds="gvb", budget=1, fs=MIN_FS, ymax=104, labels_on="legend", twin="under"):
    """Fig. 1(g): still detected at budget/255 against the headroom z, in Fig. 1(d)'s encoding: the gradient attack
    through the main proxy (PGD + APGD, 60 checks; tint), every attack family (solid), the gap hatched as the
    phantom, and the random twin (PGD along random directions, as many checks; dashed grey). 95% bootstrap
    intervals over clips. Returns the key's handles and labels."""
    import spear_figs as sf
    from matplotlib.patches import Polygon, Patch
    from matplotlib.lines import Line2D
    plt.rcParams["hatch.linewidth"] = 0.5
    edges = [-np.inf, 1, 2, 3, 4, 6, np.inf]
    labels = ["<1", "1–2", "2–3", "3–4", "4–6", ">6"]
    w = sf.table(pipe).copy()
    w = w.loc[[ds]] if ds in w.index.get_level_values(0) else w.iloc[:0]
    w = w[w.z.notna()]
    gfam = [f"pgd_{sf.PRIMARY[pipe]}", f"apgd_{sf.PRIMARY[pipe]}"]
    w["GRAD"] = w[[c for c in gfam if c in w]].min(axis=1)
    q = sf.checks_to_evade(pipe, "pgd_rand_many").reindex(w.index)
    w["TWIN"] = np.where(q.notna(), np.where(q <= 61, 0.0, np.inf), np.nan)       # cost <= budget iff it evades
    b = pd.cut(w.z, edges, labels=False, right=False)
    col = PIPE[pipe]
    tint, edge, dark = sf.lighten(col, 0.55), sf.lighten(col, 0.1), sf._darken(col, 0.42)
    curves = {}
    for c in ("GRAD", "ALL", "TWIN"):
        xs, m, lo, hi = [], [], [], []
        for i in range(len(labels)):
            v = w.loc[b == i, c].dropna()
            if len(v) >= 5:
                r = sf.rate((v > budget).to_numpy(float))
                xs.append(i); m.append(100 * r[0]); lo.append(100 * r[1]); hi.append(100 * r[2])
        curves[c] = tuple(np.array(a) for a in (xs, m, lo, hi))
    (xg, mg, _, _), (xa, ma, _, _) = curves["GRAD"], curves["ALL"]
    xx = np.intersect1d(xg, xa)
    top, bot = mg[np.isin(xg, xx)], ma[np.isin(xa, xx)]
    ax.add_patch(Polygon(np.r_[np.c_[xx, top], np.c_[xx[::-1], bot[::-1]]], closed=True, facecolor=sf.lighten(col, 0.86),
                         edgecolor=edge, hatch="//////", lw=0, zorder=1))
    xt, mt, lot, hit = curves["TWIN"]
    if twin == "band":                                      # its 95% interval as a band, the dashed median inside
        ax.fill_between(xt, lot, hit, color=sf.lighten(TWIN_C, 0.55), alpha=0.55, lw=0, zorder=1.5)
        ax.plot(xt, mt, color=TWIN_C, lw=1.3, ls=(0, (3.0, 1.6)), zorder=2)
    elif twin == "over":                                    # drawn over the gradient line: where they coincide
        from matplotlib import patheffects as _pe           # its dashes run along it
        ax.plot(xt, mt, color=TWIN_C, lw=1.2, ls=(0, (3.0, 1.6)), zorder=5.5, solid_capstyle="butt",
                path_effects=[_pe.Stroke(linewidth=2.4, foreground="white"), _pe.Normal()])
    else:
        ax.plot(xt, mt, color=TWIN_C, lw=1.5, ls=(0, (3.0, 1.6)), marker="o", ms=3.8, mfc="white", mec=TWIN_C, mew=1.1,
                zorder=3)
    for c, lc, mfc, ec in (("GRAD", edge, "white", dark), ("ALL", col, col, dark)):   # GRAD: the phantom's top edge
        x, m, lo, hi = curves[c]
        ax.plot(x, m, color=lc, lw=2.0, marker="o", ms=4.2, mfc=mfc, mec=lc if mfc == "white" else "white",
                mew=1.2 if mfc == "white" else 0.6, zorder=4, solid_capstyle="round")
        for xi, l, h in zip(x, lo, hi):
            ax.plot([xi, xi], [l, h], color=ec, lw=CI_LW, zorder=3, solid_capstyle="butt")      # under lines and dots
            for e in (l, h):
                ax.plot([xi - 0.07, xi + 0.07], [e, e], color=ec, lw=CI_LW, zorder=3, solid_capstyle="butt")
    ax.set_xlim(-0.4, len(labels) - 0.6); ax.set_ylim(0, ymax)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=fs, color="#333333")
    ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels(["0", "", "50", "", "100"], fontsize=fs)
    ax.tick_params(axis="x", length=0, pad=2.0); ax.tick_params(axis="y", length=0, pad=1.5, colors="#777777")
    ax.grid(axis="y", zorder=0, lw=0.4, color="#ececee")
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#9aa0a6"); ax.spines["bottom"].set_linewidth(0.6)
    ax.set_xlabel("headroom $z$ of the clip (noise units)", fontsize=fs, labelpad=1.0, color="#333333")
    from matplotlib import patheffects as pe
    halo = [pe.withStroke(linewidth=2.2, foreground="white")]
    gap = top - bot                                          # the phantom, centred on the widest stretch of the area
    j = int(np.argmax(np.minimum(gap[:-1], gap[1:]))) if len(gap) > 1 else 0
    xm = (xx[j] + xx[j + 1]) / 2 if j + 1 < len(xx) else xx[j]
    ym = (np.interp(xm, xx, top) + np.interp(xm, xx, bot)) / 2
    ax.text(xm, ym, "phantom", ha="center", va="center", fontsize=fs + 0.8, style="italic", color=dark, zorder=7,
            path_effects=halo)
    if labels_on in ("direct", "leader", "swatch"):          # each line named next to itself
        import matplotlib.transforms as mtrans
        fig = ax.figure

        def along(xs_, ys_, x0, x1, text, side, color, dpt=4.5):
            """text centred on the segment of (xs_, ys_) between x0 and x1, rotated to it, dpt points to one side."""
            y0_, y1_ = np.interp(x0, xs_, ys_), np.interp(x1, xs_, ys_)
            p0, p1 = ax.transData.transform([(x0, y0_), (x1, y1_)])
            ang = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
            nx, ny = -np.sin(np.radians(ang)), np.cos(np.radians(ang))
            off = mtrans.offset_copy(ax.transData, fig=fig, x=side * dpt * nx, y=side * dpt * ny, units="points")
            ax.text((x0 + x1) / 2, (y0_ + y1_) / 2, text, ha="center", va="bottom" if side > 0 else "top",
                    rotation=ang, rotation_mode="anchor", transform=off, fontsize=fs, color=color, zorder=7,
                    path_effects=halo)
        # horizontal labels, each in its own open region next to its own line, clear of the error bars:
        # random directions in the empty upper left, gradient attack inside the hatch under its line, every family
        # further right low in the hatch, above its own line (so the two red labels never read as one row)
        hi_g = curves["GRAD"][3]
        y_tw = max(np.interp(1.0, xt, mt), hi_g[np.searchsorted(xg, 1)]) + 14
        spec = [  # (text, colour, text left edge and centre height, point on its own line, the line's style)
            ("random directions", "#5f666d", (0.12, y_tw), (0.8, np.interp(0.8, xt, mt)),
             dict(color=TWIN_C, lw=1.5, ls=(0, (3.0, 1.6)), marker="o", ms=3.8, mfc="white", mec=TWIN_C, mew=1.1)),
            ("gradient attack", dark, (1.12, np.interp(1.6, xg, mg) * 0.45), (1.62, np.interp(1.62, xg, mg)),
             dict(color=edge, lw=2.0, marker="o", ms=4.2, mfc="white", mec=edge, mew=1.2)),
            ("every family", dark, (3.15, 22), (3.5, np.interp(3.5, xa, ma)),
             dict(color=col, lw=2.0, marker="o", ms=4.2, mfc=col, mec="white", mew=0.6)),
        ]
        fig_ = ax.figure
        upx = (ax.get_xlim()[1] - ax.get_xlim()[0]) / (ax.get_position().width * fig_.get_figwidth() * 72)   # data/pt
        for text, tc, (tx, ty), (px, py), sty in spec:
            x_text = tx
            if labels_on == "swatch":                           # a 14 pt sample of the line, then the text
                sw = 14 * upx
                ax.plot([tx, tx + sw], [ty, ty], zorder=8, solid_capstyle="butt",
                        **{k: v for k, v in sty.items() if k not in ("marker", "ms", "mfc", "mec", "mew")})
                ax.plot([tx + sw / 2], [ty], zorder=9, linestyle="none",
                        **{k: v for k, v in sty.items() if k in ("marker", "ms", "mfc", "mec", "mew")})
                x_text = tx + sw + 3 * upx
            t = ax.text(x_text, ty, text, ha="left", va="center", fontsize=fs, color=tc, zorder=7, path_effects=halo)
            if labels_on == "leader":                           # a line from the text's nearest edge to its own curve
                fig_.canvas.draw(); bb = t.get_window_extent().transformed(ax.transData.inverted())
                qx = min(max(px, bb.x0), bb.x1)
                qy = bb.y0 if py < bb.y0 else bb.y1
                ax.annotate("", xy=(px, py), xytext=(qx, qy), zorder=6,
                            arrowprops=dict(arrowstyle="-", color=sty["color"], lw=1.0, shrinkA=1.0, shrinkB=3.0))
                ax.plot([px], [py], "o", ms=2.0, color=sty["color"], zorder=6)
    hs = [Line2D([], [], color=edge, lw=2.0, marker="o", ms=4.2, mfc="white", mec=edge, mew=1.2),
          Line2D([], [], color=col, lw=2.0, marker="o", ms=4.2, mfc=col, mec="white", mew=0.6),
          Line2D([], [], color=TWIN_C, lw=1.5, ls=(0, (3.0, 1.6)), marker="o", ms=3.8, mfc="white", mec=TWIN_C, mew=1.1)]
    if twin == "band":
        hs[2] = (Patch(facecolor=sf.lighten(TWIN_C, 0.55), alpha=0.55, lw=0),
                 Line2D([], [], color=TWIN_C, lw=1.3, ls=(0, (3.0, 1.6))))
    elif twin == "over":
        hs[2] = Line2D([], [], color=TWIN_C, lw=1.2, ls=(0, (3.0, 1.6)))
    # the key uses (f)'s terms, in this detector's own colours; the phantom is named on its area, not in the key
    return hs, ["gradient evaluation", "all attacks", "random twin"], curves


def chart_key(fig, ax, handles, labels, y_in, H, fs=MIN_FS, hmap=None):
    """A key centred over its plot, in the band between the panel header and the plot (y_in: band centre, in)."""
    from matplotlib.legend_handler import HandlerTuple
    pos = ax.get_position()
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(pos.x0 + pos.width / 2, y_in / H), ncol=len(labels),
               frameon=False, fontsize=fs, handlelength=1.2, handleheight=0.8, handletextpad=0.3, columnspacing=0.9,
               borderaxespad=0, handler_map={tuple: HandlerTuple(ndivide=None), **(hmap or {})})


def slice_marks(fig, x0, w, yc, W, H, fs=MIN_FS):
    """Row 2's mark key, one line under (f): the budget (dashed diamond), the clean clip, the gradient step. Laid out
    from measured text widths: each text 0.03 in after its mark, equal gaps between the items, centred in w."""
    ax = fig.add_axes([x0 / W, (yc - 0.06) / H, w / W, 0.12 / H]); ax.axis("off")
    ax.set_xlim(0, w); ax.set_ylim(-0.06, 0.06)
    r, pad = 0.032, 0.03
    marks = (("budget", 2 * r), ("clip", 3.2 / 72), ("step", 5.6 / 72))           # (text, mark width in inches)
    tw = []
    for t, _ in marks:
        h = fig.text(0, 0, t, fontsize=fs); fig.canvas.draw()
        tw.append(h.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi); h.remove()
    used = sum(mw + pad + t for (_, mw), t in zip(marks, tw))
    gap = min(0.10, (w - used) / 2)
    x = (w - used - 2 * gap) / 2
    for (text, mw), t in zip(marks, tw):
        if text == "budget":
            dia = ([x + 2 * r, x + r, x, x + r, x + 2 * r], [0, r, 0, -r, 0])
            ax.plot(*dia, lw=2.0, c="white", zorder=3, clip_on=False)
            ax.plot(*dia, ls=(0, (2, 1.2)), lw=0.8, c="#111111", zorder=4, clip_on=False)
        elif text == "clip":
            ax.plot([x + mw / 2], [0], "o", ms=3.2, color="#111111", mec="white", mew=0.6, clip_on=False)
        else:
            ax.plot([x + mw / 2], [0], "o", ms=5.6, color="#111111", zorder=4, clip_on=False)
            ax.plot([x + mw / 2], [0], "o", ms=4.2, color="#8a8a8a", mec="white", mew=0.8, zorder=5, clip_on=False)
        ax.text(x + mw + pad, _bl(0.0, fs), text, ha="left", va="baseline", fontsize=fs)
        x += mw + pad + t + gap


def _bl(yc, fs):
    """Baseline (in) that centres a line of text optically on yc: half the cap height below it."""
    return yc - 0.33 * fs / 72


def _textw(fig, s, fs):
    t = fig.text(0, 0, s, fontsize=fs); fig.canvas.draw()
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    t.remove()
    return w


def slice_at(g, levels, extent=None):
    """The slice at a smaller budget of `levels` gray levels: the central part of a grid computed at g.eps_levels,
    rescaled so that the budget is again |a| + |b| <= 1 (the realized cells follow, see cell_table)."""
    f = float(g.eps_levels.iloc[0]) / levels
    lim = float(g.a.abs().max()) / f if extent is None else min(float(g.a.abs().max()), extent / f)
    g = g[(g.a.abs() <= lim + 1e-9) & (g.b.abs() <= lim + 1e-9)].copy()
    g["a"] *= f; g["b"] *= f; g["eps_levels"] = float(levels)
    return g.reset_index(drop=True)


def slice_key2(fig, x, S, y0, W, H, fs=MIN_FS):
    """Two-line key under a slice: the colour scale with its words at the ends (on the gauges' line), then the
    marks (budget, clip, step)."""
    x0, x1, yc = x + 0.02, x + S - 0.02, y0 - 0.09
    we, wd = _textw(fig, "evades", fs), _textw(fig, "detected", fs)
    bx0, bx1, h = x0 + we + 0.035, x1 - wd - 0.035, 0.05
    cax = fig.add_axes([bx0 / W, (yc - h / 2) / H, (bx1 - bx0) / W, h / H])
    cax.imshow(np.linspace(0, 1, 256)[None, :], cmap=SCORE_CMAP, aspect="auto", extent=(0, 1, 0, 1)); cax.axis("off")
    cax.plot([0.5, 0.5], [-0.25, 1.25], color="#2b2b2b", lw=0.75, clip_on=False)      # tau, where the scale turns
    fig.text(x0 / W, _bl(yc, fs) / H, "evades", ha="left", va="baseline", fontsize=fs, color=BLUE)
    fig.text(x1 / W, _bl(yc, fs) / H, "detected", ha="right", va="baseline", fontsize=fs, color=RED)
    slice_marks(fig, x0, S - 0.04, y0 - 0.20, W, H, fs=fs)


def stream_window(path, cell=8):
    """Fig. 1(e) from experiments/stream_mv_field.py's npz: the accumulated motion vectors STREAM-MV reads (clipped at
    +-20 px, as its loader does), in the test frame the search left untouched where most of them changed, as the mean
    vector of each cell x cell block. Hue: direction (as the wheel, up = 90 degrees); brightness: length, saturating at
    the clip. Blocks whose vector (as read) changed in most of their pixels keep their colour; the rest are grey at
    the same brightness. Returns rgb, the changed blocks, the frame, whether it was untouched, and the share of
    pixels whose vector (as read) changed."""
    from phantom import stream
    z = np.load(path)
    touched, tests = z["touched"], set(z["test_positions"].tolist())
    a, b = z["acc_clean"].astype(np.int32), z["acc_zo"].astype(np.int32)
    T, H, W = a.shape[:3]
    read = lambda v: stream.mv_u8(v)                       # what the network reads, per pixel
    share = np.array([(read(a[t]) != read(b[t])).any(-1).mean() for t in range(T)])
    cand = [t for t in range(T) if touched[t] == 0 and share[t] > 0]
    untouched = bool(cand)
    pool = [t for t in cand if t in tests] or cand or [t for t in range(T) if t in tests]
    t = max(pool, key=lambda t: share[t])
    ch = (read(a[t]) != read(b[t])).any(-1).reshape(H // cell, cell, W // cell, cell).mean((1, 3)) > 0.5
    v = np.clip(b[t], -stream.MV_CLIP, stream.MV_CLIP).astype(np.float32).reshape(H // cell, cell, W // cell, cell, 2)
    v = v.mean((1, 3))
    dx, dy = v[..., 0], v[..., 1]
    mag = np.hypot(dx, dy)
    val = np.clip(0.32 + 0.68 * mag / stream.MV_CLIP, 0, 1)   # floor: short vectors still show their hue
    hsv = np.stack([(np.arctan2(-dy, dx) / (2 * np.pi)) % 1, np.where(ch, 0.85, 0.0), np.where(ch, val, 0.8 * val)], -1)
    return hsv_to_rgb(hsv), ch, t, untouched, float(share[t])           # colour where the vector changed, else grey


def outline_mask(ax, mask, color="white", lw=0.8):
    """Outline (dark halo) of a boolean image's region, smoothed by a closing, holes outlined thinner, as
    outline_changes draws the changed pixels."""
    from matplotlib import patheffects as pe
    from scipy import ndimage
    m = ndimage.binary_closing(np.pad(mask, 2), structure=np.ones((3, 3)))[2:-2, 2:-2]
    outer = ndimage.binary_fill_holes(m)
    for region, w in ((outer, lw), (outer & ~m, lw * 0.5)):
        if region.any():
            cs = ax.contour(np.pad(region, 1).astype(float), levels=[0.5], colors=[color], linewidths=w,
                            extent=(-1.5, region.shape[1] + 0.5, region.shape[0] + 0.5, -1.5))
            cs.set_path_effects([pe.Stroke(linewidth=w + 1.5, foreground="black"), pe.Normal()])


def direction_wheel(fig, x, y, d, W, H):
    """The motion map's key: hue = direction, brightness = length (inches; lower-left corner and side)."""
    wa = fig.add_axes([x / W, y / H, d / W, d / H])
    gg = np.linspace(-1, 1, 121); X, Y = np.meshgrid(gg, -gg); Rr = np.hypot(X, Y)
    hsv = np.stack([(np.arctan2(Y, X) / (2 * np.pi)) % 1, np.full_like(Rr, 0.85), np.clip(0.32 + Rr * 0.68, 0, 1)], -1)
    wa.imshow(np.concatenate([hsv_to_rgb(hsv), (Rr <= 1)[..., None].astype(float)], -1), interpolation="bilinear")
    from matplotlib.patches import Circle                  # a white ring, dark on its outside: clear of any map colour
    wa.add_patch(Circle((60, 60), 61.5, fc="none", ec="white", lw=1.0, clip_on=False, zorder=3))
    wa.add_patch(Circle((60, 60), 64.5, fc="none", ec="#111111", lw=0.6, clip_on=False, zorder=3))
    wa.set_axis_off()


def even_xlabels(ax, pipes, verdicts, star_pt=4.5, max_shift=0.32):
    """Shift the x tick labels of a bar panel so the gaps between neighbouring labels are equal (author, 2026-10-14:
    names too close). A flagged label is measured with its star (star_pt after it, as verdict_marks places it); the
    outer edges of the first and last labels stay put, and no label moves more than max_shift of a group spacing."""
    from matplotlib.transforms import ScaledTranslation
    fig = ax.figure
    fig.canvas.draw()
    labs = ax.get_xticklabels()
    r = fig.canvas.get_renderer()
    pt = fig.dpi / 72
    ext = [lab.get_window_extent(r) for lab in labs]
    wid = [(e.x1 - e.x0) / pt + (star_pt if verdicts.get(p) == "flag" else 0.0) for e, p in zip(ext, pipes)]
    cen = [(e.x0 + e.x1) / 2 / pt + (star_pt / 2 if verdicts.get(p) == "flag" else 0.0) for e, p in zip(ext, pipes)]
    left, right = cen[0] - wid[0] / 2, cen[-1] + wid[-1] / 2
    gap = (right - left - sum(wid)) / (len(wid) - 1)
    pitch = (ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0]) / pt
    x = left
    for lab, w, c in zip(labs, wid, cen):
        d = float(np.clip(x + w / 2 - c, -max_shift * pitch, max_shift * pitch))
        lab.set_transform(lab.get_transform() + ScaledTranslation(d / 72, 0, fig.dpi_scale_trans))
        x += w + gap


def fig_banner(load_render, slice_g, window, verdict_style="star", out="banner.pdf", fs=8.0, head_fs=8.85, tag_fs=8.0,
               grouping="pairs", slice_extent=2.5,         # author, 2026-10-14: by attack, slice zoomed out
               f_title="Gradient evaluations overstate robustness",        # claim titles (author, 2026-10-14)
               g_title="Gradient attacks track random directions", gstyle="band",   # band: author's pick
               bars="shell", nums=True, twin="band",            # twin as a band: author's pick (2026-10-14)
               chart_letters=("f", "g"),                        # row 2's letters; ("a", "b") when it is its own figure
               full_canvas=False,                               # save the whole W x H canvas (banner_split crops it)
               charts=True):                                    # draw row 2 (the two charts)
    """Fig. 1, layout A (see the block comment above). load_render() -> the banner clip's render npz; slice_g: its
    realized-score grid for STREAM-MV (any budget; drawn at 1/255); window: stream_window()'s output."""
    import spear_figs as sf
    from matplotlib.patches import FancyBboxPatch, Rectangle
    z = load_render(); tau = float(z["tau"]); sc = z["scores"]
    s_b = float(z["score_fo1"])
    W, P, G = 7.0, 0.03, 0.06                          # inches: figure width, padding inside a frame, gap between frames
    # row 1 panels and how they are framed: none (five frames), stages (clip and attacks | the two explanations),
    # pairs (the clip | each attack with the panel that explains it); letters follow the left-to-right order
    groups = {"none": [["clip"], ["grad"], ["search"], ["slice"], ["window"]],
              "stages": [["clip", "grad", "search"], ["slice", "window"]],
              "pairs": [["clip"], ["grad", "slice"], ["search", "window"]]}[grouping]
    g_in = 0.10                                        # gap between two panels inside one frame
    S1 = (W - 0.004 - len(groups) * 2 * P - (5 - len(groups)) * g_in - (len(groups) - 1) * G) / 5   # square side
    S2, slot, head, band, yax = 0.78, 0.29, 0.18, 0.18, 0.29    # row 2 chart height, slot, header, key band, y labels
    ykey = lambda y0: y0 + S2 - (band - 0.006) / 2           # key centre: midway between the rule's foot and the plot
    slot2 = slot + 0.04                                 # row 2: room for the star key under (f)'s names
    gt = {"band": 0.14, "rules": 0.15, "border": 0.075}[gstyle]   # row 1: room for each frame's group title
    gtitles = {"none": None, "stages": ["One clip and its attacks", "Why"],
               "pairs": ["Input", "Gradient attack", "Search attack"]}[grouping]
    if not gtitles:
        gt = 0.0
    r1, r2 = slot + S1 + head + gt, slot2 + S2 + head
    Gv = 0.04                                          # vertical gap between the rows
    H = r1 + Gv + r2
    fig = plt.figure(figsize=(W, H))
    box = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])

    def frame(x0, x1, yb, yt):
        fig.add_artist(FancyBboxPatch((x0 / W, yb / H), (x1 - x0) / W, (yt - yb) / H, transform=fig.transFigure,
                                      boxstyle="square,pad=0", fc="none", ec="#9aa1a9", lw=0.75, zorder=1))   # over the title band
    # ---------------- row 1: one clip ----------------
    yb = r2 + Gv; y0 = yb + slot; hy = y0 + S1 + 0.016
    X, LET, x = {}, {}, P
    for gi, grp in enumerate(groups):
        x0 = x
        for j, name in enumerate(grp):
            LET[name] = "abcde"[len(X)]                    # letters in reading order
            X[name] = x
            x += S1 + (g_in if j < len(grp) - 1 else 0.0)
        frame(x0 - P, x + P, yb + 0.004, yb + r1 - 0.004)
        if gtitles:                                        # the group's title, styled with its frame
            fx0, fx1, ftop = x0 - P, x + P, yb + r1 - 0.004
            tw_ = _textw(fig, gtitles[gi], head_fs) * 1.04  # bold runs a little wider than the regular measure
            if gstyle == "band":                           # a light strip filling the frame's title band
                fig.add_artist(Rectangle((fx0 / W, (ftop - gt) / H), (fx1 - fx0) / W, gt / H, transform=fig.transFigure,
                                         fc="#e9ecf0", ec="none", zorder=-4))
                from matplotlib.textpath import TextPath
                from matplotlib.font_manager import FontProperties
                cap = TextPath((0, 0), "H", size=head_fs, prop=FontProperties(family=plt.rcParams["font.serif"][0],
                                                                         size=head_fs, weight="bold")).get_extents().height / 72
                fig.text(x0 / W, (ftop - gt / 2 - cap / 2 - 0.006) / H, gtitles[gi], ha="left", va="baseline", fontsize=head_fs,
                         fontweight="bold", color=INK)                  # cap height centred; left edge on the tabs
            elif gstyle == "rules":                        # centred, with rules out to the frame's edges
                cx, yr = (fx0 + fx1) / 2, ftop - 0.075
                fig.text(cx / W, yr / H, gtitles[gi], ha="center", va="center", fontsize=head_fs, fontweight="bold",
                         color=INK)
                for xa, xb in ((fx0 + 0.06, cx - tw_ / 2 - 0.07), (cx + tw_ / 2 + 0.07, fx1 - 0.06)):
                    fig.add_artist(plt.Line2D([xa / W, xb / W], [yr / H] * 2, color="#9aa1a9", lw=0.75,
                                              transform=fig.transFigure))
            else:                                          # on the border: a gap in the frame's top line
                lx = fx0 + 0.10
                fig.add_artist(Rectangle(((lx - 0.05) / W, (ftop - 0.012) / H), (tw_ * 1.06 + 0.11) / W, 0.024 / H,
                                         transform=fig.transFigure, fc="white", ec="none", zorder=-3))
                fig.text(lx / W, ftop / H, gtitles[gi], ha="left", va="center", fontsize=head_fs, fontweight="bold",
                         color=INK, zorder=5)
        x += 2 * P + G
    vals = [float(sc[0]), s_b, float(sc[2]), tau]
    span = max(vals) - min(vals)
    lo, hi = min(vals) - 0.18 * span, max(vals) + 0.18 * span
    cells = (("clip", "Generated clip", None, z["clean"][0], float(sc[0]), "detected"),
             ("grad", "Attacked clip" if gtitles else "Gradient attack", None, z["fo1"][0], s_b, "detected"),
             ("search", "Attacked clip" if gtitles else "Search attack", None, z["zo"][0], float(sc[2]), "evades"))
    for name, title, tag, img, f, word in cells:
        x, letter = X[name], LET[name]
        ax = box(x, y0, S1, S1)
        show(ax, img)
        ok = f < tau
        header(fig, x, S1, hy, letter, title, tag, accent=BLUE if ok else RED, W=W, H=H, fs=head_fs, tag_fs=tag_fs, clear_desc=True)
        gx, gw = x + 0.02, S1 - 0.04
        gauge(fig, gx, gw, y0 - 0.09, f, tau, clean=None if name == "clip" else float(sc[0]), lo=lo, hi=hi, W=W, H=H)
        fig.text((gx + gw * (tau - lo) / (hi - lo)) / W, _bl(y0 - 0.20, fs) / H, "$\\tau$", ha="center", va="baseline",
                 fontsize=fs, color="#2b2b2b")
        fig.text((gx + gw) / W, _bl(y0 - 0.20, fs) / H, word, ha="right", va="baseline", fontsize=fs,
                 color=BLUE if ok else RED)
        if name == "search":                                # where the search changed pixels (by one gray level)
            outline_changes(ax, img, z["clean"][0], lw=0.8)
    g1 = slice_at(slice_g, 1, slice_extent)                # the realized score around the clip at 1/255
    tip = g1.loc[((g1.a - 1) ** 2 + g1.b ** 2).idxmin()]
    ax = box(X["slice"], y0, S1, S1)
    _, ok = slice_panel(ax, g1, "stream_mv", letter=None, thumb=None, fs=fs, share_label=False,
                        note="step evades" if tip.score < tip.tau else "step detected")
    header(fig, X["slice"], S1, hy, LET["slice"], "Around the clip", None, accent=BLUE if ok else RED, W=W, H=H,
           fs=head_fs, tag_fs=tag_fs, clear_desc=True)
    slice_key2(fig, X["slice"], S1, y0, W, H, fs=fs)
    rgb, mask, t_w, untouched, share = window              # (e) what the detector reads, in an untouched frame
    ax = box(X["window"], y0, S1, S1)
    show(ax, rgb)
    ax.set_xlim(-0.5, mask.shape[1] - 0.5); ax.set_ylim(mask.shape[0] - 0.5, -0.5)
    ink_label(ax, 0.035, 0.965, "no pixel changed" if untouched else f"frame {t_w}", fs, corner="tl")
    wd = 0.17 * S1 / 1.02
    direction_wheel(fig, X["window"] + S1 - 0.035 - wd, y0 + 0.035, wd, W, H)
    header(fig, X["window"], S1, hy, LET["window"], "Motion vectors", None, W=W, H=H, fs=head_fs, tag_fs=tag_fs, clear_desc=True)
    t1, t2, sw, ig = f"{share:.0%} changed", "unchanged", 0.08, 0.04   # key, two lines: colour = changed, grey = not
    blockw = sw + ig + max(_textw(fig, t1, fs), _textw(fig, t2, fs))
    kx = X["window"] + (S1 - blockw) / 2
    for yk, t, kind in ((y0 - 0.09, t1, "hue"), (y0 - 0.20, t2, "grey")):
        if kind == "hue":
            gg = np.linspace(-1, 1, 41); Xg, Yg = np.meshgrid(gg, -gg)
            sa = fig.add_axes([kx / W, (yk - sw / 2) / H, sw / W, sw / H])          # a colour swatch: the wheel's hues
            sa.imshow(hsv_to_rgb(np.stack([(np.arctan2(Yg, Xg) / (2 * np.pi)) % 1, np.full_like(Xg, 0.85),
                                           np.full_like(Xg, 0.9)], -1)), interpolation="bilinear")
            sa.set_xticks([]); sa.set_yticks([])
            for sp in sa.spines.values():
                sp.set_linewidth(0.4); sp.set_color("#444444")
        else:
            fig.add_artist(Rectangle((kx / W, (yk - sw / 2) / H), sw / W, sw / H, transform=fig.transFigure, fc="#9a9a9a",
                                     ec="#444444", lw=0.4))
        fig.text((kx + sw + ig) / W, _bl(yk, fs) / H, t, ha="left", va="baseline", fontsize=fs, color="#444444")
    if charts:                                         # row 2 (False: the clip row only, nothing hidden)
        # ---------------- row 2: every flagged clip ----------------
        y0 = slot2; hy = y0 + S2 + 0.016
        half = 3.80                                            # (f) | (g) split: (f) needs room for five names
        for fx0, fx1 in ((0.0, half), (half + G, W - 0.004)):
            frame(fx0, fx1, 0.004, r2 - 0.004)
        fx0, fx1 = 0.0, half                                   # (f) still detected per detector
        ax = box(fx0 + yax, y0, fx1 - fx0 - yax - P - 0.006, S2 - band)
        hs = sf.gap_panel_final(ax, pipes=BANNER_PIPES, ds="gvb", yaxis=True, ymax=116, legend="none", fs=fs, ci_lw=CI_LW,
                                bars=bars, nums=nums)
        ax.tick_params(labelsize=fs)
        ax.set_yticklabels([{0: "0", 50: "50", 100: "100%"}.get(int(round(t)), "") for t in ax.get_yticks()], fontsize=fs)
        if verdict_style:
            even_xlabels(ax, BANNER_PIPES, sf.odds_verdicts("gvb"))   # equal gaps between the names, stars included
            sf.verdict_marks(ax, BANNER_PIPES, sf.odds_verdicts("gvb"), verdict_style, fs=fs)
        chart_key(fig, ax, hs, ["gradient evaluation", "all attacks", "phantom"], ykey(y0), H, fs=fs)
        ax_f = ax
        header(fig, fx0 + P, fx1 - fx0 - 2 * P, hy, chart_letters[0], f_title, "GenVidBench", W=W, H=H,
               fs=head_fs, tag_fs=tag_fs, clear_desc=True)
        fx0, fx1 = half + G, W - 0.004                         # (g) STREAM-MV by headroom, on (f)'s baseline
        ax = box(fx0 + yax, y0, fx1 - fx0 - yax - P - 0.006, S2 - band)
        hs, labs, _ = margin_panel(ax, "stream_mv", "gvb", 1, fs=fs, labels_on="legend", twin=twin)
        ax.xaxis.labelpad = 3.5                                # its axis title and (f)'s star key clear the names
        ax.tick_params(labelsize=fs)
        ax.set_yticklabels(["0", "", "50", "", "100%"], fontsize=fs)
        from matplotlib.legend_handler import HandlerTuple as _HT
        chart_key(fig, ax, hs, labs, ykey(y0), H, fs=fs, hmap={hs[2]: _HT(ndivide=1)} if twin == "band" else None)
        ax_g = ax
        if verdict_style == "star":                            # what a star means, on the line of (g)'s axis title
            fig.canvas.draw()
            bb = ax_g.xaxis.label.get_window_extent(fig.canvas.get_renderer())
            yk_star = (bb.y0 + bb.y1) / 2 / fig.dpi
            ax = ax_f
        if verdict_style == "star":                            # what a star means, under the detector names
            pos = ax.get_position()
            kt = "phantom predicted (odds test)"                 # the result a star stands for (author, 2026-10-14)
            tw, sw = _textw(fig, kt, fs), 0.11
            kx = (pos.x0 + pos.x1) / 2 * W - (sw + tw) / 2
            yk = yk_star
            fig.add_artist(plt.Line2D([(kx + 0.045) / W], [yk / H], marker="*", ms=6.0, mew=0, color="#b3261e",
                                      transform=fig.transFigure))
            fig.text((kx + sw) / W, yk / H, kt, ha="left", va="center", fontsize=fs, color="#444444")
            ax = ax_g
        header(fig, fx0 + P, fx1 - fx0 - 2 * P, hy, chart_letters[1], g_title, "STREAM-MV",
               W=W, H=H, fs=head_fs, tag_fs=tag_fs, clear_desc=True)
    if full_canvas:                                    # inches map to PDF points exactly (no tight bounding box)
        fig.savefig(os.path.join(FIG, out))
        plt.close(fig)
    else:
        save(fig, out)
    fig.rows = {"W": W, "H": H, "row2_top": r2, "row1_bottom": r2 + Gv}   # inches, for banner_split's crop
    return fig


def banner(out="banner.pdf", **kw):
    """Fig. 1 from the banner clip's three jobs: render_banner_pick (frames, scores), landscape_banner_pick (slices),
    stream_mv_field_banner (STREAM-MV's motion vectors)."""
    rp = glob.glob(os.path.join(ROOT, "results", "render_banner_pick", "render_*.npz"))
    lp = sorted(glob.glob(os.path.join(ROOT, "results", "landscape_banner_pick", "sh_*.csv")))
    mp = os.path.join(ROOT, "results", "stream_mv_field_banner", "mv_field.npz")
    if not (rp and lp and os.path.exists(mp)):
        print("skip banner (missing banner jobs' results)")
        return
    L = pd.concat([pd.read_csv(f) for f in lp], ignore_index=True)
    fig_banner(lambda: np.load(rp[0]), L[L["pipe"] == "stream_mv"].reset_index(drop=True), stream_window(mp), out=out, **kw)


def banner_split(clip_out="clip_example.pdf", charts_out=None, **kw):
    """The banner as two figures (author, 2026-11-03: no figure above the abstract): row 1, one clip and its attacks
    (panels a-e), and row 2, the two charts relabelled (a) and (b). Draws the banner once and crops the vector PDF, so
    both figures keep the banner's exact layout and type sizes. Since 2026-11-03 Fig. 3 is fig_overview() (both
    benchmarks), so only the clip row is written unless charts_out is given."""
    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import RectangleObject
    rp = glob.glob(os.path.join(ROOT, "results", "render_banner_pick", "render_*.npz"))
    lp = sorted(glob.glob(os.path.join(ROOT, "results", "landscape_banner_pick", "sh_*.csv")))
    mp = os.path.join(ROOT, "results", "stream_mv_field_banner", "mv_field.npz")
    if not (rp and lp and os.path.exists(mp)):
        print("skip banner_split (missing banner jobs' results)")
        return
    L = pd.concat([pd.read_csv(f) for f in lp], ignore_index=True)
    tmp = "banner_split_tmp.pdf"
    fig = fig_banner(lambda: np.load(rp[0]), L[L["pipe"] == "stream_mv"].reset_index(drop=True), stream_window(mp),
                     out=tmp, chart_letters=("a", "b"), full_canvas=True, charts=bool(charts_out), **kw)
    r = fig.rows
    src = os.path.join(FIG, tmp)
    for name, (y0, y1) in ((clip_out, (r["row1_bottom"], r["H"])), (charts_out, (0.0, r["row2_top"]))):
        if not name:
            continue
        page = PdfReader(src).pages[0]
        box = RectangleObject([0, y0 * 72, r["W"] * 72, y1 * 72])
        page.mediabox, page.cropbox, page.trimbox = box, box, box
        w = PdfWriter()
        w.add_page(page)
        with open(os.path.join(FIG, name), "wb") as f:
            w.write(f)
        print(f"wrote paper/fig/{name}")
    os.remove(src)


def fig_overview(out="overview_charts.pdf", fs=8.0, head_fs=8.85, tag_fs=8.0, name_fs=7.4, yax=0.29):
    """Fig. 2 (author, 2026-11-03: both benchmarks; the banner's old panel (b), STREAM-MV by headroom, repeated the
    headroom figure): the banner's chart row with (a) GenVidBench and (b) AIGVDBench, flagged clips still flagged at
    1/255 per detector under the gradient evaluation and under all attacks, the phantom hatched, odds-test stars, 95%
    bootstrap intervals over clips. Frames, headers and keys as the banner's row 2; the detector names are a little
    smaller (name_fs) and the y labels narrower (yax) so five names fit a half-width panel, and the star key sits in its
    own strip under both frames."""
    import spear_figs as sf
    from matplotlib.patches import FancyBboxPatch
    W, P, G = 7.0, 0.03, 0.06
    S2, slot, head, band, strip = 0.78, 0.33, 0.18, 0.18, 0.15        # as fig_banner's row 2, plus the key strip
    H = strip + slot + S2 + head
    fig = plt.figure(figsize=(W, H))
    y0, half = strip + slot, (W - G) / 2
    hy, ykey = y0 + S2 + 0.016, y0 + S2 - (band - 0.006) / 2
    titles = ("Gradient evaluations overstate robustness", "The phantom recurs on a second benchmark")
    for k, (ds, tag) in enumerate((("gvb", "GenVidBench"), ("aigvd", "AIGVDBench"))):
        fx0, fx1 = (0.0, half) if k == 0 else (half + G, W - 0.004)
        fig.add_artist(FancyBboxPatch((fx0 / W, (strip + 0.004) / H), (fx1 - fx0) / W, (H - strip - 0.008) / H,
                                      transform=fig.transFigure, boxstyle="square,pad=0", fc="none", ec="#9aa1a9",
                                      lw=0.75, zorder=1))
        ax = fig.add_axes([(fx0 + yax) / W, y0 / H, (fx1 - fx0 - yax - P - 0.006) / W, (S2 - band) / H])
        hs = sf.gap_panel_final(ax, pipes=BANNER_PIPES, ds=ds, yaxis=True, ymax=116, legend="none", fs=fs, ci_lw=CI_LW,
                                bars="shell", nums=True)
        ax.tick_params(axis="y", labelsize=fs)
        ax.tick_params(axis="x", labelsize=name_fs)
        ax.set_yticklabels([{0: "0", 50: "50", 100: "100%"}.get(int(round(t)), "") for t in ax.get_yticks()], fontsize=fs)
        v = sf.odds_verdicts(ds)
        even_xlabels(ax, BANNER_PIPES, v, max_shift=0.45)  # equal gaps between the names, stars included
        sf.verdict_marks(ax, BANNER_PIPES, v, "star", fs=fs)
        chart_key(fig, ax, hs, ["gradient evaluation", "all attacks", "phantom"], ykey, H, fs=fs)
        header(fig, fx0 + P, fx1 - fx0 - 2 * P, hy, "ab"[k], titles[k], tag, W=W, H=H, fs=head_fs, tag_fs=tag_fs,
               clear_desc=True)
    kt = "phantom predicted (odds test)"                   # one star key, centred under both frames
    tw, sw = _textw(fig, kt, fs), 0.11
    kx, yk = W / 2 - (sw + tw) / 2, strip / 2 - 0.005
    fig.add_artist(plt.Line2D([(kx + 0.045) / W], [yk / H], marker="*", ms=6.0, mew=0, color="#b3261e",
                              transform=fig.transFigure))
    fig.text((kx + sw) / W, yk / H, kt, ha="left", va="center", fontsize=fs, color="#444444")
    fig.canvas.draw()                                      # report the tightest gap between neighbouring names
    r, gaps = fig.canvas.get_renderer(), []
    for ax in fig.axes:
        ex = sorted((t.get_window_extent(r) for t in ax.get_xticklabels() if t.get_text()), key=lambda e: e.x0)
        gaps += [(b_.x0 - a_.x1) / fig.dpi * 72 for a_, b_ in zip(ex, ex[1:])]
    fig.savefig(os.path.join(FIG, out))                    # inches map to PDF points exactly, as the banner
    plt.close(fig)
    print(f"wrote paper/fig/{out} (tightest gap between names, stars not counted: {min(gaps):.1f} pt)")


if __name__ == "__main__":
    os.chdir(ROOT)
    landscapes()
    renders()
    banner_split()
    fig_overview()
