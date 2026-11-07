#!/usr/bin/env python3
"""Teaser figure (author's design, 2026-11-03): the realized score around the Fig. 1 clip in 3D, STREAM (pixels and
motion vectors, with a direction) next to STREAM-MV (motion vectors only, without one), at 1/255, on the plane spanned
by the gradient attack's step and a random sign direction. The measured grid is kept piecewise constant (its plateaus are
the point) and only the walls between plateaus are softened for display. Wireframe box without its foreground edges,
perspective axis text, tab headers as Figs. 1-2, a pill-shaped colour key.

Data: results/landscape_banner_pick (the Fig. 1 clip, rescaled to 1/255 as Fig. 1c by real_figs.slice_at).

    python paper/figsrc/teaser3d.py      -> paper/fig/teaser3d.pdf
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import FIG, PIPE_INK, PIPE_LABEL, ROOT, SCORE_CMAP, plt  # noqa: E402
import real_figs as rf  # noqa: E402
import spear_figs as sf  # noqa: E402
from matplotlib.colors import LightSource, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from mpl_toolkits.mplot3d import proj3d  # noqa: E402

L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(ROOT, "results", "landscape_banner_pick", "sh_*.csv")))])
INK, SLATE, LEAD = "#262626", "#5b636d", "#8a929b"
FS = 7.2


def terraces(pipe, lim=1.25, up=16, soft=0.2):
    """Measured realized score minus tau on the plane, kept piecewise constant; walls softened over `soft` cells."""
    g = rf.slice_at(L[L["pipe"] == pipe].reset_index(drop=True), 1, 2.5)
    g = g[(g.a.abs() <= lim + 1e-9) & (g.b.abs() <= lim + 1e-9)]
    av, bv = np.sort(g.a.unique()), np.sort(g.b.unique())
    z = g.pivot_table(index="b", columns="a", values="score").reindex(index=bv, columns=av).to_numpy() - float(g.tau.iloc[0])
    zf = np.kron(z, np.ones((up, up)))
    zf = gaussian_filter(zf, soft * up, mode="nearest")
    da = av[1] - av[0]
    fa = np.linspace(av[0] - da / 2, av[-1] + da / 2, zf.shape[1])
    fb = np.linspace(bv[0] - da / 2, bv[-1] + da / 2, zf.shape[0])
    A, B = np.meshgrid(fa, fb)
    return A, B, zf, (av, bv, z)


def raw_at(raw, a, b):
    av, bv, z = raw
    return float(z[np.abs(bv - b).argmin(), np.abs(av - a).argmin()])


def to_fig(fig, ax, x, y, z):
    x2, y2, _ = proj3d.proj_transform(x, y, z, ax.get_proj())
    return fig.transFigure.inverted().transform(ax.transData.transform((x2, y2)))


BOX, TICK = "#3a3f45", 6.6


def text3d(ax, xyz, txt, size, angle=0.0, color=SLATE, zdir="z", ha="center", va="center", zorder=9, vscale=1.0):
    """Text lying in a plane of the scene (perspective, like a map's frame annotation): a TextPath centred on xyz,
    rotated by `angle` (degrees) within the plane normal to `zdir`, `size` in data units."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import PathPatch
    from matplotlib.textpath import TextPath
    from matplotlib.transforms import Affine2D
    import mpl_toolkits.mplot3d.art3d as art3d
    x, y, z = xyz
    xy, zz = ((x, y), z) if zdir == "z" else (((y, z), x) if zdir == "x" else ((x, z), y))
    tp = TextPath((0, 0), txt, size=size, prop=FontProperties(family=plt.rcParams["font.serif"][0]))
    e = tp.get_extents()
    dx = -(e.x0 + e.x1) / 2 if ha == "center" else (-e.x0 if ha == "left" else -e.x1)
    dy = -(e.y0 + e.y1) / 2 if va == "center" else (-e.y0 if va == "bottom" else -e.y1)
    tr = Affine2D().translate(dx, dy).rotate_deg(angle).scale(1.0, vscale).translate(*xy)   # vscale: unequal axis units
    patch = PathPatch(tr.transform_path(tp), fc=color, ec="none", zorder=zorder)
    patch.set_clip_on(False)
    ax.add_patch(patch)
    art3d.pathpatch_2d_to_3d(patch, z=zz, zdir=zdir)
    return patch


def box_edges(ax, lo, hi, elev, azim, aspect):
    """The 12 edges of the box [lo, hi]^3: the three that meet at the corner farthest from the camera are drawn behind
    the surface, the other nine in front of it."""
    d = np.array([np.cos(np.radians(elev)) * np.cos(np.radians(azim)), np.cos(np.radians(elev)) * np.sin(np.radians(azim)),
                  np.sin(np.radians(elev))])
    cs = [np.array([x, y, z]) for x in (0, 1) for y in (0, 1) for z in (0, 1)]
    near = max(cs, key=lambda c: float(((c - 0.5) * aspect) @ d))   # the corner nearest the camera
    back, front = [], []
    for i, c in enumerate(cs):
        for c2 in cs[i + 1:]:
            if np.abs(c - c2).sum() == 1:
                p0 = lo + c * (hi - lo); p1 = lo + c2 * (hi - lo)
                touches_near = np.array_equal(c, near) or np.array_equal(c2, near)
                (front if touches_near else back).append((p0, p1))
    return back, front


def panel(fig, rect, pipe, letter, sub, elev, azim, label_step, labels, zname=False, hstyle="house", claim=""):
    A, B, Z, raw = terraces(pipe)
    ax = fig.add_axes(rect, projection="3d", computed_zorder=False)
    span = float(Z.max() - Z.min())
    hi = max(np.quantile(Z[Z > 0], 0.98) if (Z > 0).any() else 1e-6, 1e-6)
    lo = max(-np.quantile(Z[Z < 0], 0.02) if (Z < 0).any() else 1e-6, 1e-6)
    rgb = LightSource(azdeg=300, altdeg=42).shade(Z, cmap=SCORE_CMAP, norm=TwoSlopeNorm(vcenter=0, vmin=-lo, vmax=hi),
                                                  blend_mode="soft", vert_exag=1.2 / max(span, 1e-6))
    lim = float(np.abs(A).max())                                      # the box hugs the surface's own extent
    zlo, zhi = float(np.floor(Z.min())) - 0.0, float(np.ceil(Z.max()))
    aspect = np.array([1, 1, 0.62])
    back, front = box_edges(ax, np.array([-lim, -lim, zlo]), np.array([lim, lim, zhi]), elev, azim, aspect)
    for p0, p1 in back:
        ax.plot(*zip(p0, p1), color=BOX, lw=0.5, zorder=0.2)
    dcam = np.array([np.cos(np.radians(elev)) * np.cos(np.radians(azim)), np.cos(np.radians(elev)) * np.sin(np.radians(azim))])
    row = 0 if dcam[1] < 0 else -1                                    # the two sides that face the camera: their
    col = -1 if dcam[0] > 0 else 0                                    # cross-sections are never hidden
    for xs, ys, zs in ((A[row], B[row], Z[row]), (A[:, col], B[:, col], Z[:, col])):
        ax.plot(xs, ys, zs, color="#2b2f34", lw=0.6, zorder=1.5)
    ax.plot_surface(A, B, Z, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, zorder=1,
                    rasterized=True)                                  # the surface as an image, text and lines as vectors
    aa = np.linspace(0, 1, 120)
    zz = np.array([raw_at(raw, a, 0) for a in aa])
    lift = 0.015 * span
    from matplotlib import patheffects as pe
    halo = [pe.Stroke(linewidth=2.2, foreground="white"), pe.Normal()]     # visible on dark and light terraces alike
    ln, = ax.plot(aa, np.zeros_like(aa), zz + lift, color=INK, lw=1.0, zorder=5, solid_capstyle="round",
                  solid_joinstyle="round")
    ln.set_path_effects(halo)
    ax.scatter([0], [0], [zz[0] + lift], s=18, c="white", edgecolors=INK, linewidths=0.9, zorder=6, depthshade=False)
    xms = 26
    ax.scatter([1], [0], [zz[-1] + lift], s=xms, marker="X", c=INK, edgecolors="white", linewidths=0.6, zorder=6,
               depthshade=False)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(zlo, zhi)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):                       # no panes, no grid: only ticks and labels
        axis.set_pane_color((1, 1, 1, 0)); axis.pane.set_edgecolor((1, 1, 1, 0))
        axis.line.set_color((1, 1, 1, 0))
        axis._axinfo["tick"]["inward_factor"] = 0.0; axis._axinfo["tick"]["outward_factor"] = 0.15
        axis._axinfo["tick"]["color"] = BOX
    ax.grid(False)
    ax.set_xticks([]); ax.set_yticks([])                              # x and y ticks are drawn on the floor below
    # the floor edges nearest the viewer carry the ticks: y = -lim for the gradient step, x = +lim for the random direction
    d = np.array([np.cos(np.radians(elev)) * np.cos(np.radians(azim)), np.cos(np.radians(elev)) * np.sin(np.radians(azim))])
    ye = -lim if d[1] < 0 else lim                                    # the x-axis edge on the camera side
    xe = lim if d[0] > 0 else -lim                                    # the y-axis edge on the camera side
    ax.plot([-xe, xe, xe], [ye, ye, -ye], [zlo, zlo, zlo], color=BOX, lw=1.0, zorder=0.3,   # one polyline: a mitred,
            solid_joinstyle="miter", solid_capstyle="butt")                                   # flush corner
    sy, sx = np.sign(ye), np.sign(xe)
    tl, sz = 0.07 * lim, 0.30                                         # tick length and text height, data units
    for t in (-1, 0, 1):
        ax.plot([t, t], [ye, ye + sy * tl], [zlo, zlo], color=BOX, lw=0.6, zorder=0.3)
        ax.plot([xe, xe + sx * tl], [t, t], [zlo, zlo], color=BOX, lw=0.6, zorder=0.3)
        text3d(ax, (t, ye + sy * 3.6 * tl, zlo), f"{t}".replace("-", "\u2212"), sz)
        text3d(ax, (xe + sx * 3.6 * tl, t, zlo), f"{t}".replace("-", "\u2212"), sz)
    if labels:
        text3d(ax, (0, ye + sy * 7.8 * tl, zlo), "gradient step", 0.85 * sz)
        text3d(ax, (xe + sx * 7.8 * tl, 0, zlo), "random direction", 0.85 * sz, angle=90)
    step = next(st for st in (1, 2, 5, 10, 20) if (zhi - zlo) / st <= 3.2)   # round ticks, 0 = the threshold
    zt = [t for t in np.arange(np.ceil(zlo / step) * step, zhi + 1e-9, step)]
    ax.set_zticks([])
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect(tuple(aspect), zoom=0.92)
    fig.canvas.draw()
    # the score axis: the leftmost vertical edge (as in a map block), numbers and name in its camera-facing side plane
    corners = [(x, y) for x in (-lim, lim) for y in (-lim, lim)]
    cx, cy = min(corners, key=lambda c: to_fig(fig, ax, c[0], c[1], zlo)[0])
    k = (zhi - zlo) / aspect[2] / (2 * lim / aspect[0])               # z units per horizontal unit on screen
    dxy = np.array([np.cos(np.radians(elev)) * np.cos(np.radians(azim)), np.cos(np.radians(elev)) * np.sin(np.radians(azim))])
    face_x = np.sign(cx) * dxy[0] > 0                                 # does the side x = cx face the camera?
    face_y = np.sign(cy) * dxy[1] > 0
    on_y = face_y and (not face_x or abs(dxy[1]) >= abs(dxy[0]))      # the more frontal of the two facing sides
    sgn = np.sign(cx) if on_y else np.sign(cy)                        # outward, away from the box
    for t in zt:
        lab = f"{t + 0.0:.0f}".replace("-0", "0").replace("-", "\u2212")
        if on_y:
            ax.plot([cx, cx + sgn * tl], [cy, cy], [t, t], color=BOX, lw=0.6, zorder=0.3)
            text3d(ax, (cx + sgn * 1.5 * tl, cy, t), lab, sz, zdir="y", ha="right" if sgn < 0 else "left", vscale=k)
        else:
            ax.plot([cx, cx], [cy, cy + sgn * tl], [t, t], color=BOX, lw=0.6, zorder=0.3)
            text3d(ax, (cx, cy + sgn * 1.5 * tl, t), lab, sz, zdir="x", ha="right" if sgn < 0 else "left", vscale=k)
    if zname:
        zmid, off = (zlo + zhi) / 2, 1.5 * tl + 0.62
        if on_y:
            text3d(ax, (cx + sgn * off, cy, zmid), "score above threshold", 0.85 * sz, angle=90, zdir="y", vscale=k)
        else:
            text3d(ax, (cx, cy + sgn * off, zmid), "score above threshold", 0.85 * sz, angle=90, zdir="x", vscale=k)
    fig.canvas.draw()
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):                       # never clip tick labels or axis names
        axis.label.set_clip_on(False)
        for t in axis.get_ticklabels():
            t.set_clip_on(False)
    ax.patch.set_visible(False)

    Wf, Hf = fig.get_size_inches()
    if hstyle == "house":                                             # Figs. 3-5: bold letter and name, grey subtitle
        hdr = fig.add_axes([rect[0] + 0.05, rect[1], rect[2] - 0.08, rect[3]]); hdr.set_axis_off()
        sf._hdr(fig, hdr, letter, PIPE_LABEL[pipe], sub, Wf, Hf, name_color=PIPE_INK[pipe], fs=sf.L_HDR,
                sub_fs=sf.L_SUB, dy=-0.06)
    else:                                                             # Figs. 1-2: a tab with the letter on an accent rule
        import real_figs as rf_
        x0, w0 = rect[0] * Wf + 0.05, rect[2] * Wf - 0.10
        title, tag = (PIPE_LABEL[pipe], sub) if hstyle == "tab" else (claim, PIPE_LABEL[pipe])
        rf_.header(fig, x0, w0, Hf - 0.11, letter, title, tag, accent=PIPE_INK[pipe] if hstyle == "tab" else INK, W=Wf, H=Hf,
                   fs=8.0, tag_fs=7.2, clear_desc=True)
    sx, sy = to_fig(fig, ax, 1, 0, zz[-1] + lift)
    from matplotlib import patheffects as pe                          # the label sits next to the step's end
    below = label_step == "score rises"                               # (b): below the X, (a): to its lower left
    dx_, dy_ = (0.0, -0.105) if below else (-0.035, -0.05)
    t = fig.text(sx + dx_, sy + dy_, label_step, fontsize=FS, color=INK, ha="center" if below else "right", va="center",
                 zorder=11, bbox=dict(boxstyle="round,pad=0.10,rounding_size=0.25", fc="white", ec="none", alpha=0.85))
    fig.canvas.draw()
    bb = t.get_window_extent().transformed(fig.transFigure.inverted())
    if below:                                                         # a short leader from the label to the X
        qx, qy = (bb.x0 + bb.x1) / 2, bb.y1 + 0.006
    else:
        qx, qy = bb.x1 + 0.004, (bb.y0 + bb.y1) / 2
    fig.add_artist(Line2D([qx, sx], [qy, sy], color=LEAD, lw=0.6, transform=fig.transFigure, zorder=9))
    fig.add_artist(Line2D([sx], [sy], color=INK, lw=0, marker="X", ms=np.sqrt(xms), mec="white", mew=0.6,   # the X over
                          transform=fig.transFigure, zorder=10))                                          # its leader
    return ax


def teaser(name, elev=30, azim=-58, W=3.45, H=2.2, hstyle="house"):
    H = H if hstyle == "house" else 2.05
    fig = plt.figure(figsize=(W, H))
    sub_a, sub_b = ("pixels and vectors", "vectors only") if hstyle != "house" else ("pixels + vectors", "vectors only")
    y0, hgt = (0.11, 0.80) if hstyle == "house" else (0.09, 0.90)    # tab headers: the plot rises to meet the header
    panel(fig, [0.0, y0, 0.5, hgt], "stream", "a", sub_a, elev, azim, "score falls", False, zname=True, hstyle=hstyle,
          claim="With a direction")
    panel(fig, [0.5, y0, 0.5, hgt], "stream_mv", "b", sub_b, elev, azim, "score rises", True, hstyle=hstyle,
          claim="No direction")
    from matplotlib import patheffects as pe
    from matplotlib.legend_handler import HandlerBase

    class StepHandler(HandlerBase):
        """The step as plotted: a thin line with a white halo, ending in a white-edged X at its right end."""
        def create_artists(self, legend, orig, xd, yd, width, height, fontsize, trans):
            y = height / 2 - yd
            ln = Line2D([-xd, width - xd - 0.5 * height], [y, y], color=INK, lw=1.0, solid_capstyle="round", transform=trans)
            ln.set_path_effects([pe.Stroke(linewidth=2.2, foreground="white"), pe.Normal()])
            mk = Line2D([width - xd - 0.5 * height], [y], color=INK, lw=0, marker="X", ms=5.2, mec="white", mew=0.6,
                        transform=trans)
            return [ln, mk]
    yk = 0.045                                                        # the key row: a colour gradient, then clip and step
    gx0, gw, gh = 0.20, 0.20, 0.045
    from matplotlib.patches import FancyBboxPatch
    cb = fig.add_axes([gx0, yk - gh / 2, gw, gh])                     # a pill-shaped gradient bar with a dark outline
    Wf, Hf = fig.get_size_inches()
    bw, bh = gw * Wf, gh * Hf                                         # data units = inches, so the ends are round
    im = cb.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap=SCORE_CMAP, extent=(0, bw, 0, bh))
    shape = dict(boxstyle=f"round,pad=0,rounding_size={bh / 2}", mutation_aspect=1)
    clip = FancyBboxPatch((0, 0), bw, bh, fc="none", ec="none", transform=cb.transData, **shape)
    cb.add_patch(clip); im.set_clip_path(clip)
    cb.add_patch(FancyBboxPatch((0, 0), bw, bh, fc="none", ec="#2b2f34", lw=0.8, zorder=3, transform=cb.transData, **shape))
    cb.plot([bw / 2, bw / 2], [0, bh], color="#2b2f34", lw=0.8, zorder=2, solid_capstyle="butt")
    pad = 0.02
    cb.set_xlim(-pad, bw + pad); cb.set_ylim(-pad, bh + pad); cb.set_axis_off()
    fig.text(gx0 - 0.012, yk, "evades", fontsize=sf.L_KEY, color=INK, ha="right", va="center")
    fig.text(gx0 + gw + 0.012, yk, "flagged", fontsize=sf.L_KEY, color=INK, ha="left", va="center")
    fig.text(gx0 + gw / 2, yk - gh / 2 - 0.012, "threshold", fontsize=sf.L_KEY - 1.0, color=SLATE, ha="center", va="top")
    hs = [Line2D([], [], color=INK, lw=0, marker="o", ms=4.0, mfc="white", mew=1.0),
          Line2D([], [], color=INK, lw=1.0, marker="X", ms=5.2, mec="white", mew=0.6)]
    fig.legend(hs, ["clip", "one gradient step"], loc="center left", ncol=2, frameon=False, handler_map={hs[-1]: StepHandler()},
               fontsize=sf.L_KEY, handlelength=1.3, handletextpad=0.35, columnspacing=0.9, bbox_to_anchor=(0.53, yk),
               borderaxespad=0.0)
    fig.savefig(os.path.join(FIG, name), dpi=400, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


if __name__ == "__main__":
    os.chdir(ROOT)
    teaser("teaser3d.pdf", hstyle="tab")
