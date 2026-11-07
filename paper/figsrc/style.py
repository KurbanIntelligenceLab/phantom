"""Shared look of every figure in the paper: fonts, palettes, axes, panel labels, saving.

One fixed colour per attack family and one per pipeline across all figures (colour-blind-safe,
print-safe). Import with `from style import *` from the scripts in this folder.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
FIG = os.path.join(ROOT, "paper", "fig")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.4, "ytick.labelsize": 6.4, "legend.fontsize": 6.4, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "axes.edgecolor": "#333333",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.color": "#333333", "ytick.color": "#333333", "axes.labelcolor": "#222222", "text.color": "#222222",
    "axes.axisbelow": True, "grid.color": "#e7e7e7", "grid.linewidth": 0.5, "lines.solid_capstyle": "round",
    "legend.frameon": False, "legend.handlelength": 1.6, "savefig.dpi": 300,
})

# Smallest text a figure may use, in design points; with the print scale of a full-width figure (0.98)
# it stays at or above 6 pt in the paper (check: python paper/figsrc/audit_text.py).
MIN_FS = 7.2   # smallest figure text, ~7 pt printed (author, 2026-10-14: 'make sure all text is readable'; was 6.2)

# Attack families (every figure): first-order in blues, random-direction control in grey,
# score-based search in warm colours, decision-based in green.
FAMILY = {
    "pgd": "#1d4e89", "pgd_s3": "#1d4e89", "pgd_s1": "#1d4e89", "pgd_s2": "#1d4e89",
    "apgd": "#5d9bd5", "apgd_s3": "#5d9bd5",
    "pgd_final": "#2a9d8f", "pgd_s3_final": "#2a9d8f",
    "pgd_rand": "#8d99a6",
    "square": "#e4572e", "simba": "#f3a712", "nes": "#9b5de5", "hsja": "#2e933c", "ZO": "#e4572e",
}
FAMILY_LABEL = {
    "pgd": "PGD", "pgd_s3": "PGD (S3)", "apgd": "APGD", "apgd_s3": "APGD (S3)", "pgd_final": "PGD, final iterate",
    "pgd_s3_final": "PGD (S3), final iterate", "pgd_rand": "PGD, random dir.", "square": "Square",
    "simba": "SimBA", "nes": "NES", "hsja": "HopSkipJump", "ZO": "best random search",
}
# Pipelines: the motion-vector detectors in warm, well-separated hues (STREAM-MV vermilion, MV-CNN gold,
# Codec-MV purple), the controls in cool ones (Flow-TS green, CLIP-LP blue, CLIP-LP∘H.264 cyan, STREAM teal),
# the fusions in magenta/pink. Validated with the dataviz validator (OKLab) on the sets drawn together:
# Fig. 1(d) and Fig. 4 (STREAM-MV, MV-CNN, Codec-MV, Flow-TS, CLIP-LP∘H.264) pass the normal-vision floor
# (worst dE 16.6); the worst colour-blind pair, STREAM-MV/Flow-TS (deutan dE 7.5), is always directly
# labelled or line-styled. PIPE_INK: the same hues darkened for text.
PIPE = {"clip_lp": "#2a78d6", "restrav": "#5a3fb8", "flow_ts": "#2e8b57", "clip_h264": "#1aa7c9", "codec_mv": "#7b3294", "mv_cnn": "#e8a317", "fusion_lr": "#b8489f", "fusion_or": "#e87ba4", "stream_mv": "#d1452a", "stream": "#0f7a73", "mv_mobile": "#24427a"}  # mv_mobile: navy, the author's pick (2026-10-13); CIE76 >= 29 from every other colour
PIPE_INK = {"clip_lp": "#2976d2", "restrav": "#5a3fb8", "flow_ts": "#256f46", "clip_h264": "#147f99", "codec_mv": "#6a2a80", "mv_cnn": "#8a5f05", "fusion_lr": "#b8489f", "fusion_or": "#ac5b79", "stream_mv": "#a8321c", "stream": "#0f6e68", "mv_mobile": "#1b3260"}
PIPE_LABEL = {"clip_lp": "CLIP-LP", "restrav": "ReStraV", "flow_ts": "Flow-TS", "clip_h264": "CLIP-LP$\\circ$H.264",
              "codec_mv": "Codec-MV", "mv_cnn": "MV-CNN", "fusion_lr": "Fusion-LR", "fusion_or": "Fusion-OR",
              "stream_mv": "STREAM-MV", "stream": "STREAM", "mv_mobile": "MV-MobileNet"}
PIPE_ORDER = ("clip_lp", "restrav", "flow_ts", "clip_h264", "codec_mv", "mv_cnn", "fusion_lr", "fusion_or")

# Score maps: blue = accepted as real (evades), red = flagged; white at the threshold.
SCORE_CMAP = LinearSegmentedColormap.from_list(
    "score", ["#08306b", "#2c6fb4", "#9ecae1", "#f7f7f7", "#fcae91", "#de2d26", "#67000d"])


# Semantic colours (author, 2026-10-20: "red = bad, green good, blue positive, gray info or old"): blue = ours
# clips), greys = old / baseline / unchanged (detectors alone, probes, frozen parts, the host, real clips), ink =
# information (thresholds, axes). Validated (dataviz validator, OKLab x100, normal + protan/deutan/tritan): worst
# pair among ours/good/bad/old 16.2. The light green is for marks; text in green uses good_ink.
SEMANTIC = os.environ.get("SEMANTIC", "0") == "1"
SEM_MUTED = dict(ours="#1a56b8", ours_fill="#dde8f8", ours_edge="#5a86d1", ours_ink="#1a56b8",
                 good="#57d46d", good_ink="#1e8a3e", good_fill="#bfeac8",
                 bad="#b8322a", bad_ink="#b8322a", bad_fill="#eeb3ab",
                 old="#8a929b", old_fill="#eceef1", old_edge="#a3abb5", old_ink="#5f656b", ink="#262626",
                 probes=("#d0d4d9", "#adb4bc", "#8b939d", "#67707b"), madry="#3b4249")
# Vivid (author, 2026-10-20: "less vibrant ... address it without sacrificing semantic meaning and readability"):
# brighter ours / good / bad, a cool neutral grey ramp, and amber for the competing trained method (Madry; fire =
# trained). Worst any-vision dE: ours vs greys 11.0, ours-good 24.3, good-bad 21.0, Madry vs greys 18.1.
SEM = dict(ours="#7c3aed", ours_fill="#ede5fd", ours_edge="#9466f0", ours_ink="#6d28d9",
           good="#4ade80", good_ink="#15803d", good_fill="#c7f2d4",
           bad="#dc2626", bad_ink="#b91c1c", bad_fill="#fbc4c4",
           old="#858d97", old_fill="#eef0f3", old_edge="#aeb4bc", old_ink="#5b636d", ink="#262626",
           probes=("#8d99a6", "#9ecae1", "#4f8fc9", "#1d4e89"), madry="#e8a317")
# Final (author, 2026-10-20): ours violet ("blue looks frozen", red = bad); probes keep the original blue scale and
# Madry its gold ("Fig. 2 original colors were better. Looks like a color scale"); blue = frozen, as the snowflake.
# Verdicts follow the alarm convention (author, 2026-10-20): red = detected (flagged as generated), green = evades
# (passes as real). Baselines get distinct hues outside red / green / blue (author: "grays for all bars ...
# indistinguishable"): CLIP probe grey, R2 aqua, R4 copper, Delta-CLIP plum, Madry amber; worst any-vision dE 14.7
# among those and ours.
if os.environ.get("SEM_VARIANT") == "muted":
    SEM = SEM_MUTED


def lighten(color, amount=0.5):
    r, g, b = to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def panel(ax, letter, x=-0.02, y=1.02, title=None):
    """Bold panel letter at the top-left corner, optionally followed by a short title."""
    txt = f"$\\mathbf{{({letter})}}$" + (f"  {title}" if title else "")
    ax.text(x, y, txt, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.5)


def ygrid(ax):
    ax.grid(axis="y")
    ax.tick_params(axis="x", length=0)


def end_label(ax, x, y, text, color, dx=4, dy=0, fontsize=MIN_FS):
    """Direct label at the end of a line instead of a legend entry."""
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha="left", va="center",
                fontsize=fontsize, color=color, annotation_clip=False)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote paper/fig/{name}")
