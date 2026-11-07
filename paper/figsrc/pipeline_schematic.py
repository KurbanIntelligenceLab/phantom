#!/usr/bin/env python3
"""Fig. 2 (top): schematic of the three pipeline classes, f = h . phi . S . Q, and the first-order
signal each one offers. Illustrative (no data). Writes paper/fig/pipeline_schematic.pdf.
Run from the repo root:  python paper/figsrc/pipeline_schematic.py
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fig", "pipeline_schematic.pdf")
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7, "pdf.fonttype": 42,
})

# (row label, stage text, stage fill, first-order signal, informative?)
ROWS = [("Differentiable", r"$\mathrm{id}$", "white", r"exact $\nabla f$", True),
        ("Near-identity", r"$D\circ E$", "#e8e8e8", r"BPDA, $g=\mathrm{id}$", True),
        ("Domain-changing", r"$P\circ E$", "#f6d5d1", r"BPDA, learned $g$", False)]
GAP = 0.35                                                     # every arrow has this length
COLS = {k: 2.05 + i * (0.8 + GAP) for i, k in enumerate(("Q", "S", "phi", "h"))}   # box centres (axis units)
HEAD = {"Q": "8-bit", "S": r"stage $S$", "phi": "features", "h": "readout"}
TEXT = {"Q": r"$Q$", "phi": r"$\phi$", "h": r"$h$"}
W, H = 0.8, 0.36                                              # box size
DY = 0.62                                                      # row spacing


def box(ax, x, y, text, fill="white"):
    ax.add_patch(FancyBboxPatch((x - W / 2, y - H / 2), W, H, boxstyle="round,pad=0,rounding_size=0.05",
                                lw=0.7, ec="black", fc=fill))
    ax.text(x, y, text, ha="center", va="center")


def arrow(ax, x0, x1, y):
    ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="black",
                                                                 shrinkA=0, shrinkB=0, mutation_scale=6))


def main() -> None:
    fig, ax = plt.subplots(figsize=(3.3, 0.95))
    ax.set_xlim(0, 9.6)
    ax.set_ylim(-2 * DY - 0.48, 0.42)
    ax.axis("off")
    for key, x in COLS.items():
        ax.text(x, 0.32, HEAD[key], ha="center", va="center", fontsize=5.5, color="0.4")
    ax.text(6.73, 0.32, "first-order signal", ha="left", va="center", fontsize=5.5, color="0.4")
    for i, (label, stage, fill, signal, ok) in enumerate(ROWS):
        y = -i * DY
        ax.text(1.55, y, label, ha="right", va="center")
        for key, x in COLS.items():
            box(ax, x, y, stage if key == "S" else TEXT[key], fill if key == "S" else "white")
        keys = list(COLS)
        for a, b in zip(keys, keys[1:]):
            arrow(ax, COLS[a] + W / 2, COLS[b] - W / 2, y)
        arrow(ax, COLS["h"] + W / 2, COLS["h"] + W / 2 + GAP, y)
        ax.text(COLS["h"] + W / 2 + GAP + 0.06, y, r"$f$", ha="left", va="center")
        ax.text(7.22, y, signal, ha="left", va="center")
        ax.text(6.9, y, "✓" if ok else "✗", ha="center", va="center", fontfamily="DejaVu Sans",
                color="#2e7d32" if ok else "#c0392b", fontsize=8)
    ax.text((COLS["Q"] + COLS["h"]) / 2, -2 * DY - 0.36,                      # the symbols of the stage S
            r"$E$: H.264 encode     $D$: decode to pixels     $P$: read motion vectors",
            ha="center", va="center", fontsize=5.5, color="0.3")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.01)
    print(f"wrote {os.path.relpath(OUT)}")


if __name__ == "__main__":
    main()
