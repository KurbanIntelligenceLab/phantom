#!/usr/bin/env python3
"""Print-size check of every text run in the paper's figures.

For each figure that main.tex includes, reads the figure PDF, takes every text run with its font size
times the PDF's own text/CTM scale, and rescales it to the width LaTeX prints the figure at
(\\textwidth or \\columnwidth of the CVPR kit). Lists the runs below the floor, smallest first.

    python paper/figsrc/audit_text.py [floor_pt=6.0]
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np
from pypdf import PdfReader

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
TEXTWIDTH = 7.0 * 72                                     # usenix.sty
COLUMNWIDTH = (7.0 - 0.33) / 2 * 72                       # usenix.sty: two columns, 0.33 in apart


def inclusions():
    """(figure file, printed width in pt) for every \\includegraphics in main.tex."""
    tex = open(os.path.join(ROOT, "paper", "main.tex")).read()
    out, env = [], []
    for line in tex.splitlines():
        if re.search(r"\\begin\{figure\*\}|\\twocolumn\[", line):
            env.append("wide")
        elif re.search(r"\\begin\{figure\}", line):
            env.append("column")
        m = re.search(r"\\includegraphics\[width=([0-9.]*)\\(linewidth|textwidth|columnwidth)\]\{([^}]+)\}", line)
        if m:
            frac = float(m.group(1) or 1)
            wide = m.group(2) == "textwidth" or (m.group(2) == "linewidth" and env and env[-1] == "wide")
            out.append((m.group(3), frac * (TEXTWIDTH if wide else COLUMNWIDTH)))
        if re.search(r"\\end\{figure\*?\}|^\}\]", line) and env:
            env.pop()
    return out


def runs(path):
    """(text, size in the PDF's own points) for every text run of page 1."""
    page = PdfReader(path).pages[0]
    found = []

    def visit(text, cm, tm, font_dict, font_size):
        if not text.strip():
            return
        m = np.array([[tm[0], tm[1]], [tm[2], tm[3]]]) @ np.array([[cm[0], cm[1]], [cm[2], cm[3]]])
        found.append((text.strip(), font_size * np.sqrt(abs(np.linalg.det(m)))))

    page.extract_text(visitor_text=visit)
    return found, float(page.mediabox.width)


def main(floor: float = 6.0) -> int:
    worst = []
    for rel, printed in inclusions():
        path = os.path.join(ROOT, "paper", rel)
        found, width = runs(path)
        scale = printed / width
        sizes = [(s * scale, t) for t, s in found]
        small = sorted(x for x in sizes if x[0] < floor - 1e-6)
        lo = min(s for s, _ in sizes) if sizes else float("nan")
        print(f"{rel:28s} printed at {printed / 72:.2f} in (x{scale:.2f}); smallest {lo:.1f} pt; "
              f"{len(small)}/{len(sizes)} runs below {floor:g} pt")
        for s, t in small[:12]:
            print(f"    {s:4.1f} pt  {t[:60]!r}")
        worst.append(lo)
    print(f"RESULT exp=audit_text floor={floor} figures={len(worst)} smallest={min(worst):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*(float(a) for a in sys.argv[1:2])))
