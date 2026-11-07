"""Protocol constants of the experiment harness (paper/PLAN.md section 4.1). Single source of truth:
drivers and modules import these instead of re-declaring numbers."""
from __future__ import annotations

import os

# ---- the input tensor every pipeline consumes (P2) ---------------------------------------
FPS = 8          # every clip is resampled to 8 fps by timestamp
T = 11           # frames per clip; covers (T - 1) / FPS = 1.25 s. The shortest generators
                 # (AccVideo, HunyuanVideo: 33 frames at 24 fps, 1.33 s) fit in full; T = 12
                 # would drop all of AccVideo and keep only HunyuanVideo's longest clips.
SIZE = 512       # canonical resolution (square)

# ---- the canonical H.264 stage S (P5) -----------------------------------------------------
# The recipe itself is VidAudit's (vidaudit.data.canonical.CANONICAL: libx264, CRF 23, preset
# medium, yuv420p, closed GOP 16, no scene cuts); phantom.codec adds only these two settings.
X264_THREADS = 1         # single-threaded x264: bit-exact output and many encodes per node
MB = 16                  # macroblock size of the parsed motion field
GRID = SIZE // MB        # 32 x 32 motion grid

# ---- evaluation protocol (P4, P6, P9) -----------------------------------------------------
BUDGETS = (1, 2, 3, 4, 6, 8, 12, 16, 32)   # l_inf budgets in gray levels (eps * 255)
FPR = 0.05                                 # operating point
FPR_STRICT = 0.01                          # secondary operating point (supplement)
N_FOLDS = 5                                # prompt-grouped folds = the "seeds" of the paper
N_ATTACK = 200                             # flagged clips attacked per pipeline and fold

DATASETS = ("gvb", "aigvd")


def data_dir() -> str:
    """$DATA_DIR on the cluster (set by slurmboard in every job)."""
    d = os.environ.get("DATA_DIR")
    if not d:
        raise RuntimeError("DATA_DIR is not set; run inside a slurmboard job")
    return d
