"""mv-extractor: parallel codec motion-vector extraction for video datasets."""
from .parse import (
    CH_DST_X,
    CH_DST_Y,
    CH_SOURCE,
    CH_SRC_X,
    CH_SRC_Y,
    DEFAULT_MB,
    N_CHANNELS,
    extract_macro_blocks,
    extract_motion_vectors,
)
from .reencode import canonical_cmd, parse_resolution, reencode

__version__ = "0.1.0"

__all__ = [
    "extract_motion_vectors",
    "extract_macro_blocks",
    "reencode",
    "canonical_cmd",
    "parse_resolution",
    "DEFAULT_MB",
    "N_CHANNELS",
    "CH_SOURCE",
    "CH_DST_X",
    "CH_DST_Y",
    "CH_SRC_X",
    "CH_SRC_Y",
    "__version__",
]
