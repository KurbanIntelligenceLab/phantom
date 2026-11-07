"""Extract codec motion vectors into per-macroblock grids.

Opens a video with PyAV's ``export_mvs`` codec flag, reads each decoded frame's
``MOTION_VECTORS`` side data, and bins the per-macroblock vectors into a fixed
grid. Stacking over frames yields an array of shape ``[T, H_mb, W_mb, 5]`` with
channels ``[SOURCE, DST_X, DST_Y, SRC_X, SRC_Y]`` (raw pixel coordinates; the
displacement of a block is ``DST - SRC``).

This reproduces the motion-vector arrays used by the TemporalSpec / VidAudit
pipeline, so the output is a drop-in for that feature extractor.
"""
from __future__ import annotations

import numpy as np

# Output channel layout (index into the last axis of the grid).
CH_SOURCE, CH_DST_X, CH_DST_Y, CH_SRC_X, CH_SRC_Y = 0, 1, 2, 3, 4
N_CHANNELS = 5
DEFAULT_MB = 16


def extract_motion_vectors(path, mb: int = DEFAULT_MB, max_frames=None,
                           dtype=np.int32) -> np.ndarray:
    """Decode a video's motion vectors into a ``[T, H_mb, W_mb, 5]`` array.

    Args:
        path: path to a video file. H.264 is the reliable source; other codecs
            (notably HEVC) often decode to all-zero vectors, so transcode to
            H.264 first (see mv_extractor.reencode / the CLI --reencode flag).
        mb: macroblock size in pixels to bin by (default 16). Only vectors whose
            block is exactly ``mb x mb`` are kept, matching the reference pipeline.
        max_frames: stop after this many decoded frames (default: decode all).
        dtype: integer dtype for the output grid (default ``int32``). Values are
            small pixel coordinates, so this is exact and half the size of int64.

    Returns:
        ``np.ndarray`` of shape ``[T, H_mb, W_mb, 5]`` with channels
        ``[SOURCE, DST_X, DST_Y, SRC_X, SRC_Y]``. The first vector seen wins per
        cell; cells with no motion (including intra-coded frames) stay zero.

    Raises:
        RuntimeError: if the file decodes to zero frames.
    """
    import av
    from av.codec.context import Flags2

    container = av.open(str(path))
    try:
        stream = container.streams.video[0]
        # Ask the decoder to attach per-macroblock motion vectors as frame side data.
        # The flag is a lowercase attribute in PyAV >= 14 and an uppercase enum item in
        # older releases; support both so the whole pinned range decodes rather than
        # raising AttributeError on the first frame.
        try:
            export_mvs = Flags2.export_mvs
        except AttributeError:
            export_mvs = Flags2["EXPORT_MVS"]
        stream.codec_context.flags2 |= export_mvs
        dim_x = dim_y = None
        grids = []
        for frame in container.decode(stream):
            if max_frames is not None and len(grids) >= max_frames:
                break
            if dim_x is None:
                dim_x = (frame.width - 1) // mb + 1
                dim_y = (frame.height - 1) // mb + 1
            grid = np.zeros((dim_y, dim_x, N_CHANNELS), dtype=dtype)
            try:
                mvs = frame.side_data.get("MOTION_VECTORS")
            except Exception:
                mvs = None
            if mvs is not None:
                for r in mvs.to_ndarray():
                    if r["w"] == mb and r["h"] == mb:
                        x = int(r["src_x"]) // mb
                        y = int(r["src_y"]) // mb
                        if 0 <= x < dim_x and 0 <= y < dim_y and not grid[y, x].any():
                            grid[y, x] = (r["source"], r["dst_x"], r["dst_y"],
                                          r["src_x"], r["src_y"])
            grids.append(grid)
    finally:
        container.close()
    if not grids:
        raise RuntimeError(f"no frames decoded: {path}")
    return np.stack(grids, axis=0)


# Backwards-compatible alias for the original ``MotionVectorExtractor.parse`` entry
# point (``from MotionVectorExtractor.parse import extract_macro_blocks``).
extract_macro_blocks = extract_motion_vectors
