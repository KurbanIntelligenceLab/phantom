"""Canonical codec stage: the official recipe, determinism, motion field, near-identity round trip."""
from __future__ import annotations

import hashlib
import os
import tempfile

import numpy as np

from phantom import clips, codec


def _md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def test_encode_is_deterministic():
    c = clips.synthetic_clip(size=128, seed=0)
    with tempfile.TemporaryDirectory() as d:
        a = codec.encode(c, os.path.join(d, "a.mp4"))
        b = codec.encode(c, os.path.join(d, "b.mp4"))
        assert _md5(a) == _md5(b)


def test_file_input_gives_the_same_bitstream_as_the_pipe():
    """encode() falls back to reading the raw frames from a file when the pipe fails."""
    import subprocess
    c = clips.synthetic_clip(size=128, seed=1)
    with tempfile.TemporaryDirectory() as d:
        a = codec.encode(c, os.path.join(d, "a.mp4"))
        raw = os.path.join(d, "c.rgb")
        c.tofile(raw)
        b = os.path.join(d, "b.mp4")
        cmd = [raw if x == "pipe:0" else x for x in codec.encode_cmd(b, 128, 128)]
        assert subprocess.run(cmd, capture_output=True).returncode == 0
        assert _md5(a) == _md5(b)


def test_encode_follows_the_official_recipe():
    import av
    from vidaudit.data.canonical import CANONICAL
    cmd = codec.encode_cmd("x.mp4", 128, 128)
    flags = " ".join(cmd)
    for part in (f"-c:v {CANONICAL.vcodec}", f"-crf {CANONICAL.crf}", f"-preset {CANONICAL.preset}",
                 f"-pix_fmt {CANONICAL.pix_fmt}", f"-g {CANONICAL.gop}",
                 f"keyint={CANONICAL.gop}:min-keyint={CANONICAL.gop}:scenecut=0", "-threads 1"):
        assert part in flags, part
    c = clips.synthetic_clip(size=128, seed=5, speed=3.0)
    with tempfile.TemporaryDirectory() as d:
        with av.open(codec.encode(c, os.path.join(d, "c.mp4"))) as container:
            stream = container.streams.video[0]
            assert stream.codec_context.profile == "High" and stream.codec_context.pix_fmt == "yuv420p"
            keys = [f.key_frame for f in container.decode(stream)]
    assert keys == [True] + [False] * (len(c) - 1), "one closed GOP: only the first frame is intra"


def test_motion_field_contract_and_motion():
    c = clips.synthetic_clip(size=128, seed=1, speed=3.0)
    mv = codec.motion_field(c)
    assert mv.shape == (len(c), 8, 8, 5) and mv.dtype == np.int64
    dx = mv[..., 1] - mv[..., 3]
    moving = (np.abs(dx).reshape(len(c), -1).sum(1) > 0)
    assert not moving[0], "the first frame is intra-coded and carries no vectors"
    assert moving[1:].sum() >= len(c) - 3, "the moving square must yield vectors in most frames"
    # B-frames may reference up to four frames away, so |dx| is any multiple of the 3 px step
    assert (np.abs(dx[moving]) % 3 == 0).all(), "displacements must be multiples of the motion"


def test_vectorized_parse_equals_the_official_parser():
    """parse_motion must reproduce vidaudit's per-vector loop bit for bit (B-frames, both lists,
    vectors pointing outside the frame, several speeds and sizes)."""
    rng = np.random.default_rng(0)
    cases = [clips.synthetic_clip(size=s, seed=k, speed=v) for k, (s, v) in
             enumerate(((128, 3.0), (256, 7.0), (512, 12.0), (512, 0.0)))]
    pan = rng.integers(0, 256, size=(128, 400, 3), dtype=np.uint8)
    cases.append(np.stack([pan[:, o:o + 128] for o in np.cumsum(rng.integers(0, 20, size=11))]))
    with tempfile.TemporaryDirectory() as d:
        for k, c in enumerate(cases):
            p = codec.encode(c, os.path.join(d, f"{k}.mp4"))
            official = codec._official_parser()._extract_mv(p)
            assert np.array_equal(codec.parse_motion(p), official), f"case {k}"


def test_static_clip_has_no_motion():
    c = np.repeat(clips.synthetic_clip(size=128, seed=2)[:1], 12, axis=0)
    mv = codec.motion_field(c)
    assert np.all(mv[..., 1] == mv[..., 3]) and np.all(mv[..., 2] == mv[..., 4])


def test_roundtrip_is_near_identity():
    c = clips.synthetic_clip(size=128, seed=3)
    rt = codec.roundtrip(c)
    assert rt.shape == c.shape and rt.dtype == np.uint8
    mae = np.abs(rt.astype(int) - c.astype(int)).mean(axis=(1, 2, 3))
    shifted = np.abs(rt[:-1].astype(int) - c[1:].astype(int)).mean()
    assert mae.max() < 15 and mae.mean() < shifted, "frames must stay aligned and close"


def test_codec_overrides_are_validated():
    c = clips.synthetic_clip(size=64, seed=4)
    with tempfile.TemporaryDirectory() as d:
        codec.encode(c, os.path.join(d, "x.mp4"), crf=38, preset="veryslow", merange=32)
        assert "scenecut=0:merange=32" in " ".join(codec.encode_cmd("y.mp4", 64, 64, merange=32))
        try:
            codec.encode(c, os.path.join(d, "y.mp4"), qp=10)
        except TypeError:
            return
    raise AssertionError("unknown codec setting accepted")
