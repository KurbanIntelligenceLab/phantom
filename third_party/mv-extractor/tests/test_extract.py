"""Tests for mv-extractor.

The pure-logic tests (discovery, path mirroring) run anywhere. The extraction and
CLI tests synthesize a tiny H.264 clip with known motion; they need PyAV plus an
H.264 encoder, and skip cleanly if neither is available.
"""
import os
import shutil

import numpy as np
import pytest

from mv_extractor.cli import find_videos, main, output_path
from mv_extractor.parse import extract_macro_blocks, extract_motion_vectors, N_CHANNELS
from mv_extractor.reencode import parse_resolution


# --------------------------- pure-logic tests (no decoding) ---------------------------

def test_find_videos_recursive_case_insensitive(tmp_path):
    for rel in ["a/x.mp4", "a/b/y.MKV", "a/b/z.avi", "a/note.txt", "top.mov"]:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")
    exts = (".mp4", ".mkv", ".avi", ".mov")
    found = {p.relative_to(tmp_path).as_posix() for p in find_videos(tmp_path, exts)}
    assert found == {"a/x.mp4", "a/b/y.MKV", "a/b/z.avi", "top.mov"}


def test_output_path_mirrors_tree(tmp_path):
    in_root, out_root = tmp_path / "in", tmp_path / "out"
    v = in_root / "gen" / "sub" / "clip.mp4"
    assert output_path(v, in_root, out_root, "npy") == out_root / "gen" / "sub" / "clip.npy"
    assert output_path(v, in_root, out_root, "npz") == out_root / "gen" / "sub" / "clip.npz"


def test_find_videos_follows_symlinked_dirs(tmp_path):
    real = tmp_path / "store" / "classA"
    real.mkdir(parents=True)
    (real / "v.mp4").write_bytes(b"")
    link = tmp_path / "data" / "classA"
    link.parent.mkdir(parents=True)
    os.symlink(real, link, target_is_directory=True)
    found = {p.name for p in find_videos(tmp_path / "data", (".mp4",))}
    assert "v.mp4" in found


def test_extension_collision_is_rejected(tmp_path):
    in_root, out_root = tmp_path / "in", tmp_path / "out"
    in_root.mkdir()
    (in_root / "clip.mp4").write_bytes(b"")
    (in_root / "clip.mkv").write_bytes(b"")   # same stem -> same clip.npy output
    assert main([str(in_root), str(out_root), "--quiet"]) == 2
    assert not list(out_root.rglob("*.npy"))  # nothing was written


def test_invalid_dtype_is_rejected(tmp_path):
    in_root = tmp_path / "in"
    in_root.mkdir()
    (in_root / "clip.mp4").write_bytes(b"")
    for bad in ("float32", "uint8", "int8", "bool"):
        assert main([str(in_root), str(tmp_path / "out"), "--quiet", "--dtype", bad]) == 2


def test_max_frames_must_be_positive(tmp_path):
    in_root = tmp_path / "in"
    in_root.mkdir()
    (in_root / "clip.mp4").write_bytes(b"")
    with pytest.raises(SystemExit) as excinfo:  # argparse rejects <= 0
        main([str(in_root), str(tmp_path / "out"), "--max-frames", "0"])
    assert excinfo.value.code == 2


# --------------------------- extraction tests (need PyAV + encoder) -------------------

def _synth_clip(path, w=128, h=96, t=20, gop=10):
    """Encode a small H.264 clip of a square translating on black (guaranteed motion).

    gop=1 makes every frame a keyframe, so the clip carries no motion vectors.
    """
    av = pytest.importorskip("av")
    try:
        container = av.open(str(path), mode="w")
        stream = container.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        stream.options = {"g": str(gop), "bf": "0"}  # frequent P-frames, no B-frames
        for i in range(t):
            img = np.zeros((h, w, 3), dtype=np.uint8)
            x = (i * 4) % (w - 16)
            img[h // 2:h // 2 + 16, x:x + 16] = 255
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            for pkt in stream.encode(frame):
                container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)
        container.close()
    except Exception as exc:  # e.g. a PyAV build without an H.264 encoder
        pytest.skip(f"cannot encode an H.264 test clip here: {exc!r}")


def test_extract_shape_channels_and_motion(tmp_path):
    clip = tmp_path / "clip.mp4"
    _synth_clip(clip)
    mv = extract_motion_vectors(clip, mb=16)
    assert mv.ndim == 4
    assert mv.shape[-1] == N_CHANNELS == 5
    T, h_mb, w_mb, _ = mv.shape
    assert T > 0
    assert (h_mb, w_mb) == (6, 8)  # ceil(96/16)=6, ceil(128/16)=8
    assert mv.dtype == np.int32
    assert mv.any(), "a translating square must yield at least one non-zero motion vector"


def test_extract_macro_blocks_is_alias(tmp_path):
    clip = tmp_path / "clip.mp4"
    _synth_clip(clip)
    assert np.array_equal(extract_macro_blocks(clip), extract_motion_vectors(clip))


def test_max_frames_caps_output(tmp_path):
    clip = tmp_path / "clip.mp4"
    _synth_clip(clip, t=20)
    assert extract_motion_vectors(clip, max_frames=5).shape[0] == 5


def test_cli_mirrors_tree_and_resumes(tmp_path):
    pytest.importorskip("av")
    in_root, out_root = tmp_path / "data", tmp_path / "mvs"
    (in_root / "genA").mkdir(parents=True)
    (in_root / "genB" / "sub").mkdir(parents=True)
    _synth_clip(in_root / "genA" / "one.mp4")
    _synth_clip(in_root / "genB" / "sub" / "two.mp4")

    rc = main([str(in_root), str(out_root), "--workers", "1", "--quiet",
               "--manifest", str(tmp_path / "m.csv")])
    assert rc == 0
    a = out_root / "genA" / "one.npy"
    b = out_root / "genB" / "sub" / "two.npy"
    assert a.exists() and b.exists()
    arr = np.load(a)
    assert arr.ndim == 4 and arr.shape[-1] == 5
    assert (tmp_path / "m.csv").exists()

    # a second run finds both outputs present and skips them
    rc2 = main([str(in_root), str(out_root), "--workers", "1", "--quiet"])
    assert rc2 == 0


def test_cli_no_videos_returns_1(tmp_path):
    (tmp_path / "in").mkdir()
    assert main([str(tmp_path / "in"), str(tmp_path / "out"), "--quiet"]) == 1


# --------------------------- canonical re-encode (opt-in) -----------------------------

def test_parse_resolution():
    assert parse_resolution("512x512") == (512, 512)
    assert parse_resolution("512") == (512, 512)
    assert parse_resolution("640x480") == (640, 480)
    assert parse_resolution("1280X720") == (1280, 720)
    for bad in ("abc", "0x100", "-5", "10x", "10x20x30"):
        with pytest.raises(ValueError):
            parse_resolution(bad)


def test_invalid_resolution_rejected(tmp_path):
    in_root = tmp_path / "in"
    in_root.mkdir()
    (in_root / "clip.mp4").write_bytes(b"")
    assert main([str(in_root), str(tmp_path / "out"), "--quiet", "--resolution", "notWxH"]) == 2


def test_reencode_forces_exact_resolution(tmp_path):
    pytest.importorskip("av")
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg CLI not on PATH")
    in_root, out_root = tmp_path / "data", tmp_path / "mvs"
    in_root.mkdir()
    _synth_clip(in_root / "clip.mp4", w=128, h=96)  # non-square source
    rc = main([str(in_root), str(out_root), "--workers", "1", "--quiet",
               "--resolution", "256x256", "--fps", "0"])
    assert rc == 0
    arr = np.load(out_root / "clip.npy")
    # 256/16 = 16 on both axes: the square rescale overrode the 128x96 aspect ratio
    assert arr.shape[1:3] == (16, 16)
    assert arr.shape[-1] == 5


def test_all_zero_output_is_flagged(tmp_path):
    # an all-keyframe clip (gop=1) has no inter frames, hence no motion vectors
    clip = tmp_path / "still.mp4"
    _synth_clip(clip, gop=1)
    assert not extract_motion_vectors(clip).any()

    in_root, out_root = tmp_path / "in2", tmp_path / "out2"
    in_root.mkdir()
    _synth_clip(in_root / "still.mp4", gop=1)
    manifest = tmp_path / "m.csv"
    rc = main([str(in_root), str(out_root), "--workers", "1", "--quiet",
               "--manifest", str(manifest)])
    assert rc == 0                                # all-zero is a warning, not a failure
    assert (out_root / "still.npy").exists()      # the (zero) file is still written
    assert ",empty," in manifest.read_text()      # and flagged as empty in the manifest
