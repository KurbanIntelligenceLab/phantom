"""Batch-convert a directory tree of videos into motion-vector arrays, in parallel.

Recursively finds videos under an input directory, mirrors the relative directory
structure into an output directory, and writes one ``.npy`` (or ``.npz``) array of
motion vectors per video. Any directory layout works; extraction runs across a
process pool. Re-runs skip videos whose output already exists (resume-friendly),
and each array is published atomically so an interrupted run never leaves a
half-written file.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

from .parse import DEFAULT_MB, extract_motion_vectors
from .reencode import ffmpeg_available, parse_resolution, reencode


def _positive_int(s):
    v = int(s)
    if v < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return v


DEFAULT_EXTS = (
    ".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v",
    ".mpg", ".mpeg", ".wmv", ".flv", ".ts", ".m2ts",
)


def find_videos(root: Path, exts):
    """Yield every file under ``root`` whose suffix is in ``exts`` (recursive, sorted).

    Follows directory symlinks (dataset class/split dirs often point at shared
    storage), guarding against symlink cycles by resolved real path.
    """
    root = Path(root)
    seen = set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        real = os.path.realpath(dirpath)
        if real in seen:      # a symlink cycle led back here; do not recurse further
            dirnames[:] = []
            continue
        seen.add(real)
        dirnames.sort()
        for name in sorted(filenames):
            if Path(name).suffix.lower() in exts:
                yield Path(dirpath) / name


def output_path(video: Path, in_root: Path, out_root: Path, fmt: str) -> Path:
    """Mirror ``video``'s path relative to ``in_root`` under ``out_root``, with the array suffix."""
    rel = Path(video).relative_to(in_root)
    return Path(out_root) / rel.with_suffix("." + fmt)


def _convert_one(job):
    """Worker: extract one video into one array file. Returns (video, status, info).

    status is "ok" (info = shape tuple), "skip" (already present), or "error"
    (info = the exception repr). Never raises, so one bad file cannot sink the run.
    """
    video, out_path, mb, max_frames, dtype, fmt, overwrite, reenc = job
    video, out_path = Path(video), Path(out_path)
    try:
        if out_path.exists() and not overwrite:
            return (str(video), "skip", None)
        if reenc is not None:
            # Standardizing MV resolution/codec requires re-encoding first, then reading the
            # vectors from the canonical stream (a temp file cleaned up per video).
            with tempfile.TemporaryDirectory() as td:
                reenc_mp4 = os.path.join(td, "canonical.mp4")
                reencode(video, reenc_mp4, **reenc)
                mv = extract_motion_vectors(reenc_mp4, mb=mb, max_frames=max_frames,
                                            dtype=np.dtype(dtype))
        else:
            mv = extract_motion_vectors(video, mb=mb, max_frames=max_frames, dtype=np.dtype(dtype))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # The temp name must NOT end in the final .npy/.npz extension: if the process is
        # killed between here and os.replace, the leftover is an obvious ".tmp" that a
        # downstream "*.npy" glob will not ingest as a finished array.
        fd, tmpname = tempfile.mkstemp(dir=str(out_path.parent),
                                       prefix=".mvtmp-", suffix="." + fmt + ".tmp")
        os.close(fd)
        tmp = Path(tmpname)
        try:
            with open(tmp, "wb") as fh:
                if fmt == "npz":
                    np.savez_compressed(fh, mv=mv)
                else:
                    np.save(fh, mv)
            os.replace(tmp, out_path)  # atomic publish; safe across workers and resumes
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        # An all-zero array means no motion vectors were found (non-H.264 codec, an
        # all-keyframe clip, or a still video). The file is still written, but flag it.
        status = "ok" if mv.any() else "empty"
        return (str(video), status, tuple(int(s) for s in mv.shape))
    except Exception as exc:
        return (str(video), "error", repr(exc))


class _Progress:
    """A tqdm bar if tqdm is installed, otherwise a plain line-per-item fallback."""

    def __init__(self, total, quiet):
        self.total, self.quiet, self.n, self.bar = total, quiet, 0, None
        if not quiet:
            try:
                from tqdm import tqdm
                self.bar = tqdm(total=total, unit="vid")
            except Exception:
                self.bar = None

    def update(self, video, status):
        self.n += 1
        if self.bar is not None:
            self.bar.update(1)
        elif not self.quiet:
            print(f"[{self.n}/{self.total}] {status}: {video}", file=sys.stderr)

    def close(self):
        if self.bar is not None:
            self.bar.close()


def _write_manifest(path, rows):
    """Write a CSV log of the run: one row per video (sorted), with the output shape."""
    path = Path(path)
    if path.parent != Path(""):
        path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["video", "output", "status", "T", "H_mb", "W_mb"])
        for video, out_path, status, shape in sorted(rows):
            t = h = w = ""
            if shape and len(shape) == 4:
                t, h, w = shape[0], shape[1], shape[2]
            out = out_path if status != "error" else ""
            writer.writerow([video, out, status, t, h, w])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mv-extractor",
        description="Extract codec motion vectors from every video in a directory tree, in parallel.",
    )
    p.add_argument("input_dir", type=Path, help="directory searched recursively for videos")
    p.add_argument("output_dir", type=Path, help="directory the results are mirrored into")
    p.add_argument("-j", "--workers", type=int, default=os.cpu_count() or 1,
                   help="parallel worker processes (default: all CPUs)")
    p.add_argument("--mb", type=int, default=DEFAULT_MB,
                   help="macroblock size in pixels to bin by (default: 16)")
    p.add_argument("--ext", default=",".join(DEFAULT_EXTS),
                   help="comma-separated video extensions to include")
    p.add_argument("--format", choices=("npy", "npz"), default="npy",
                   help="output array format: npy (raw) or npz (compressed, key 'mv')")
    p.add_argument("--dtype", default="int32",
                   help="integer dtype of the output arrays (default: int32)")
    p.add_argument("--max-frames", type=_positive_int, default=None,
                   help="cap the number of frames decoded per video (>= 1)")
    p.add_argument("--overwrite", action="store_true",
                   help="re-extract even if the output already exists")

    reenc = p.add_argument_group(
        "canonical re-encode (opt-in)",
        "Re-encode each clip through a fixed H.264 recipe before extraction, so codec "
        "and resolution fingerprints do not leak into the vectors. Needs the ffmpeg CLI. "
        "Recipe defaults reproduce the reference pipeline; override any for other datasets.")
    reenc.add_argument("--reencode", action="store_true",
                       help="enable the canonical re-encode (implied by --resolution)")
    reenc.add_argument("--resolution", default=None, metavar="WxH",
                       help="exact rescale target, e.g. 512x512 or 512; aspect is NOT preserved "
                            "(the square, distorting form the reference uses). No default")
    reenc.add_argument("--crf", type=int, default=23, help="re-encode CRF (default: 23)")
    reenc.add_argument("--gop", type=int, default=12, help="re-encode GOP size (default: 12)")
    reenc.add_argument("--fps", type=float, default=8.0,
                       help="re-encode frame rate; <= 0 keeps the source rate (default: 8)")
    reenc.add_argument("--profile", default="main", help="libx264 profile (default: main)")
    p.add_argument("--manifest", type=Path, default=None,
                   help="optional CSV to write: video,output,status,T,H_mb,W_mb")
    p.add_argument("-q", "--quiet", action="store_true", help="suppress the progress bar")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    in_root = args.input_dir.resolve()
    out_root = args.output_dir.resolve()

    if not in_root.is_dir():
        print(f"error: input dir not found: {in_root}", file=sys.stderr)
        return 2
    try:
        dt = np.dtype(args.dtype)
    except TypeError:
        print(f"error: invalid --dtype: {args.dtype}", file=sys.stderr)
        return 2
    if dt.kind != "i" or dt.itemsize < 2:
        # Motion-vector values include negative source indices and pixel coordinates up
        # to the frame size, so unsigned or 1-byte types would corrupt or overflow.
        print(f"error: --dtype must be a signed integer of at least 2 bytes "
              f"(e.g. int16, int32, int64); got '{args.dtype}'", file=sys.stderr)
        return 2

    resolution = None
    if args.resolution is not None:
        try:
            resolution = parse_resolution(args.resolution)
        except ValueError as exc:
            print(f"error: {exc} (use WxH, e.g. 512x512)", file=sys.stderr)
            return 2
    reenc = None
    if args.reencode or resolution is not None:
        if not ffmpeg_available():
            print("error: --reencode/--resolution needs the ffmpeg CLI on PATH", file=sys.stderr)
            return 2
        reenc = {"resolution": resolution, "crf": args.crf, "gop": args.gop,
                 "fps": args.fps, "profile": args.profile}

    exts = tuple((e if e.startswith(".") else "." + e)
                 for e in (x.strip().lower() for x in args.ext.split(",")) if e)
    videos = list(find_videos(in_root, exts))
    if not videos:
        print(f"no videos with extensions {exts} under {in_root}", file=sys.stderr)
        return 1
    out_root.mkdir(parents=True, exist_ok=True)

    jobs = [(str(v), str(output_path(v, in_root, out_root, args.format)),
             args.mb, args.max_frames, args.dtype, args.format, args.overwrite, reenc)
            for v in videos]

    # Refuse to run if distinct videos map to the same output path (same stem, different
    # extension, in one folder). Otherwise one would silently overwrite the other, or two
    # workers would race the same file.
    collisions = {}
    for job in jobs:
        collisions.setdefault(job[1], []).append(job[0])
    dupes = {out: srcs for out, srcs in collisions.items() if len(srcs) > 1}
    if dupes:
        print(f"error: {len(dupes)} output path(s) collide; rename or drop the extras:",
              file=sys.stderr)
        for out, srcs in list(dupes.items())[:20]:
            print(f"  {out} <- {', '.join(sorted(srcs))}", file=sys.stderr)
        return 2

    counts = {"ok": 0, "empty": 0, "skip": 0, "error": 0}
    errors = []
    rows = []
    workers = max(1, args.workers)
    progress = _Progress(len(jobs), args.quiet)

    def _results():
        if workers == 1:  # serial: no pool, easier to debug and deterministic
            for job in jobs:
                yield job, _convert_one(job)
            return
        ex = ProcessPoolExecutor(max_workers=workers)
        try:
            future_to_job = {ex.submit(_convert_one, job): job for job in jobs}
            pending = set(future_to_job)
            try:
                for fut in as_completed(future_to_job):
                    pending.discard(fut)
                    yield future_to_job[fut], fut.result()
            except BrokenProcessPool as exc:
                # A worker died at the C level (e.g. a segfault decoding a malformed file).
                # Mark everything still in flight as an error so the run still finishes,
                # writes its manifest, and exits nonzero rather than crashing outright.
                for fut in pending:
                    job = future_to_job[fut]
                    yield job, (job[0], "error", f"worker process died: {exc!r}")
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

    for job, (video, status, info) in _results():
        counts[status] = counts.get(status, 0) + 1
        if status == "error":
            errors.append((video, info))
        rows.append((video, job[1], status, info if status in ("ok", "empty") else None))
        progress.update(video, status)
    progress.close()

    if args.manifest:
        _write_manifest(args.manifest, rows)

    print(f"done: {counts['ok']} extracted, {counts['empty']} all-zero, "
          f"{counts['skip']} skipped, {counts['error']} errors "
          f"({len(videos)} videos)", file=sys.stderr)
    if counts["empty"]:
        print(f"  warning: {counts['empty']} clip(s) produced all-zero motion vectors "
              f"(non-H.264 codec, an all-keyframe clip, or a still video). H.264 is the "
              f"reliable source; re-run with --reencode to transcode to H.264 first.",
              file=sys.stderr)
    for video, err in errors[:20]:
        print(f"  error {video}: {err}", file=sys.stderr)
    if len(errors) > 20:
        print(f"  ... and {len(errors) - 20} more errors", file=sys.stderr)
    return 1 if counts["error"] else 0
