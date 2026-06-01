"""Align how2sign green-screen videos and annotations.

Driven by ``assets/alignment_offsets.csv``, this script:

1. Writes aligned copies of the how2sign annotation CSVs
   (``assets/how2sign_{split}_aligned.csv``) with shifted ``START``/``END``
   for sequences whose ``offset_front`` is negative.
2. Produces lossless trimmed copies of the front and side videos under
   ``<output_video_root>/<split>/{front,side}/``.
3. Cuts per-sentence clips from the trimmed videos into
   ``<output_clip_root>/<split>/{front,side}/<SENTENCE_NAME>.mp4``.

Sign convention (from the user's frame-skip snippet):

- ``offset_front < 0`` → skip ``|offset|`` frames from the FRONT video start.
- ``offset_front > 0`` → skip ``offset`` frames from the SIDE video start.

how2sign START/END timestamps are on the FRONT-camera timeline, so the
annotations only need to be updated when ``offset_front < 0``:
``new_t = max(0, old_t - |offset| / fps)``.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
from tqdm import tqdm

log = logging.getLogger("update_how2sign")

SPLITS = ("train", "val", "test")
FRONT_SUFFIX = "-rgb_front"
SIDE_SUFFIX = "-rgb_side"
FRONT_DIR = "front"
SIDE_DIR = "side"
VIDEO_EXT = ".mp4"

# Lossless ffmpeg codec presets. All use -an (no audio).
# Note: with -crf 0 the output is mathematically lossless regardless of
# preset; the preset only trades encode speed for file size.
CODEC_ARGS = {
    "x264": ["-c:v", "libx264", "-preset", "medium", "-crf", "0", "-pix_fmt", "yuv420p"],
    "x264rgb": ["-c:v", "libx264rgb", "-preset", "medium", "-crf", "0"],
    "ffv1": ["-c:v", "ffv1", "-level", "3"],
}

X264_PRESETS = (
    "ultrafast", "superfast", "veryfast", "faster", "fast",
    "medium", "slow", "slower", "veryslow", "placebo",
)

# Output container extension per codec. ffv1 cannot be muxed into mp4.
CODEC_EXT = {
    "x264": ".mp4",
    "x264rgb": ".mp4",
    "ffv1": ".mkv",
}


# --------------------------------------------------------------------------- #
# Data loading                                                                 #
# --------------------------------------------------------------------------- #


@dataclass
class OffsetEntry:
    seq_name: str
    split: str
    offset_front: int | None
    valid: bool


def load_offsets(path: Path) -> dict[str, OffsetEntry]:
    table: dict[str, OffsetEntry] = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            seq = row["seq_name"].strip()
            if not seq:
                continue
            raw = row["offset_front"].strip()
            offset = int(raw) if raw else None
            valid = row["valid"].strip().lower() == "true"
            table[seq] = OffsetEntry(seq, row["split"].strip(), offset, valid)
    return table


def seq_from_video_name(video_name: str) -> str:
    return re.sub(rf"{re.escape(FRONT_SUFFIX)}$", "", video_name)


# --------------------------------------------------------------------------- #
# fps probing                                                                  #
# --------------------------------------------------------------------------- #


class FpsCache:
    def __init__(self, video_root: Path, default_fps: float | None = None) -> None:
        self.video_root = video_root
        self.default_fps = default_fps
        self._cache: dict[str, float] = {}

    def get(self, seq_name: str, split: str) -> float | None:
        if seq_name in self._cache:
            cached = self._cache[seq_name]
            return cached if cached > 0 else None
        path = self.video_root / split / FRONT_DIR / f"{seq_name}{FRONT_SUFFIX}{VIDEO_EXT}"
        if not path.exists():
            if self.default_fps:
                log.debug("Front video missing, using default fps %.3f: %s",
                          self.default_fps, path)
                self._cache[seq_name] = float(self.default_fps)
                return float(self.default_fps)
            log.warning("Front video missing for fps probe: %s", path)
            self._cache[seq_name] = 0.0
            return None
        cap = cv2.VideoCapture(str(path))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
        finally:
            cap.release()
        if not fps or fps != fps:  # 0 or NaN
            log.warning("Invalid fps (%s) from %s", fps, path)
            self._cache[seq_name] = 0.0
            return None
        self._cache[seq_name] = float(fps)
        return float(fps)


# --------------------------------------------------------------------------- #
# Annotation update                                                            #
# --------------------------------------------------------------------------- #


def update_annotations(
    annotations_dir: Path,
    splits: Iterable[str],
    offsets: dict[str, OffsetEntry],
    fps_cache: FpsCache,
    dry_run: bool,
    restrict_to: set[str] | None = None,
) -> None:
    splits = list(splits)
    log.info("Updating annotations for splits=%s (probes fps via OpenCV "
             "for negative-offset rows)", splits)
    for split in splits:
        src = annotations_dir / f"how2sign_{split}.csv"
        dst = annotations_dir / f"how2sign_{split}_aligned.csv"
        if not src.exists():
            log.warning("Annotation file missing: %s", src)
            continue

        rows_in = 0
        rows_aligned_true = 0
        rows_aligned_false = 0
        rows_shifted = 0

        with src.open(newline="") as fh:
            reader = csv.reader(fh, delimiter="\t")
            header = next(reader)
            try:
                vn_idx = header.index("VIDEO_NAME")
                start_idx = header.index("START")
                end_idx = header.index("END")
            except ValueError as e:
                log.error("Missing column in %s: %s", src, e)
                continue
            rows_raw = list(reader)
        out_header = header + ["ALIGNED"]
        out_rows: list[list[str]] = [out_header]
        for row in tqdm(rows_raw, desc=f"annot {split}", unit="row"):
            if not row:
                continue
            rows_in += 1
            seq = seq_from_video_name(row[vn_idx])
            if restrict_to is not None and seq not in restrict_to:
                continue
            entry = offsets.get(seq)
            aligned = False
            if entry is None or not entry.valid or entry.offset_front is None:
                aligned = False
            elif entry.offset_front >= 0:
                aligned = True
            else:
                fps = fps_cache.get(seq, entry.split)
                if fps is None:
                    aligned = False
                else:
                    shift = (-entry.offset_front) / fps
                    try:
                        start = float(row[start_idx])
                        end = float(row[end_idx])
                    except ValueError:
                        log.warning("Bad START/END in %s row %s", src, row)
                        aligned = False
                    else:
                        row[start_idx] = f"{max(0.0, start - shift):.3f}"
                        row[end_idx] = f"{max(0.0, end - shift):.3f}"
                        aligned = True
                        rows_shifted += 1
            row.append("true" if aligned else "false")
            out_rows.append(row)
            if aligned:
                rows_aligned_true += 1
            else:
                rows_aligned_false += 1

        log.info(
            "[%s] annotations: in=%d aligned_true=%d aligned_false=%d shifted=%d -> %s",
            split, rows_in, rows_aligned_true, rows_aligned_false, rows_shifted, dst,
        )
        if dry_run:
            continue
        with dst.open("w", newline="") as fh:
            writer = csv.writer(fh, delimiter="\t")
            writer.writerows(out_rows)


# --------------------------------------------------------------------------- #
# Video trimming + clipping                                                    #
# --------------------------------------------------------------------------- #


def run_ffmpeg(cmd: list[str], dry_run: bool) -> bool:
    if dry_run:
        log.info("DRY-RUN: %s", " ".join(cmd))
        return True
    log.debug("Running: %s", " ".join(cmd))
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0:
        log.error("ffmpeg failed (%d): %s\n%s", proc.returncode, " ".join(cmd),
                  proc.stderr.decode("utf-8", errors="replace"))
        return False
    return True


def trim_video(src: Path, dst: Path, skip_frames: int, codec_args: list[str],
               dry_run: bool) -> bool:
    """Trim ``skip_frames`` frames from the start of ``src`` into ``dst``.

    ``-vsync 0`` (a.k.a. ``-fps_mode passthrough`` on newer ffmpeg) keeps
    each surviving frame's source timestamp so the output fps matches the
    source exactly.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    vf = f"select='gte(n,{skip_frames})',setpts=PTS-STARTPTS"
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src),
        "-vf", vf,
        "-vsync", "0",
        "-an",
        *codec_args,
        str(dst),
    ]
    return run_ffmpeg(cmd, dry_run)


def remux_video(src: Path, dst: Path, dry_run: bool) -> bool:
    """Stream-copy ``src`` into ``dst`` (typically a different container)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src),
        "-c", "copy",
        "-an",
        str(dst),
    ]
    return run_ffmpeg(cmd, dry_run)


def copy_video(src: Path, dst: Path, dry_run: bool) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dry_run:
        log.info("DRY-RUN: cp %s %s", src, dst)
        return True
    shutil.copy2(src, dst)
    return True


def symlink_video(src: Path, dst: Path, dry_run: bool) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    target = src.resolve()
    if dry_run:
        log.info("DRY-RUN: ln -s %s %s", target, dst)
        return True
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(target)
    return True


def hardlink_video(src: Path, dst: Path, dry_run: bool) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dry_run:
        log.info("DRY-RUN: ln %s %s", src, dst)
        return True
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.link(src, dst)
        return True
    except OSError as e:
        log.warning("hardlink failed (%s); falling back to copy: %s -> %s",
                    e, src, dst)
        shutil.copy2(src, dst)
        return True


def process_video_pair(entry: OffsetEntry, video_root: Path,
                       output_video_root: Path, codec_args: list[str],
                       out_ext: str, dry_run: bool,
                       passthrough_mode: str = "symlink",
                       ) -> tuple[bool, bool, bool, bool]:
    """Return (front_trimmed, side_trimmed, front_copied, side_copied).

    ``passthrough_mode`` controls how the un-trimmed track is materialised
    when the chosen container matches the input (``out_ext == VIDEO_EXT``):
    ``"copy"`` duplicates bytes, ``"symlink"`` (default) creates a symlink
    to the source, ``"hardlink"`` creates a hardlink (same filesystem only).
    When the container differs, the file must be remuxed regardless.
    """
    split_dir = video_root / entry.split
    out_dir = output_video_root / entry.split
    front_src = split_dir / FRONT_DIR / f"{entry.seq_name}{FRONT_SUFFIX}{VIDEO_EXT}"
    side_src = split_dir / SIDE_DIR / f"{entry.seq_name}{SIDE_SUFFIX}{VIDEO_EXT}"
    front_dst = out_dir / FRONT_DIR / f"{entry.seq_name}{FRONT_SUFFIX}{out_ext}"
    side_dst = out_dir / SIDE_DIR / f"{entry.seq_name}{SIDE_SUFFIX}{out_ext}"

    front_trimmed = side_trimmed = front_copied = side_copied = False

    if not front_src.exists():
        log.warning("Missing front video: %s", front_src)
    if not side_src.exists():
        log.warning("Missing side video: %s", side_src)

    # When the chosen output container differs from the input (.mp4), we
    # cannot simply copy/link the file -- downstream stages look for files
    # with ``out_ext``. Remux (stream-copy) into the new container instead.
    same_container = (out_ext == VIDEO_EXT)

    def _passthrough(src: Path, dst: Path) -> bool:
        if not same_container:
            return remux_video(src, dst, dry_run)
        if passthrough_mode == "symlink":
            return symlink_video(src, dst, dry_run)
        if passthrough_mode == "hardlink":
            return hardlink_video(src, dst, dry_run)
        return copy_video(src, dst, dry_run)

    off = entry.offset_front if entry.valid else None
    if off is not None and off < 0 and front_src.exists():
        if trim_video(front_src, front_dst, -off, codec_args, dry_run):
            front_trimmed = True
    elif front_src.exists():
        if _passthrough(front_src, front_dst):
            front_copied = True

    if off is not None and off > 0 and side_src.exists():
        if trim_video(side_src, side_dst, off, codec_args, dry_run):
            side_trimmed = True
    elif side_src.exists():
        if _passthrough(side_src, side_dst):
            side_copied = True

    return front_trimmed, side_trimmed, front_copied, side_copied


def trim_all_videos(offsets: dict[str, OffsetEntry], splits: set[str],
                    video_root: Path, output_video_root: Path,
                    codec_args: list[str], out_ext: str,
                    dry_run: bool, workers: int,
                    passthrough_mode: str = "symlink") -> None:
    targets = [e for e in offsets.values() if e.split in splits]
    log.info("Trimming/copying %d video pairs across %d splits "
             "(passthrough_mode=%s)",
             len(targets), len(splits), passthrough_mode)

    counts = {"front_trim": 0, "side_trim": 0, "front_copy": 0, "side_copy": 0}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {
            ex.submit(process_video_pair, e, video_root, output_video_root,
                      codec_args, out_ext, dry_run, passthrough_mode): e
            for e in targets
        }
        for fut in tqdm(as_completed(futures), total=len(futures),
                        desc="videos", unit="pair"):
            ft, st, fc, sc = fut.result()
            counts["front_trim"] += int(ft)
            counts["side_trim"] += int(st)
            counts["front_copy"] += int(fc)
            counts["side_copy"] += int(sc)
    log.info("Video summary: %s", counts)


def cut_clip(src: Path, dst: Path, start: float, end: float,
             codec_args: list[str], dry_run: bool) -> bool:
    """Cut ``[start, end)`` from ``src`` into ``dst``.

    Uses *input* seek (``-ss``/``-t`` before ``-i``) so ffmpeg fast-seeks
    via the demuxer instead of decoding-and-discarding from t=0. This is
    dramatically faster when many short clips are taken from long videos;
    the tradeoff is that the cut snaps to the nearest preceding keyframe
    (a few frames of slop at clip boundaries).
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.0, end - start)
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start:.3f}",
        "-t", f"{duration:.3f}",
        "-i", str(src),
        "-vsync", "0",
        "-an",
        *codec_args,
        str(dst),
    ]
    return run_ffmpeg(cmd, dry_run)


def cut_all_clips(annotations_dir: Path, splits: Iterable[str],
                  source_root: Path, output_clip_root: Path,
                  codec_args: list[str], out_ext: str,
                  include_unaligned: bool,
                  dry_run: bool, workers: int) -> None:
    """Cut per-sentence clips from ``source_root``.

    ``source_root`` is the already-trimmed ``output_video_root`` and
    per-row timestamps are used as-is.
    """
    jobs: list[tuple[Path, Path, float, float]] = []
    splits = list(splits)
    log.info("Scanning aligned annotations to build clip jobs")
    for split in splits:
        aligned_csv = annotations_dir / f"how2sign_{split}_aligned.csv"
        if not aligned_csv.exists():
            log.warning("Aligned annotations missing, skip clips: %s", aligned_csv)
            continue
        with aligned_csv.open(newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            rows = list(reader)
        for row in tqdm(rows, desc=f"scan {split}", unit="row"):
            if not include_unaligned and row.get("ALIGNED", "false") != "true":
                continue
            vn = row["VIDEO_NAME"]
            sentence_name = row["SENTENCE_NAME"]
            try:
                start = float(row["START"])
                end = float(row["END"])
            except ValueError:
                continue
            if end <= start:
                continue

            # Front clip.
            src_front = source_root / split / FRONT_DIR / f"{vn}{out_ext}"
            dst_front = output_clip_root / split / FRONT_DIR / f"{sentence_name}{out_ext}"
            jobs.append((src_front, dst_front, start, end))
            # Side clip: swap -rgb_front → -rgb_side in both the source
            # video name and the sentence (output clip) name.
            vn_side = vn.replace(FRONT_SUFFIX, SIDE_SUFFIX)
            sentence_side = sentence_name.replace(FRONT_SUFFIX, SIDE_SUFFIX)
            if vn_side == vn or sentence_side == sentence_name:
                log.debug("Skipping side clip (no front suffix): %s", vn)
                continue
            src_side = source_root / split / SIDE_DIR / f"{vn_side}{out_ext}"
            dst_side = output_clip_root / split / SIDE_DIR / f"{sentence_side}{out_ext}"
            jobs.append((src_side, dst_side, start, end))

    log.info("Cutting %d clips", len(jobs))
    written = skipped = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = []
        for src, dst, s, e in jobs:
            if not src.exists() and not dry_run:
                log.warning("Source missing for clip: %s", src)
                skipped += 1
                continue
            futures.append(ex.submit(cut_clip, src, dst, s, e, codec_args, dry_run))
        for fut in tqdm(as_completed(futures), total=len(futures),
                        desc="clips", unit="clip"):
            if fut.result():
                written += 1
            else:
                skipped += 1
    log.info("Clip summary: written=%d skipped=%d", written, skipped)


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--video_root", type=Path, required=True,
                   help="Root containing <split>/{front,side}/<seq>-rgb_{front,side}.mp4")
    p.add_argument("--offsets_csv", type=Path, required=True,
                   help="Path to alignment_offsets.csv")
    p.add_argument("--annotations_dir", type=Path, required=True,
                   help="Directory containing how2sign_{train,val,test}.csv")
    p.add_argument("--output_video_root", type=Path, default=None,
                   help="Where trimmed/copied videos are written "
                        "(default: <video_root>/../videos_aligned)")
    p.add_argument("--output_clip_root", type=Path, default=None,
                   help="Where per-sentence clips go "
                        "(default: <video_root>/../clips_aligned)")
    p.add_argument("--codec", choices=tuple(CODEC_ARGS), default="x264")
    p.add_argument("--x264_preset", choices=X264_PRESETS, default=None,
                   help="Override x264/x264rgb preset (default: medium). "
                        "Faster presets still produce lossless output at -crf 0; "
                        "only file size grows.")
    p.add_argument("--x264_crf", type=int, default=None,
                   help="Override x264/x264rgb CRF (default: 0 = lossless). "
                        "Use e.g. 18 for visually-lossless output with "
                        "drastically faster encodes and smaller files. "
                        "Pair with --x264_preset veryfast for the biggest "
                        "speed win on the trim stage.")
    p.add_argument("--default_fps", type=float, default=None,
                   help="Fallback fps used when the front video file is "
                        "missing (e.g. 24 for how2sign). Lets you test the "
                        "annotation stage without any videos present.")
    p.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    p.add_argument("--workers", type=int, default=1,
                   help="Number of parallel ffmpeg jobs. libx264 already uses "
                        "all cores per encode, so 1 is usually best for x264; "
                        "increase for ffv1 (which is mostly single-threaded).")
    p.add_argument("--only_existing", action="store_true",
                   help="Restrict processing to sequences whose front video "
                        "file is actually present under <video_root>/<split>/.")
    p.add_argument("--limit", type=int, default=None,
                   help="Process at most N sequences (after --only_existing "
                        "filtering). Useful for smoke tests.")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--include_unaligned_clips", action="store_true",
                   help="Also cut clips for rows whose ALIGNED=false")
    p.add_argument("--skip_annotations", action="store_true")
    p.add_argument("--skip_videos", action="store_true")
    p.add_argument("--skip_clips", action="store_true")
    p.add_argument("--passthrough_mode",
                   choices=("symlink", "hardlink", "copy"),
                   default="symlink",
                   help="How to materialise un-trimmed tracks in the aligned "
                        "output tree when the container is unchanged: "
                        "symlink (default, instant), hardlink (instant, "
                        "same filesystem only), or copy (duplicates bytes).")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    output_video_root = args.output_video_root or (args.video_root.parent / "videos_aligned")
    output_clip_root = args.output_clip_root or (args.video_root.parent / "clips_aligned")
    codec_args = list(CODEC_ARGS[args.codec])
    if args.x264_preset and args.codec in ("x264", "x264rgb"):
        try:
            i = codec_args.index("-preset")
            codec_args[i + 1] = args.x264_preset
        except ValueError:
            pass
    if args.x264_crf is not None and args.codec in ("x264", "x264rgb"):
        try:
            i = codec_args.index("-crf")
            codec_args[i + 1] = str(args.x264_crf)
        except ValueError:
            pass
    out_ext = CODEC_EXT[args.codec]

    log.info("video_root=%s output=%s clips=%s codec=%s",
             args.video_root, output_video_root, output_clip_root, args.codec)

    offsets = load_offsets(args.offsets_csv)
    log.info("Loaded %d offset entries", len(offsets))

    splits_set = set(args.splits)
    offsets = {k: v for k, v in offsets.items() if v.split in splits_set}

    # Sanity-check that the videos referenced by the offsets table are
    # actually present on disk. We always check; --only_existing additionally
    # filters out the missing ones.
    missing_front: list[Path] = []
    missing_side: list[Path] = []
    for e in offsets.values():
        fp = (args.video_root / e.split / FRONT_DIR /
              f"{e.seq_name}{FRONT_SUFFIX}{VIDEO_EXT}")
        sp = (args.video_root / e.split / SIDE_DIR /
              f"{e.seq_name}{SIDE_SUFFIX}{VIDEO_EXT}")
        if not fp.exists():
            missing_front.append(fp)
        if not sp.exists():
            missing_side.append(sp)
    if missing_front or missing_side:
        log.warning(
            "Video presence check: %d/%d front and %d/%d side videos missing "
            "under %s",
            len(missing_front), len(offsets),
            len(missing_side), len(offsets),
            args.video_root,
        )
        for p in missing_front[:5]:
            log.warning("  missing front: %s", p)
        if len(missing_front) > 5:
            log.warning("  ... and %d more front", len(missing_front) - 5)
        for p in missing_side[:5]:
            log.warning("  missing side: %s", p)
        if len(missing_side) > 5:
            log.warning("  ... and %d more side", len(missing_side) - 5)
    else:
        log.info("Video presence check: all %d front + side videos found",
                 len(offsets))

    if args.only_existing:
        before = len(offsets)
        offsets = {
            k: v for k, v in offsets.items()
            if (args.video_root / v.split / FRONT_DIR /
                f"{v.seq_name}{FRONT_SUFFIX}{VIDEO_EXT}").exists()
        }
        log.info("--only_existing: %d/%d sequences have front videos present",
                 len(offsets), before)

    if args.limit is not None and len(offsets) > args.limit:
        kept = dict(list(offsets.items())[: args.limit])
        log.info("--limit: keeping first %d/%d sequences", len(kept), len(offsets))
        offsets = kept

    # Restrict the annotation stage to the kept sequences so the aligned
    # CSVs only reference videos that exist on disk.
    kept_seqs = set(offsets.keys())

    fps_cache = FpsCache(args.video_root, default_fps=args.default_fps)

    if not args.skip_annotations:
        update_annotations(args.annotations_dir, args.splits, offsets,
                           fps_cache, args.dry_run,
                           restrict_to=kept_seqs if (args.only_existing or args.limit) else None)

    if not args.skip_videos:
        trim_all_videos(offsets, splits_set, args.video_root,
                        output_video_root, codec_args, out_ext,
                        args.dry_run, args.workers,
                        passthrough_mode=args.passthrough_mode)

    if not args.skip_clips:
        cut_all_clips(args.annotations_dir, args.splits,
                      output_video_root, output_clip_root, codec_args, out_ext,
                      args.include_unaligned_clips, args.dry_run,
                      args.workers)

    return 0


if __name__ == "__main__":
    sys.exit(main())
