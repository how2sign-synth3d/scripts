# `how2sign_align.py`

Aligns the [how2sign](https://how2sign.github.io/) green-screen videos and
annotations using the per-sequence frame offsets in `alignment_offsets.csv`.

The script does three things, each independently skippable:

1. **Annotations.** Writes `how2sign_{train,val,test}_aligned.csv` next to the
   input CSVs, with `START`/`END` shifted onto the aligned timeline and an
   extra `ALIGNED` column (`true`/`false`).
2. **Full-length videos.** Trims (or symlinks/hardlinks/copies/remuxes) the
   front and side videos into `--output_video_root`.
3. **Per-sentence clips.** Cuts one clip per annotation row into
   `--output_clip_root`.

## Install

```bash
pip install -r how2sign_align.requirements.txt
# also requires `ffmpeg` on PATH
```

## Expected input folder structure

### `--video_root`

how2sign green-screen videos, named with the original `-rgb_front` /
`-rgb_side` suffixes, organised by split and camera:

```
<video_root>/
  train/
    front/
      <SEQ>-rgb_front.mp4
      ...
    side/
      <SEQ>-rgb_side.mp4
      ...
  val/
    front/
      ...
    side/
      ...
  test/
    front/
      ...
    side/
      ...
```

`<SEQ>` is the sequence id used in the offsets CSV (`seq_name` column).
Missing files trigger warnings; the run continues with whatever is present.
Pass `--only_existing` to additionally drop sequences whose front video is
absent.

### `--offsets_csv`

A comma-separated file with one row per sequence and the columns:

| column         | type     | meaning                                                       |
| -------------- | -------- | ------------------------------------------------------------- |
| `seq_name`     | string   | sequence id (matches `<SEQ>` above)                           |
| `split`        | string   | one of `train`, `val`, `test`                                 |
| `offset_front` | int or "" | frame offset between cameras; empty when unknown             |
| `valid`        | bool     | `true`/`false`; only `true` rows are aligned                  |

Sign convention for `offset_front`:

- `< 0`: skip `|offset|` frames from the **front** video; how2sign
  `START`/`END` (which live on the front timeline) are shifted by
  `|offset| / fps` seconds.
- `> 0`: skip `offset` frames from the **side** video; annotations are
  unchanged.
- `= 0` / empty / `valid=false`: no trim, annotations unchanged.

The bundled `alignment_offsets.csv` covers the full how2sign green-screen
release.

### `--annotations_dir`

The official how2sign annotation CSVs, tab-separated, named exactly:

```
<annotations_dir>/
  how2sign_train.csv
  how2sign_val.csv
  how2sign_test.csv
```

Required columns: `VIDEO_NAME`, `SENTENCE_NAME`, `START`, `END`.
`VIDEO_NAME` is expected to end in `-rgb_front`; the script swaps that to
`-rgb_side` to derive the side-camera clip name.

## Output folder structure

```
<output_video_root>/<split>/{front,side}/<SEQ>-rgb_{front,side}.<ext>
<output_clip_root>/<split>/{front,side}/<SENTENCE_NAME>.<ext>
<annotations_dir>/how2sign_{train,val,test}_aligned.csv
```

`<ext>` is `.mp4` for `--codec x264|x264rgb` and `.mkv` for `--codec ffv1`.

## Minimal example

```bash
python how2sign_align.py \
    --video_root        <path/to/how2sign-green-screen> \
    --offsets_csv       <path/to/alignment_offsets.csv> \
    --annotations_dir   <path/to/annotations> \
    --output_video_root <path/to/videos-aligned> \
    --output_clip_root  <path/to/clips-aligned> \
    --workers           8 \
    --x264_preset       veryfast \
    --x264_crf          18
```

Run `python how2sign_align.py --help` for the full flag list,
including `--skip_annotations`, `--skip_videos`, `--skip_clips`,
`--only_existing`, `--limit`, `--passthrough_mode`, and `--dry_run`.
