# How2Sign-Synth3D — Scripts

Utility scripts for the **How2Sign-Synth3D** dataset — a large-scale sign language dataset with synchronized multi-view recordings, SMPL-H body-model parameters, and synthetic data for dense landmark tracking.

> **Links:** [Project page](https://how2sign-synth3d.github.io/) · [Paper](https://openaccess.thecvf.com/content/CVPR2026F/papers/Tempfli_How2Sign-Synth3D_Markerless_Holistic_Sign_Language_Performance_Capture_and_Synthetic_Data_CVPRF_2026_paper.pdf) · [Dataset download](https://how2sign-synth3d.github.io/#download)

---

## Contents

| Script | Purpose |
|---|---|
| [`align_how2sign_greenscreen.py`](#align_how2sign_greenscreenpy) | Align the two views of the How2Sign green-screen and annotations |
| [`visualize_smplh.py`](#visualize_smplhpy) | Overlay the SMPL-H mesh on a full input video |
| [`visualize_sx.py`](#visualize_sxpy) | Overlay the SMPL-H mesh on a single frame from a `data.npz` file |

## Install

```bash
pip install -r requirements.txt
# also requires ffmpeg on PATH (for align_how2sign_greenscreen.py)
```

The two visualization scripts additionally require the **SMPL-H model** from
[mano.is.tue.mpg.de](https://mano.is.tue.mpg.de/). The scripts will
download it automatically on first run if you set your credentials:

```bash
export MANO_USERNAME=<your-email>
export MANO_PASSWORD=<your-password>
```

Alternatively, put the credentials in `~/.netrc` or enter them interactively
when prompted.

---

## `align_how2sign_greenscreen.py`

Aligns the [How2Sign](https://how2sign.github.io/) green-screen videos and
annotations using the per-sequence frame offsets in
`how2sign-greenscreen-camera-alignment.csv`.

The script does three things, each independently skippable:

1. **Annotations.** Writes `how2sign_{train,val,test}_aligned.csv` next to the
   input CSVs, with `START`/`END` shifted onto the aligned timeline and an
   extra `ALIGNED` column (`true`/`false`).
2. **Full-length videos.** Trims (or symlinks/hardlinks/copies/remuxes) the
   front and side videos into `--output_video_root`.
3. **Per-sentence clips.** Cuts one clip per annotation row into
   `--output_clip_root`.

### Expected input folder structure

#### `--video_root`

How2Sign green-screen videos, named with the original `-rgb_front` /
`-rgb_side` suffixes, organised by split and camera:

```
<video_root>/
  train/
    front/  <SEQ>-rgb_front.mp4 ...
    side/   <SEQ>-rgb_side.mp4  ...
  val/
    front/ ...
    side/  ...
  test/
    front/ ...
    side/  ...
```

`<SEQ>` is the sequence id used in the offsets CSV (`seq_name` column).
Missing files trigger warnings; the run continues with whatever is present.
Pass `--only_existing` to additionally drop sequences whose front video is
absent.

#### `--offsets_csv`

A comma-separated file with one row per sequence:

| column | type | meaning |
|---|---|---|
| `seq_name` | string | sequence id (matches `<SEQ>` above) |
| `split` | string | `train`, `val`, or `test` |
| `offset_front` | int or `""` | frame offset between cameras; empty when unknown |
| `valid` | bool | only `true` rows are aligned |

Sign convention for `offset_front`:

- `< 0` — skip `|offset|` frames from the **front** video; How2Sign
  `START`/`END` (which live on the front timeline) are shifted by
  `|offset| / fps` seconds.
- `> 0` — skip `offset` frames from the **side** video; annotations are
  unchanged.
- `= 0` / empty / `valid=false` — no trim, annotations unchanged.

The bundled `how2sign-greenscreen-camera-alignment.csv` covers the full
How2Sign green-screen release.

#### `--annotations_dir`

The official How2Sign annotation CSVs, tab-separated, named exactly:

```
<annotations_dir>/
  how2sign_train.csv
  how2sign_val.csv
  how2sign_test.csv
```

Required columns: `VIDEO_NAME`, `SENTENCE_NAME`, `START`, `END`.

### Output folder structure

```
<output_video_root>/<split>/{front,side}/<SEQ>-rgb_{front,side}.<ext>
<output_clip_root>/<split>/{front,side}/<SENTENCE_NAME>.<ext>
<annotations_dir>/how2sign_{train,val,test}_aligned.csv
```

`<ext>` is `.mp4` for `--codec x264|x264rgb` and `.mkv` for `--codec ffv1`.

### Minimal example

```bash
python align_how2sign_greenscreen.py \
    --video_root        <path/to/how2sign-green-screen> \
    --offsets_csv       how2sign-greenscreen-camera-alignment.csv \
    --annotations_dir   <path/to/annotations> \
    --output_video_root <path/to/videos-aligned> \
    --output_clip_root  <path/to/clips-aligned> \
    --workers           8 \
    --x264_preset       veryfast \
    --x264_crf          18
```

Run `python align_how2sign_greenscreen.py --help` for the full flag list,
including `--skip_annotations`, `--skip_videos`, `--skip_clips`,
`--only_existing`, `--limit`, `--passthrough_mode`, and `--dry_run`.

---

## `visualize_smplh.py`

Overlays the SMPL-H body mesh on every frame of an input video and writes a
new video with the mesh blended in.

Reads per-frame SMPL-H parameters (pose `thetas`, shape `beta`, `translations`,
and camera calibration) from a `.npz` file produced alongside the dataset.

### Usage

```bash
python visualize_smplh.py \
    --video_path <path/to/video.mp4> \
    --npz_path   <path/to/params.npz> \
    --out_path   <path/to/output.mp4>   # optional; defaults to out_vis/
```

| Flag | Default | Description |
|---|---|---|
| `--video_path` | `assets/test.mp4` | Input video |
| `--npz_path` | `assets/test.npz` | NPZ with SMPL-H parameters |
| `--out_path` | `out_vis/<stem>_vis.mp4` | Output video path |
| `--smplh_npz` | `smplh/neutral/model.npz` | SMPL-H model file |
| `--alpha` | `0.7` | Mesh opacity (0 = transparent, 1 = opaque) |
| `--max_frames` | all | Stop after this many frames |

The SMPL-H model is downloaded automatically on first run (see [Install](#install)).

---

## `visualize_sx.py`

Overlays the SMPL-H mesh on a **single frame** from a `data.npz` file and
saves a PNG. Useful for quick inspection of the 3D fitting quality.

Supports three overlay modes: `mesh` (pyrender-rendered mesh), `vertices`
(projected dots), or `none` (raw frame, no overlay).

### Usage

```bash
python visualize_sx.py \
    --npz_path   <path/to/data.npz> \
    --frame_idx  0 \
    --out_path   <path/to/output.png>   # optional; defaults to out_vis/
```

| Flag | Default | Description |
|---|---|---|
| `--npz_path` | `data.npz` | NPZ produced by the dataset pipeline |
| `--frame_idx` | `0` | Frame index to render |
| `--out_path` | `out_vis/<name>_overlay.png` | Output image path |
| `--smplh_npz` | `smplh/neutral/model.npz` | SMPL-H model file |
| `--alpha` | `0.7` | Mesh opacity (used when `--mode mesh`) |
| `--mode` | `mesh` | `mesh`, `vertices`, or `none` |
| `--vertex_radius` | `1` | Dot radius in pixels (used when `--mode vertices`) |

The SMPL-H model is downloaded automatically on first run (see [Install](#install)).

---

## Citation

If you use How2Sign-Synth3D, please cite:

```bibtex
@InProceedings{Tempfli_2026_CVPR,
    author    = {Tempfli, Levente and Huber, Stephan and Koller, Oscar and Duarte, Amanda},
    title     = {How2Sign-Synth3D: Markerless Holistic Sign Language Performance Capture
                 and Synthetic Data for Dense Landmark Tracking},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and
                 Pattern Recognition (CVPR) Findings},
    month     = {June},
    year      = {2026},
    pages     = {3501--3509}
}
```

This dataset builds on [How2Sign](https://how2sign.github.io/). If you use the underlying data, please also cite the original [How2Sign paper (Duarte et al., CVPR 2021)](https://how2sign.github.io/#publication).
