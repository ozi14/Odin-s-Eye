# Track overlays, density heatmaps and demo videos

The renderer streams MOTChallenge frames with OpenCV, reads the sequence's own fps, and writes
MP4, per-frame CSV diagnostics, JSON metadata and optional snapshots. It requires no detector
weights or GPU. Configuration lives in `configs/viz.yaml`; existing frozen schemas are unchanged.

## Run with ground truth first

From the repository root, after `uv sync --locked` and downloading MOT20:

On Explorer, perform dependency installation inside a compute-node job, not on the login node.
See [compute-node setup](../slurm/README.md#one-time-setup-compute-node).

```bash
uv run --no-sync python scripts/30_visualize.py --cfg job
uv run --no-sync python scripts/30_visualize.py sequence=MOT20-01 mode=boxes end=125 'snapshots=[1,100]'
uv run --no-sync python scripts/30_visualize.py sequence=MOT20-01 mode=density end=125
uv run --no-sync python scripts/30_visualize.py sequence=MOT20-01 mode=combined end=125
```

Outputs go to a new `experiments/YYYYMMDD_viz_<source>_<mode>/` folder, with numbered suffixes
for reruns. Files include `demo.mp4`, `demo.csv`, `demo.json`, the resolved `config.yaml`,
`git.json`, and `input.json` (annotation/Parquet and seqinfo hashes). Commit before a reported
run, and check `git.json` records a clean working tree. Runs while developing are marked dirty.
Nothing under `experiments/` or `data/` is committed.
Set `experiment.root=/path/to/runs` to place runs elsewhere. CLI tests point this at pytest's
`tmp_path`, so test runs do not create folders in the repository's `experiments/` directory.

GT mode uses scored pedestrians only (`consider=1`, `mot_class=1`). It is explicitly labeled
**ground truth**, not model performance. No preparation step is required; it reads `gt/gt.txt`.

## Predicted tracks or saved detections

```bash
uv run --no-sync python scripts/30_visualize.py source=tracks input_path=data/interim/tracks/mytracker/MOT20-01.parquet end=125
uv run --no-sync python scripts/30_visualize.py source=detections input_path=data/interim/detections/mydetector/MOT20-01.parquet mode=boxes render.min_score=0.1 end=125
```

Parquet inputs must match `tracks-1.0` or `detections-1.0` and contain only the requested video.
Detection IDs are local to a frame: the renderer never turns them into persistent person IDs,
trails or motion. Flow-only mode rejects detections. Combined mode still draws their boxes
and heatmap, with a warning in the video that motion is unavailable.

## What the overlays mean

- `boxes`: deterministic ID colours, confidence scores and trails; `render.trail_seconds` bounds
  history. A missing frame or ID breaks the trail rather than joining an unobserved path.
- `density`: instantaneous people per image cell. A person's body anchor is its box's bottom
  centre; a head anchor is the box centre. Anchors of partly visible boxes are clipped to the
  image edge. Fully off-image boxes are excluded from the heatmap (still counted in the displayed
  box count). The CSV includes both counts.
- `flow`: mean anchor velocity from consecutive observations of the same ID and anchor type.
  Velocities use sequence fps and pixels/second. White arrows show direction, with length
  proportional to `render.arrow_seconds` but capped at two cells for readability. CSV
  `motion_tracks` is the number of consecutive ID matches; zero means no motion evidence.
- `combined`: heatmap, arrows, boxes and trails together. Use individual modes for dense scenes
  where boxes and arrows become crowded.
- `density_flow`: heatmap and motion arrows together, without boxes and trails.

The default grid is 16×16. The Turbo colour scale stays fixed at 0–8+ people/cell across frames
and sequences (`render.density_max` overrides it); empty cells are transparent. These are image
measurements, **not people/m²**, calibrated physical flow, compression or safety scores.
Opposing motion can cancel in the mean; it is not a measure of motion diversity. No new
`crowd_state` schema or E2 result is implied by these visual diagnostics.

The visualization uses bottom-centre body anchors, while E1 density bins currently use box
centres. These spatial bins are not directly interchangeable. The team must agree on a shared
convention before Step 6 and E2; this visualization change does not choose that convention.

Frames are 1-based; `start` and `end` are inclusive. Video plays at the original fps, with no
frame dropping. `max_width` downsizes footage without stretching it; a separate banner holds
labels so it never covers people. Snapshots use the original frame numbers. Existing output
files are never overwritten; failed frame decoding removes the incomplete video and snapshots.

## Small real-data demo without the full MOT20 download

The official preview is compressed and lower resolution than the benchmark images. It can be
used for a demonstration, never reported detection/tracking benchmark scores. Download the
official preview and labels into an ignored local directory, then prepare a separate root:

```bash
mkdir -p data/raw/preview-downloads
curl -fL https://motchallenge.net/sequenceVideos/MOT20-01-raw.mp4 -o data/raw/preview-downloads/MOT20-01.mp4
curl -fL https://motchallenge.net/data/MOT20Labels.zip -o data/raw/preview-downloads/MOT20Labels.zip
uv run --no-sync python scripts/tools/prepare_mot20_preview.py --video data/raw/preview-downloads/MOT20-01.mp4 --labels data/raw/preview-downloads/MOT20Labels.zip --output data/raw/MOT20-preview
uv run --no-sync python scripts/30_visualize.py data.raw_dir=data/raw/MOT20-preview mode=combined 'snapshots=[1,200,429]'
```

Preparation verifies fps, aspect ratio and decoded frame count against the labels, then rescales
annotation coordinates to the preview's resolution. `preview_source.json` records source URLs,
hashes, scale factors and attribution; it is copied into the visualization run. Preview videos
are visibly labeled **COMPRESSED PREVIEW**. Credit MOTChallenge / MOT20, Dendorfer et al. (2020);
the preview and derived demo are under CC BY-NC-SA 3.0, separate from the repository's MIT code.
Source: https://motchallenge.net/data/MOT20/.

## Reproducible synthetic failure examples (no downloads)

```bash
uv run --no-sync python scripts/tools/make_viz_fixture.py data/raw/viz-fixture
uv run --no-sync python scripts/30_visualize.py data.raw_dir=data/raw/viz-fixture sequence=SYNTHETIC-01 source=tracks input_path=data/raw/viz-fixture/synthetic_predictions.parquet 'snapshots=[45,65]'
```

This creates 100 frames at 25 fps. ID 2 is deliberately dropped on frames 40–55; ID 3 is renamed
30 from frame 60. The scene is visibly labeled **SYNTHETIC TEST SCENE — no model inference**.
Compare against `synthetic_gt.parquet` using another run. These illustrate missed detections
and ID changes; they are injected examples, not observed YOLO or tracker failures.

## Validation

`uv run --no-sync pytest -ra` covers known grid counts and boundary cases, fps-scaled motion,
new IDs and gaps, video decoding and timing, empty frames, cleanup on failure, Hydra CLI use,
and mocked SLURM submission. Dataset-dependent integration tests continue to skip without the
original MOT20 images and weights. Real scheduler/GPU execution needs Explorer access.
