# ADR-006: Crowd state (`crowd_state-1.0`, `crowd_global-1.0`) and the E2 comparison

- Status: accepted after two independent design reviews · 2026-12-07 · owner: Taha
- Builds on: Design Report v1.2 §6.3–6.4 (E2), §7.2 (M2), §7.3 (features), §7.4 (tensor views);
  ADR-005 (bottom-center anchor; crowd-state GT = all people)
- Code: `src/odins_eye/crowd_state/encoder.py`, `scripts/40_crowd_state.py`, `configs/crowd_state.yaml`;
  E2: `src/odins_eye/eval/crowd_state_error.py`, `scripts/92_e2.py`, `configs/e2.yaml`
- Review: an independent design review checked every definition against the spec and the MOT20 data
  before coding; the numbers quoted below come from it (GT and BoT-SORT A, profile A).

## Inputs
- **Predicted:** one `tracks-1.0` folder (a parquet per sequence), used as it is (ADR-005: no
  distractor filter). Tracks are **not interpolated** (the §7.2 M1 gap filling is not implemented;
  45–60 % of predicted tracks have gaps). The E2 count error therefore includes track gaps.
- **Ground truth:** MOT20 `gt.txt` rows with class 1 or class 7, any `consider` (ADR-005).
- `seqinfo.ini`: width W, height H, frame rate fps, length N. The run record stores the sha256 of every
  input file.

## Windows, grid, anchor
- Window length L = floor(window_s · fps + 0.5) frames (round half up), `window_s = 1.0`, MOT20 L = 25.
  Stride L; window w covers frames 1 + wL … (w + 1)L. The trailing partial window is dropped and the
  dropped frames are recorded (MOT20: 17 / 111 / 96 / 132 windows, 4 / 7 / 5 / 15 frames dropped).
- Every per-second rate divides by Δt = L / fps (not by `window_s`), so a rounded L stays exact.
- Grid G × G, G = 16 (spec default); E2 also reports G = 8 (HERMES open item, §6.7.3).
- Anchor point p: `anchor = body` → ((x1 + x2) / 2, y2); `anchor = head` → box center (§7.2, ADR-005).
  A sequence that mixes anchors is rejected. The **cell** uses p clipped into [0, W) × [0, H)
  (col = clip(floor(x / W · G), 0, G − 1), same for rows, as in E1 and viz). Velocities use the
  unclipped p, so a dataset whose boxes extend past the frame keeps their motion. In MOT20 this
  changes nothing: boxes are cut at the image edge (y2 − H ≤ 2.4 px; y2 ≥ H for 3.8–6.6 % of boxes).
  **Known bias:** a person leaving through the bottom edge keeps y2 ≈ H, so bottom-row vy is pulled
  toward 0 and their shrinking box height lowers τ · h.
- Image coordinates: x right, y **down**. Heading θ = atan2(vy, vx) in degrees in [0, 360):
  0° = right on screen, 90° = down on screen. Curl > 0 = clockwise on screen.
- Window times: t_start_s = (frame_start − 1) / fps, t_end_s = frame_end / fps; the window is
  [t_start_s, t_end_s).

## Per-track quantities in a window (a track = one track_id inside one sequence)
- n = number of the track's frames inside the window (gaps allowed).
- **Home cell** = the cell holding most of those frames; among tied cells, the one the track visited
  last (0.3–1.0 % of track-windows tie). The track was in its home cell during the window, so a cell
  with flow always has f0 > 0 (checked: 0 violations in MOT20, GT and predicted, G = 16 and 8).
  f0 counts frames in each cell, while n_tracks and the velocity features count each track once in
  its home cell, so the two describe slightly different populations (12–17 % of a track-window's
  frames lie outside its home cell).
- **Velocity** (vx, vy) in px/s = least-squares slope of x(t), y(t) with t = frame / fps, only if
  n ≥ `min_velocity_frames` = 10. Reason: predicted anchors jitter about 0.016 h per frame, so the slope
  error is ~0.29 h/s at n = 3 and ~0.05 h/s at n = 10; with n = 3 most standing people would look
  "moving". Tracks with n < 10 have no velocity; they still count in f0, n_tracks, births and
  deaths. The rule removes 2.2–2.8 % of GT and 6.2–7.6 % of predicted track-windows; every run
  records the share (`track_windows_without_velocity`).
- h = median box height in the window. Speed s = ‖(vx, vy)‖. **Moving** if s ≥ τ · h with
  τ = `stationary_heights_per_s` = 0.1 (configurable; height scaling handles perspective). E2 reports
  f9 at τ = 0.05 / 0.1 / 0.2 and the share of GT static persons (class 7) labelled stationary as a
  sanity check of τ.

## Per-cell features (12) and validity masks
All features are finite numbers (0 where undefined, §7.3 "features of empty cells are zero"); the masks
say which zeros are measurements.

| Mask | Rule |
|---|---|
| `occupied` | f0 > 0 |
| `flow_valid` | n_velocity ≥ 1 (tracks with a velocity whose home cell is the cell) |
| `speed_valid` | n_velocity ≥ 2 |
| `dir_valid` | n_moving ≥ 3 |
| `deriv_valid` | flow_valid and both axis derivatives defined (below) |

| # | Name | Definition (0 if its mask is false) |
|---|---|---|
| f0 | count | (1/L) Σ over the window's frames of the anchors in the cell |
| f1 | density | f0 / (cell area / 10,000 px²), cell area = (W / G)(H / G); not comparable across sequences |
| f2, f3 | vx, vy | mean velocity of the cell's velocity tracks (moving and stationary), px/s |
| f4 | speed_std | population std of their speeds (`speed_valid`) |
| f5 | divergence | ∂vx/∂x + ∂vy/∂y of the (f2, f3) field, 1/s (`deriv_valid`); includes perspective expansion |
| f6 | curl | ∂vy/∂x − ∂vx/∂y, 1/s (`deriv_valid`) |
| f7 | direction_entropy | Shannon entropy in bits of the 8-bin heading histogram of moving tracks; bin = floor(((θ + 22.5) mod 360) / 45), so bins are centred on 0°, 45°, …, 315° and 22.5° belongs to bin 1 (`dir_valid`). Its maximum is log2(min(n_moving, 8)) |
| f8 | counter_flow | share of moving tracks whose velocity has a negative dot product with the mean velocity of the moving tracks (heading > 90° away) (`dir_valid`). When that mean is near zero (balanced opposing streams) the reference direction is noisy, but f8 stays near 0.5 for most references; with an exactly zero mean every dot product is 0 and f8 = 0 |
| f9 | stationary | share of velocity tracks that are not moving (`flow_valid`) |
| f10 | births | tracks whose first frame f_first > 1 lies in the window, in the cell of that first anchor, per second |
| f11 | deaths | tracks whose last frame f_last < N lies in the window, in the cell of that last anchor, per second |

**Derivatives (mask-aware).** Only cells with `flow_valid` get derivatives. Along each axis: central
difference when both neighbours have flow; one-sided difference with the cell itself when one
neighbour has flow; undefined when none has. Neighbours outside the grid have no flow. Spacing W/G
(x) and H/G (y). Empty cells never act as zero velocity.

Extra columns: `n_tracks` (tracks with this home cell), `n_velocity`, `n_moving`, `h_median` (median h
of the velocity tracks, px; 0 if none). The §7.4 `mask [W, 256]` is `occupied`; the other masks
refine it per feature.

At G = 16 cells are small: of the occupied cells, `dir_valid` holds for only 5.5–6.8 % (GT) and
1.8–4.1 % (predicted), against 22–42 % at G = 8. E2 results for f7 and f8 are therefore read mainly at
G = 8.

## Global features (8 per window), `crowd_global-1.0`
total_count = Σ f0; count_change = (total_count_w − total_count_{w−1}) / Δt; mean_density = mean f1
over occupied cells; max_density = max f1; max_density_change = the largest per-cell **rise**,
max(0, max over cells (f1_w − f1_{w−1})) / Δt (the spec's "maximum density change per second", signed so that
it is the density rise M4 looks for; 0 when no cell rises); vx, vy = mean velocity of all velocity
tracks, each track weighted equally (people near the camera dominate because their px/s is larger);
max_counter_flow = max f8 over `dir_valid` cells.

**NaN marks an undefined global value:** count_change and max_density_change in window 0, mean_density
without an occupied cell, vx / vy without a velocity track, max_counter_flow without a `dir_valid` cell.
E2 uses only total_count among the globals (never NaN); a later consumer of the §7.4 `g [W, 8]` tensor must mask them.

## Formats
- `crowd_state-1.0` (one parquet per sequence, dense: every window × every cell): video_id, source,
  config_hash, window_id, frame_start, frame_end, t_start_s, t_end_s, cell_id (= row · G + col), row,
  col, the 5 masks, n_tracks, n_velocity, n_moving, h_median, f0–f11 (float32, named as above).
  `source` is `gt:class1+7` or `tracks:<detections>/<tracker>_<profile>`; it is the §7.2 M6
  `model_version` (which detector, tracker and profile produced the numbers). config_hash = first 12
  hex of the sha256 of the canonical crowd-state config.
- `crowd_global-1.0`: video_id, source, config_hash, window_id, frame_start, frame_end, t_start_s,
  t_end_s, the 8 global features.
- Schema metadata: format, G, window_s, L, fps, anchor type, τ, min_velocity_frames, units (`px`,
  `px/s`, density per 10,000 px²), input file sha256, dropped frames, and the births/deaths that fall in
  dropped frames.

## E2: predicted vs. GT crowd state (Q2, Step 7)
Rows are paired by (video_id, window_id, cell_id). Every table is given per sequence and pooled.
Bins are defined on GT only, so predicted false positives in GT-empty cells fall in the "empty" bin.

- **Cell bins** on GT f0 (lower bounds; the last bin is open): G = 16: empty (0), (0, 1), [1, 2),
  [2, 4), 4+; G = 8: empty, (0, 1), [1, 2), [2, 4), [4, 8), 8+ (at G = 16 the window mean never
  reaches 8). Every table shows the number of cells per bin, and a bin with fewer than 500 cells **in
  that table** (per sequence or pooled) is marked as too small to read.
- **Count:** per bin MAE, bias (pred − GT) and p50 / p90 / p95 of |error| of f0 (inputs for the
  ledger's `count_ci95` later). Per window: MAE, bias and relative error (%) of total_count, binned by
  GT people per frame (the E2 population, class 1 + 7) with the E1 lower bounds 0, 50, 100, 150, 200+
  (open top bin). This deviates from the §6.3 bins (0–50, 50–200, 200–500, …), which MOT20 fills with
  only 3 bins (52 / 175 / 129 windows); the E1 edges keep E1 and E2 comparable. A window can still fall
  in a different bin than in E1, whose population is scored class 1 only. Both are confounded with
  sequence.
- **Flow:** a GT-moving cell is `flow_valid` with GT cell speed ‖(f2, f3)‖ ≥ τ · GT h_median (the
  cell's mean flow is clearly non-zero, so its angle is defined). **Coverage** = share of GT-moving
  cells where the prediction is `flow_valid`. Over the covered cells: median and mean angle error (°)
  between the two (f2, f3) vectors, and speed error |‖pred (f2, f3)‖ − ‖GT (f2, f3)‖| / GT h_median
  (body heights per s). Covered cells whose predicted flow is slow are kept: a near-zero prediction for
  a moving GT cell is an error to measure.
- **Other features:** f4 where both sides are `speed_valid`; f5, f6 where both are `deriv_valid`;
  f7, f8 where both are `dir_valid`; f9 where both are `flow_valid`. Report MAE per bin and the mask
  agreement (both valid / either valid).
- **Births and deaths** are a fragmentation diagnostic, not a crowd measurement: totals per sequence,
  pred / GT ratio, split into border cells (row or col 0 or G − 1) and interior cells; window 0 is left
  out of births (the tracker's confirmation delay starts tracks at frames 2–4).
- **Runs:** 6 trackers (A and B) at G = 16; all 6 at G = 8; τ sensitivity for BoT-SORT A.

## Tests before results
- Known-answer synthetic fields: uniform translation → div = curl = 0; v = k(p − p0) → div = 2k;
  rotation with angular speed ω → curl = 2ω with the on-screen sign; 3 tracks right + 1 left →
  counter_flow 0.25; known heading histograms → known entropy; standing people → stationary 1.
- Edge cases: empty cells, single-track cells, track gaps, n < 10, first/last window, dropped frames,
  boxes beyond the image edge, births at frame 1 and deaths at frame N not counted.
- Degradation: dropping 20 % of GT boxes lowers total_count by ~20 %; splitting GT tracks raises births.
- GT vs. GT through E2 → every error 0 and coverage 100 %.

## Consequences
- The visualisation's flow (`viz/grid.py`, per-frame displacement) is a different, per-frame quantity;
  the demo labels it as such and does not claim it equals f2/f3.
- f1 is in px units without a homography; densities and divergence are not comparable across
  sequences or with metric crowd-safety thresholds.
