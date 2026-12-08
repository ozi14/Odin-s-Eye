# ADR-004: Trackers for Phase 1: BoxMOT ByteTrack, OC-SORT, BoT-SORT (motion only), shared settings

- Status: accepted · 2026-12-07 · owner: Taha
- Code: `src/odins_eye/perception/tracker.py`, `scripts/20_track.py`, configs `configs/track.yaml`,
  `configs/tracker/{bytetrack,ocsort,botsort}.yaml`; results tool `scripts/tools/e1_compare.py`
- Results: [`docs/results/step4/`](../results/step4/README.md)

## Decision
- Three motion-only trackers from BoxMOT 26.0.0 read the same official detections
  (`yolo26m_ft1_v3_1280`, ADR-003) and write `tracks-1.0`: ByteTrack, OC-SORT, BoT-SORT without ReID.
- **Profile A (main E1 table):** five shared concepts are identical for every tracker. **Profile B
  (sensitivity check):** the same concepts at each author's static MOT20 values. Method-specific
  settings are the published ones in both profiles. Nothing was tuned on the four MOT20 sequences.
- Every run stores the sha256 of each detection file it read (`inputs.json`), the sha256 of each
  output, the requested settings and the effective BoxMOT config/runtime values
  (`tracker_settings.json`). A run stops if BoxMOT changed any requested value or the tree is dirty.

## Shared settings and how each tracker spells them

| Concept | A | ByteTrack | OC-SORT | BoT-SORT |
|---|---|---|---|---|
| lowest usable score | 0.1 | `min_conf` | `min_conf` (read only with `use_byte`) | `track_low_thresh` |
| first-pass pool `score > high` | 0.6 | `track_thresh` | `det_thresh` | `track_high_thresh` |
| birth threshold | 0.6 | attribute `det_thresh` (BoxMOT ties it to `track_thresh`) | = high (no own knob) | `new_track_thresh` |
| lost-track lifetime | 30 | `max_lost_frames` (+`max_age`) | `max_age` | `max_lost_frames` (+`max_age`) |
| confirmation | 3 | not read (2nd match confirms) | `min_hits` | not read (2nd match confirms) |

Profile B (static MOT20 values from the original repos): ByteTrack high 0.6 / birth 0.7 / lifetime 30;
OC-SORT high = birth 0.4 / lifetime 30 / min_hits 3; BoT-SORT high 0.6 / birth 0.7 / lifetime 30. The
originals' track buffer is 30 effective: their evaluation code passes `frame_rate=30`. Sources with line
numbers are in the comments of `configs/tracker/*.yaml`.

Method-specific (both profiles): ByteTrack match 0.7 (MOT20 README), second pass 0.5, unconfirmed 0.7,
no score fusion (`--mot20`), Kalman `xyah`. OC-SORT IoU 0.3, `delta_t` 3, inertia 0.2 (BoxMOT default
0.1), `use_byte` off, Kalman `xysr`. BoT-SORT match 0.7 (MOT20), second 0.5, unconfirmed 0.7, no score
fusion, Kalman `xywh`, no embeddings.

## Known differences that are inherited, not chosen
- **Lifetime is one frame longer in ByteTrack/BoT-SORT**: a lost track can be re-found after 31 missed
  frames there and 30 in OC-SORT. The removed track stays in the lost pool for one more update, in the
  original ByteTrack code order as well.
- **Confirmation differs by design**: ByteTrack/BoT-SORT drop a new track's first frame (except frame 1);
  OC-SORT drops the first 3 frames of a track and 2 frames after every gap (`hit_streak`).
- **OC-SORT has no low-score pass** with `use_byte` off. In profile A it sees only boxes > 0.6, while
  ByteTrack/BoT-SORT also recover 0.1–0.6 boxes in their second pass.
- Output box = what the tracker reports (Kalman mean for ByteTrack/BoT-SORT, the observation for OC-SORT);
  score = the matched detection's score.

## Deviations from the published pipelines
- BoT-SORT: no camera motion compensation (MOT20 is a fixed camera; frames are not loaded) and no ReID.
- Output post-filters of the original evaluators (`w/h > 1.6` and minimum box area) are not applied, to
  any tracker.
- Adaptive per-sequence thresholds (ByteTrack/BoT-SORT for MOT17/MOT20-test) are not used.
- The tracker is updated on every frame, including empty ones (MOT20 has no empty detection frames).

## Acceptance test (before any result)
Scored GT boxes (score 1.0) fed in as detections, then E1. The rule fixed in advance was combined
HOTA >= 98 and every lost box explained.

| Tracker | HOTA | LocA | FP | FN (structural prediction) | Verdict |
|---|---|---|---|---|---|
| BoT-SORT | 99.53 | 99.19 | 0 | 1,823 (1,852) | pass |
| OC-SORT | 98.66 | 100.00 | 0 | 5,480 (5,544) | pass |
| ByteTrack | 95.31 | 96.37 | 3,924 | 5,899 (1,852) | adapter verified; ByteTrack ceiling |

The structural prediction counts the boxes a perfectly associating tracker cannot output, from the
confirmation rules above. ByteTrack's extra loss is its `xyah` Kalman filter: the aspect ratio has
process std 1e-2 and measurement std 1e-1, the same constants as the original `kalman_filter.py`, so the
reported width lags the detection. On MOT20-05, 2,492 output boxes have IoU < 0.5 with their own source
detection; changing only the Kalman type to `xywh` gives 0. **Decision: keep ByteTrack as published** and
report each tracker's GT-input HOTA as its ceiling. ByteTrack with `xywh` would be BoT-SORT without CMC.
Profiles A and B give byte-identical GT-input tracks (every score 1.0 is above every threshold).

## Not decided here
ReID trackers (BoT-SORT-ReID, StrongSORT, Deep OC-SORT), gap interpolation (all trackers or none),
adaptive thresholds, OC-SORT with `use_byte`.

## Result summary (E1, COMBINED; full tables in docs/results/step4)
Profile A HOTA: BoT-SORT 55.78, ByteTrack 54.80, OC-SORT 50.76. Profile B: 55.44, 54.54, 54.23. The
ranking holds in both profiles. OC-SORT gains 3.5 HOTA in B because with `use_byte` off it uses only
boxes above `high_thresh` (0.4 instead of 0.6). For density claims use local (grid) density: frame
density bins coincide with sequences.
