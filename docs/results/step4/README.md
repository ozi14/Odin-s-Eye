# Step 4 results: tracking on MOT20 + E1 (official)

> Three motion-only trackers on the official Step 3 detections, scored by E1 (TrackEval, validated in
> E0). Tracking code at commit `199ca2b` (clean) for every run, E1 scoring at `8d455cc` (clean). Settings and reasons:
> [ADR-004](../../decisions/ADR-004-trackers.md). Detections: [Step 3](../step3/README.md).

## What was run

```bash
# acceptance test (scored GT boxes as detections), then the real runs, A = shared, B = published
python scripts/20_track.py tracker=<bytetrack|ocsort|botsort> profile=<A|B> detections=gt
python scripts/20_track.py tracker=<bytetrack|ocsort|botsort> profile=<A|B>
python scripts/90_evaluate.py predictions_dir=data/interim/tracks/<detections>/<tracker>_<profile>
python scripts/tools/acceptance_structural_fn.py docs/results/step4/acceptance_structural_fn.csv
python scripts/tools/e1_compare.py docs/results/step4   # tables, provenance and run-record copies
```

| Setting | Value |
|---|---|
| Code | tracking at `199ca2b` (clean; the first GT-A runs at `877d8ce` gave the same output bytes); E1 at `8d455cc` (clean, bottom-center grid anchor, ADR-005); see `provenance.json` |
| Trackers | BoxMOT 26.0.0: ByteTrack, OC-SORT, BoT-SORT (no ReID, no CMC); torch 2.14.1 (`env.json`) |
| Profile A | shared: min_conf 0.1, high 0.6, birth 0.6, lifetime 30, min_hits 3 |
| Profile B | each author's static MOT20 values (ByteTrack/BoT-SORT birth 0.7, OC-SORT high = birth 0.4); OC-SORT's 0.4 and ByteTrack's match 0.7 come from the authors' MOT20 test-set commands, the only MOT20 settings they publish |
| Detections | `data/interim/detections/yolo26m_ft1_v3_1280/` (same sha256 in all 6 runs, `provenance.json`) |
| Output | `data/interim/tracks/<detections>/<tracker>_<profile>/MOT20-0X.parquet` (tracks-1.0, not in git) |
| Device / speed | Mac M4 Max, CPU, 124–1,124 fps per sequence (`tracking_summary.csv`) |

Exact requested and effective tracker values per run: `tracker_settings/<tracker>_<profile>.json`.

## Acceptance test: GT boxes as detections

Pass rule: combined HOTA >= 98 and the lost boxes explained. The rule was agreed before the runs (in
the planning discussion, not in git; it is first committed with these docs). The structural
prediction (`acceptance_structural_fn.csv`) counts the boxes a perfectly associating tracker cannot
output because of its confirmation rule; it was computed while the acceptance runs were in progress,
before their scores were read, and committed afterwards.

| Tracker | HOTA | LocA | FP | FN | FN predicted | Verdict |
|---|---|---|---|---|---|---|
| BoT-SORT | 99.53 | 99.19 | 0 | 1,823 | 1,852 | pass |
| OC-SORT | 98.66 | 100.00 | 0 | 5,480 | 5,544 | pass |
| ByteTrack | 95.31 | 96.37 | 3,924 | 5,899 | 1,852 | **fails the rule**; adapter verified, accepted as ByteTrack's ceiling (ADR-004) |

- BoT-SORT and OC-SORT lose 1.6 % and 1.2 % *fewer* boxes than predicted (29 and 64 boxes). Likely
  mechanism, not itemised: another track's box covers a GT box in its birth frame.
- ByteTrack's extra loss comes from its published `xyah` Kalman filter (the aspect ratio barely
  follows the measurement), not from the adapter: 3,906 output boxes have IoU < 0.5 with their own
  source detection (0 / 5 / 1,409 / 2,492 in 01/02/03/05), and on MOT20-05 the count drops to 0 when only
  the Kalman type is switched to `xywh`. 3,899 output boxes have IoU < 0.5 with every GT box of their
  frame (0 / 2 / 1,408 / 2,489), so they are certain FP and each leaves its GT box as FN: they cover
  3,899 of the 3,924 FP, and with the structural count 5,751 of the 5,899 FN. The remaining 148 FN and
  25 FP are not itemised.
- Profiles A and B give byte-identical GT-input tracks, since every GT score (1.0) is above every
  threshold. These HOTA values are each tracker's **ceiling** in the tables below.

## Results (COMBINED over MOT20-01/02/03/05, 1,134,614 scored GT boxes)

| Tracker | Profile | HOTA | DetA | AssA | LocA | MOTA | IDF1 | IDSW | FP | FN | Ceiling |
|---|---|---|---|---|---|---|---|---|---|---|---|
| BoT-SORT | A | **55.78** | 59.54 | 52.40 | 83.66 | 74.09 | 70.06 | 2,295 | 17,396 | 274,262 | 99.53 |
| ByteTrack | A | 54.80 | 58.94 | 51.09 | 83.26 | 73.75 | 69.29 | 2,377 | 18,923 | 276,560 | 95.31 |
| OC-SORT | A | 50.76 | 51.67 | 49.96 | 84.35 | 63.25 | 65.78 | 2,165 | 6,719 | 408,043 | 98.66 |
| BoT-SORT | B | **55.44** | 58.76 | 52.45 | 83.71 | 73.16 | 69.88 | 2,073 | 14,927 | 287,585 | 99.53 |
| ByteTrack | B | 54.54 | 58.23 | 51.22 | 83.34 | 72.92 | 69.18 | 2,153 | 15,812 | 289,288 | 95.31 |
| OC-SORT | B | 54.23 | 56.57 | 52.12 | 83.94 | 69.74 | 69.43 | 2,455 | 13,584 | 327,285 | 98.66 |

### HOTA by local density (grid 16x16, scored GT people per cell, bottom-center anchor)

A person is placed in the cell of their feet (box bottom-center, ADR-005). The visualisation already
uses this point, and the crowd state (Step 6) will use it too. "Cell-frames" counts (frame, cell) pairs.

| People in cell | Cell-frames | GT boxes | BoT-SORT A | ByteTrack A | OC-SORT A | BoT-SORT B | ByteTrack B | OC-SORT B |
|---|---|---|---|---|---|---|---|---|
| 1 | 454,752 | 454,752 | 64.49 | 63.26 | 60.59 | 64.00 | 63.03 | 63.37 |
| 2–3 | 262,843 | 586,999 | 53.58 | 52.79 | 47.46 | 53.27 | 52.45 | 51.51 |
| 4–7 | 21,471 | 92,439 | 44.63 | 44.48 | 36.54 | 44.22 | 43.75 | 42.12 |
| 8+ ⚠️ | 53 | 424 | 52.72 | 52.71 | 36.74 | 52.74 | 52.62 | 46.56 |

⚠️ Bin 8+ holds 53 cell-frames and 424 GT boxes (0.04 %); its HOTA is not reliable and no claim rests
on it. The bins are the E1 config's (`[0, 1, 2, 4, 8]`), fixed before the results; they were not changed
after seeing them. Empty cells (bin 0) hold only false positives (HOTA 0 by definition). Full counts
(FN, FP, IDSW, IDF1 per bin): `e1_grid_density.csv`.

With the box-center anchor used before ADR-005, 79–97 % of GT boxes sit in a different grid row, so the
bins contain different cells (e.g. 8+ had 293 cell-frames / 2,531 boxes). The 1 → 2–3 → 4–7 trend was the same
(BoT-SORT A 65.77 / 53.26 / 42.93 with center vs 64.49 / 53.58 / 44.63 with bottom-center).

### HOTA by frame density (scored GT people per frame)

| People in frame | Frames (sequences) | BoT-SORT A | ByteTrack A | OC-SORT A | BoT-SORT B | ByteTrack B | OC-SORT B |
|---|---|---|---|---|---|---|---|
| 0–49 | 1,741 (01, 02) | 64.18 | 63.86 | 61.44 | 63.90 | 63.61 | 62.72 |
| 50–99 | 2,064 (01, 02, 03) | 60.37 | 59.85 | 56.59 | 60.07 | 59.39 | 58.69 |
| 100–149 | 939 (03 only) | 64.49 | 63.08 | 59.70 | 64.20 | 62.98 | 62.18 |
| 150–199 | 3,176 (03, 05) | 55.23 | 54.23 | 49.59 | 54.79 | 53.97 | 53.51 |
| 200+ | 1,011 (05 only) | 55.49 | 54.46 | 49.37 | 55.30 | 54.12 | 53.75 |

## Findings

1. **Same HOTA ranking in both profiles: BoT-SORT > ByteTrack > OC-SORT** (A 55.78 / 54.80 / 50.76,
   B 55.44 / 54.54 / 54.23). The order is not the same on every metric: OC-SORT has the best LocA and
   the fewest FP in both profiles and the fewest IDSW in A, and in B it beats ByteTrack on AssA
   (52.12 vs 51.22) and IDF1 (69.43 vs 69.18).
2. **Most of OC-SORT's gap in profile A comes from the shared threshold.** With `use_byte` off, OC-SORT
   uses only boxes above `high_thresh` for association and births (the minimum track score is 0.600 in
   A and 0.400 in B). Profile A drops every box <= 0.6 (14.4 / 16.2 / 20.3 / 25.4 % of boxes in
   01/02/03/05); B admits the 0.4–0.6 band (5.8 / 6.3 / 7.9 / 9.8 %), so FN falls by 80,758 and HOTA
   rises by 3.5. That closes 3.8 of the 5.0 points between OC-SORT and BoT-SORT; 1.2 remain in B.
   ByteTrack and BoT-SORT keep 0.1–0.6 boxes through their second pass, so A vs B changes them by only
   0.26 / 0.34 HOTA (B's higher birth threshold adds FN). OC-SORT with its own BYTE pass (`use_byte`)
   was not run.
3. **HOTA falls steeply with local density.** For every tracker and profile, HOTA falls from 1 person
   per cell (~61–64) through 2–3 (~47–54) to 4–7 (~37–45). The share of missed GT boxes grows with it
   (BoT-SORT A: 16 % FN at 1 person, 27 % at 2–3, 46 % at 4–7), in line with Step 3's finding that
   occlusion drives detection misses. This is a descriptive breakdown: the bins are not controlled for
   sequence or person size. Bin 8+ (424 boxes) is too small to read.
4. **Frame density is confounded with the sequence.** 100–149 contains only MOT20-03 frames and 200+
   only MOT20-05, so the frame curve is not monotonic (100–149 above 50–99 in all 6 runs, and 200+
   above 150–199 in 5 of 6). Use the grid table for density claims (Q1).
5. **ByteTrack and BoT-SORT are close** (1.0 HOTA in A, 0.9 in B), and the gap narrows in denser cells
   (A: 1.23 at 1 person, 0.80 at 2–3, 0.15 at 4–7; B: 0.97 / 0.82 / 0.47; descriptive, no uncertainty
   estimate, and the 4–7 gap is within plausible noise). BoT-SORT's lead is
   larger in AssA (+1.31 in A, +1.23 in B) than in DetA (+0.60, +0.53). On GT input, ByteTrack's `xyah`
   box lag lowers its AssA too (95.27 vs 99.25), so the Kalman state is a plausible part of the
   association gap; ByteTrack with `xywh` was only run as a diagnostic on GT input, not on real
   detections.

## Verification
- Tests: 54 passed at the tracking commit (50 unit, 4 integration), 85 after the anchor change; 27 cover the tracker adapter (shared-setting
  mapping, shipped configs in both profiles, birth behaviour, runtime-value guard, frame handling).
- Two independent reviews of the code and configs against the BoxMOT 26 source and the original
  repositories (file and flag), and independent recomputations of the numbers above: own sha256, own
  CLEAR matcher (TP/FP/FN/IDSW equal per sequence) and a TrackEval HOTA rerun (max difference 7e-15).
  These reviews were run as separate agents; their scripts are not part of the repo. After the
  bottom-center regeneration, a third review recomputed the GT side of the grid table (samples and GT
  people per bin, for both anchors) from the raw files and checked every quoted number; the per-bin
  HOTA/FN/FP values come from the E1 runs and were not recomputed independently a second time.
- The regeneration also re-pointed the GT-A tracking runs to their `199ca2b` reruns (`*__gt-2`); their
  tracks are byte-identical to the first runs, so only the timing columns of `tracking_summary.csv` changed.
- `scripts/tools/e1_compare.py` stops if the files on disk are not the ones the E1 run scored (it infers
  the scored tracking run from write times, since E1 does not record input hashes), a run was made on
  a dirty tree, or the trackers read different detection files.

## Files

| File | Content |
|---|---|
| `e1_overall.csv` | COMBINED metrics per detections × tracker × profile, with the GT-input ceiling |
| `e1_frame_density.csv`, `e1_grid_density.csv` | COMBINED density-bin tables (samples, GT people, FN, FP, IDSW, HOTA, IDF1) |
| `acceptance_structural_fn.csv` | predicted structural FN per sequence for the acceptance test |
| `tracking_summary.csv` | frames, updates, rows, IDs, seconds, fps for every tracking run |
| `tracker_settings/` | requested + effective BoxMOT settings of the 6 real runs |
| `provenance.json` | which E1 and tracking run each row comes from, commits, input sha256 |
| `env.json` | machine and library versions of the tracking runs |
