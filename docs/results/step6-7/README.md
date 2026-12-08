# Steps 6–7 results: crowd state (M2) on MOT20 and E2 (predicted vs. GT crowd state)

> Q2: *How accurately can crowd state be measured from predicted tracks, compared with ground-truth
> tracks?* The crowd state is the 16×16-cell, 1-second description of ADR-006 (12 features per cell, 8
> per window). It was computed once from GT people (class 1 + 7, ADR-005) and once from each Step 4
> tracker run, and E2 compares the two cell by cell. Definitions, masks and metrics:
> [ADR-006](../../decisions/ADR-006-crowd-state.md). Tracks: [Step 4](../step4/README.md).

## What was run

| | |
|---|---|
| Inputs | GT `gt.txt` class 1 + 7 (1,261,469 boxes); the 6 tracking runs of Step 4 (BoT-SORT, ByteTrack, OC-SORT; profiles A, B) on `yolo26m_ft1_v3_1280` |
| Crowd state | `scripts/40_crowd_state.py`, G = 16 (main) and G = 8 (sensitivity), 1 s windows (L = 25 frames from `seqinfo.ini`), velocity for tracks with ≥ 10 frames in a window, moving if speed ≥ 0.1 body heights / s; τ = 0.05 and 0.2 for GT and BoT-SORT A at G = 16 only |
| Perfect-detector check | the 3 trackers (profile A) on GT class 1 + 7 boxes as detections (`detections=gt_people`, score 1.0, IDs removed), then the same crowd state and E2 at G = 16 and 8 |
| Windows | 17 / 111 / 96 / 132 per sequence (356 in total); 4 / 7 / 5 / 15 trailing frames dropped |
| E2 | `scripts/92_e2.py`; bins on GT only; every feature scored only where both sides pass its mask |
| Code | crowd state at `ee94059` (18 runs, clean); perfect-detector tracking and crowd state (9 runs) and E2 at `715b179` (clean; the encoder is unchanged since `ee94059`); every E2 input matches a crowd-state output by sha256 (`provenance.json`) |
| Compute | Mac M4 Max; all 18 crowd-state runs took 23 s, E2 4 s |

Unless noted, numbers are COMBINED (cells pooled over the 4 sequences, so MOT20-05 weighs most) for
**BoT-SORT A, G = 16**. Bins with fewer than 500 cells are marked ⚠️ and not read.

## Results

### Count per cell (f0, people per cell, window mean)

| GT people in cell | Cells | GT mean | MAE | Bias (pred − GT) | p90 abs. error | p95 abs. error |
|---|---|---|---|---|---|---|
| empty | 49,148 | 0 | 0.01 | +0.01 | 0.00 | 0.00 |
| (0, 1) | 17,635 | 0.49 | 0.20 | −0.04 | 0.48 | 0.64 |
| [1, 2) | 16,376 | 1.28 | 0.35 | −0.25 | 1.00 | 1.16 |
| [2, 4) | 7,496 | 2.47 | 0.90 | −0.85 | 2.00 | 2.48 |
| 4+ ⚠️ | 481 | 4.54 | 2.53 | −2.53 | 4.44 | 4.92 |

Bias by tracker (same bins):

| GT people in cell | BoT-SORT A | ByteTrack A | OC-SORT A | BoT-SORT B | ByteTrack B | OC-SORT B |
|---|---|---|---|---|---|---|
| (0, 1) | −0.04 | −0.04 | −0.09 | −0.05 | −0.05 | −0.06 |
| [1, 2) | −0.25 | −0.25 | −0.39 | −0.26 | −0.26 | −0.30 |
| [2, 4) | −0.85 | −0.85 | −1.21 | −0.90 | −0.90 | −0.98 |
| 4+ ⚠️ | −2.53 | −2.53 | −3.15 | −2.62 | −2.63 | −2.77 |

### People per frame (total_count per window)

Mean relative error |pred − GT| / GT over windows, per sequence:

| Sequence | GT people / frame | BoT-SORT A bias | BoT-SORT A | ByteTrack A | OC-SORT A | BoT-SORT B | ByteTrack B | OC-SORT B |
|---|---|---|---|---|---|---|---|---|
| MOT20-01 | 52.3 | −11.0 | 20.6 % | 20.7 % | 29.2 % | 21.7 % | 21.8 % | 24.1 % |
| MOT20-02 | 59.7 | −12.5 | 20.2 % | 20.3 % | 28.5 % | 21.5 % | 21.6 % | 23.3 % |
| MOT20-03 | 139.6 | −23.6 | 15.8 % | 15.9 % | 27.9 % | 17.1 % | 17.2 % | 20.5 % |
| MOT20-05 | 222.4 | −59.4 | 26.6 % | 26.7 % | 40.4 % | 28.2 % | 28.3 % | 31.9 % |
| All 356 windows | 141.2 | −32.8 | 21.4 % | 21.5 % | 32.8 % | 22.8 % | 22.9 % | 25.8 % |

Every window of every tracker undercounts. By GT people per frame (BoT-SORT A): 0–50: 18.3 %
(52 windows), 50–100: 19.8 % (89), 100–150: 14.0 % (45), 150–200: 20.1 % (41), 200+: 26.9 % (129).
These bins are confounded with sequence (200+ is almost all MOT20-05). The E2 population includes the
static persons (class 7), which E1 does not score, so these totals are not comparable with E1 recall.

### Flow (mean velocity of a cell, f2 / f3)

A GT-moving cell has a GT velocity whose speed is ≥ 0.1 body heights / s. Coverage = share of those
cells where the prediction also has a velocity. Errors are over the covered cells.

| GT people in cell | GT-moving cells | Coverage | Angle error median | Angle error mean | GT speed median | Speed error median |
|---|---|---|---|---|---|---|
| (0, 1) | 7,694 | 0.72 | 4.2° | 7.6° | 0.37 | 0.034 |
| [1, 2) | 12,016 | 0.86 | 6.1° | 12.2° | 0.30 | 0.038 |
| [2, 4) | 5,101 | 0.88 | 8.2° | 17.5° | 0.25 | 0.044 |
| 4+ ⚠️ | 313 | 0.86 | 12.0° | 22.3° | 0.20 | 0.047 |

Speeds in body heights per second.

At G = 8 (cells 4× larger): coverage 0.74 / 0.90 / 0.95 / 0.98 and median angle error 3.4° / 4.4° /
5.3° / 6.6° for (0, 1) / [1, 2) / [2, 4) / [4, 8) (8+: 478 cells ⚠️). Coverage at G = 16 in the
readable bins by tracker: BoT-SORT A and ByteTrack A 0.72–0.88, BoT-SORT B 0.72–0.87, ByteTrack B
0.71–0.87, OC-SORT B 0.70–0.84, OC-SORT A 0.67–0.78.

### Other cell features (BoT-SORT A, G = 8, cells where both sides pass the mask, bins ≥ 500 cells)

| Feature (mask) | Bins | Cells | GT mean \|value\| | MAE | MAE / GT mean | Mask agreement |
|---|---|---|---|---|---|---|
| f4 speed std (≥ 2 tracks), px/s | [1, 2) … 8+ | 793–4,809 | 11.6–13.9 | 4.4–5.0 | 0.36–0.39 | 0.54–0.94 |
| f5 divergence (derivatives defined), 1/s | [1, 2) … 8+ | 569–4,597 | 0.07–0.16 | 0.06–0.08 | 0.48–0.88 | 0.83–0.95 |
| f6 curl, 1/s | [1, 2) … 8+ | 569–4,597 | 0.11–0.23 | 0.07–0.08 | 0.36–0.64 | 0.83–0.95 |
| f7 direction entropy (≥ 3 moving), bits | [2, 4), [4, 8) | 1,592, 2,531 | 0.65, 0.87 | 0.26, 0.35 | 0.40 | 0.57, 0.75 |
| f8 counter-flow share (≥ 3 moving) | [2, 4), [4, 8) | 1,592, 2,531 | 0.033, 0.042 | 0.019, 0.038 | 0.59, 0.90 | 0.57, 0.75 |
| f9 stationary share (velocity) | (0, 1) | 706 | 0.02 | 0.02 | 0.95 | 0.61 |
| f9 stationary share (velocity) | [1, 2) … 8+ | 588–5,429 | 0.22–0.28 | 0.07–0.11 | 0.28–0.48 | 0.89–0.98 |

At G = 16 the same features have larger relative errors. MAE / GT mean for [1, 2) / [2, 4): divergence
0.92 / 1.12 (0.66 in (0, 1)), curl 0.59 / 0.72, speed std 0.55 / 0.63, stationary share 0.32 / 0.40;
f7 / f8 have ≥ 500 both-valid cells only in [2, 4) (570 cells). The bins count people per cell, so
the same bin is a 4× lower density at G = 8 than at G = 16; the comparison is not like for like.
Cell ranges above are the smallest and largest bin.

### Births and deaths (fragmentation diagnostic, G = 16)

| pred / GT | BoT-SORT A | ByteTrack A | OC-SORT A | BoT-SORT B | ByteTrack B | OC-SORT B |
|---|---|---|---|---|---|---|
| births, all cells | 1.66 | 1.67 | 1.62 | 1.49 | 1.50 | 1.67 |
| births, border cells | 0.99 | 1.00 | 0.97 | 0.94 | 0.95 | 1.04 |
| births, interior cells | 5.31 | 5.38 | 5.22 | 4.49 | 4.53 | 5.15 |
| deaths, all cells | 1.70 | 1.71 | 1.68 | 1.52 | 1.53 | 1.74 |
| deaths, border cells | 0.66 | 0.67 | 0.56 | 0.60 | 0.61 | 0.70 |
| deaths, interior cells | 4.16 | 4.20 | 4.33 | 3.69 | 3.72 | 4.21 |

BoT-SORT A counts: births 3,028 vs 1,828 GT (border 1,536 vs 1,547, interior 1,492 vs 281); deaths
2,986 vs 1,760 GT (border 818 vs 1,239, interior 2,168 vs 521). Window 0 is left out of births. The
border / interior split depends on the grid: at G = 8, border births are 1.04–1.16 × GT, border deaths
0.91–1.05 × and interior deaths 6.2–7.4 ×.

### Stationary threshold (τ) check on GT

Share of GT track-windows with a velocity that are labelled stationary:

| Sequence | class 1, τ = 0.05 | class 1, τ = 0.1 | class 1, τ = 0.2 | class 7, τ = 0.05 | class 7, τ = 0.1 | class 7, τ = 0.2 |
|---|---|---|---|---|---|---|
| MOT20-01 | 0.03 | 0.12 | 0.35 | 0.15 | 0.46 | 0.84 |
| MOT20-02 | 0.09 | 0.18 | 0.43 | 0.62 | 0.86 | 0.96 |
| MOT20-03 | 0.02 | 0.04 | 0.16 | 0.46 | 0.69 | 0.82 |
| MOT20-05 | 0.16 | 0.23 | 0.36 | 0.72 | 0.91 | 0.97 |

Class 7 has 102 / 444 / 896 / 3,619 track-windows, class 1 has 794 / 6,245 / 12,645 / 25,966.

### Perfect-detector check: how much of the error is the tracker's?

The trackers were rerun with every GT person (class 1 + 7) given as a detection, so detection errors
are zero and what remains comes from the tracker. Tracks kept 99.6–99.9 % of the 1,261,469 input
boxes (ByteTrack 1,259,475, OC-SORT 1,255,931, BoT-SORT 1,259,626).

| Metric (G = 16 unless noted) | BoT-SORT A, real detections | BoT-SORT A, GT boxes | ByteTrack A, GT boxes | OC-SORT A, GT boxes |
|---|---|---|---|---|
| People per frame, mean relative error | 21.4 % | 0.15 % | 0.16 % | 0.45 % |
| Cell count bias, [2, 4) | −0.85 | −0.004 | −0.004 | −0.008 |
| Cell count bias, 4+ ⚠️ | −2.53 | −0.008 | −0.008 | −0.006 |
| Flow coverage, (0, 1) / [1, 2) / [2, 4) | 0.72 / 0.86 / 0.88 | 0.98 / 1.00 / 1.00 | 0.98 / 1.00 / 1.00 | 0.99 / 1.00 / 1.00 |
| Median angle error, [1, 2) / [2, 4) | 6.1° / 8.2° | 0.20° / 0.19° | 0.20° / 0.18° | 0.00° / 0.00° |
| Births pred / GT, interior cells | 5.31 | 0.98 | 0.98 | 0.97 |
| Deaths pred / GT, interior cells | 4.16 | 0.98 | 0.98 | 0.98 |

At G = 8 (BoT-SORT A, bins [2, 4) and [4, 8)), MAE / GT mean of the other features drops from
0.36–0.90 with real detections to 0.01–0.04 with GT boxes (speed std 0.02 / 0.01, divergence 0.04 /
0.04, curl 0.03 / 0.03, entropy 0.03 / 0.02, counter-flow 0.04 / 0.04, stationary 0.01 / 0.01).
OC-SORT's zero median angle error (97 % of cells exactly 0; mean 0.08–0.18°) is expected: for a
matched track it writes the observed box (here the GT box), while ByteTrack and BoT-SORT write the
Kalman-filtered box.

**Confounds.** The check tests the trackers in an easier regime than real use: every box has score
1.0 (above the 0.6 thresholds), so the low-score second association pass and the birth threshold never
act; there are no false positives and no box noise. The GT boxes also include people no detector
could see (8.4 % of boxes have visibility < 0.1; the class-7 boxes are not scored by MOTChallenge), so
the gap between the two settings includes a floor that no real detector can reach.

## Findings

0. **With perfect detections the trackers add almost no error; the large error appears only with real
   detections.** With GT boxes as detections, the same tracker code gives a 0.15–0.45 % count error,
   flow coverage ≥ 0.97 (≥ 0.998 from one person per cell up), sub-degree median and mean angle
   errors, and births / deaths within 5 % of GT over all cells (0.96–1.04 ×; border deaths up to 7 %
   for ByteTrack). With the real detections the same code gives 21–33 % count error. This does not
   split the real-detection error into a detector and a tracker share: the two interact, and with the
   same real detections tracker choice alone moves the count error from 21.4 % (BoT-SORT A) to 32.8 %
   (OC-SORT A). The fragmentation of finding 4 needs imperfect detections; this check cannot say
   whether better gap handling would remove it (lost tracks are not output, so even a bridged gap
   loses count).

1. **Counts are biased low, and the bias grows with density.** The cell-count error is almost all
   bias in the occupied bins (MAE 0.90 vs bias −0.85 in [2, 4)), and every window of every tracker
   undercounts: by 21.4 % of the people per frame for BoT-SORT A over all windows, 15.8 % in MOT20-03 up
   to 26.6 % in MOT20-05. The perfect-detector check (finding 0) shows the trackers alone cause almost
   none of it when detections are perfect; with real detections the bias comes from missed people, the
   track gaps they cause and tracker choice (up to 11 percentage points), consistent with the Step 3
   recall and the FN growth with local density in Step 4. A systematic bias could in principle
   be corrected with a density-dependent factor, but fitting one would need data outside these four
   sequences; it was not done.
2. **Flow direction is measured well where the tracker sees people** (BoT-SORT A). Median angle errors
   are 4–8° in the readable G = 16 bins and 3–7° at G = 8. The median speed error (over covered cells)
   is 9–18 % of the median GT speed (over GT-moving cells) in the readable G = 16 bins: 0.034 of 0.37
   up to 0.044 of 0.25 body heights / s. The main loss is coverage at G = 16: 28 % of the GT-moving
   cells with less than one person on average get no predicted velocity, against 12–14 % in [1, 2)
   and [2, 4). Mean angle errors are about twice the medians (1.8–2.1 ×; speed 1.5–1.6 ×), so a
   minority of cells have large errors. The angle error grows with density.
3. **Second-order features are measurable only roughly, and only on the coarser grid.** At G = 8
   (bins from one person per cell up), curl, speed spread, entropy and the stationary share have errors
   of 28–64 % of their GT size, divergence 48–88 %; in the (0, 1) bin the stationary share error is as
   large as its GT value (0.95). At G = 16 divergence
   is about as large as its own error in cells with at least one person (MAE / GT mean 0.92–1.12),
   and direction
   entropy / counter-flow are defined in too few cells to read. Counter-flow is rare in MOT20 (GT mean
   0.03–0.04 share) and its error is of the same size, so this data cannot show whether it is measured
   well.
4. **Predicted births and deaths measure track fragmentation, not people entering or leaving.**
   At G = 16, births at the image border match GT (0.94–1.04 ×), but interior births are 4.5–5.4 × GT
   and interior deaths 3.7–4.3 ×, which points to tracks breaking inside the crowd and restarting; with
   GT boxes as detections the interior ratios fall to 0.97–0.98 ×, so the breaks need imperfect
   detections (misses, but also box noise and low scores). Fewer
   deaths at the border (0.56–0.70 ×) fit the same reading (a track ending before the person leaves),
   but E2 does not test it per track. Profile B (stricter track start)
   lowers the interior ratios for BoT-SORT and ByteTrack (5.3 → 4.5 births). Using f10 / f11 as entry /
   exit counts would need track stitching or the gap filling of Design §7.2, which Phase 1 does not do.
5. **The coarse tracker pattern matches E1, the fine ranking does not.** As in E1, OC-SORT A is clearly
   worst (32.8 % count error, coverage 0.67–0.78), profile B narrows its gap (25.8 %; E1 HOTA 50.76 →
   54.23), and profile B is slightly worse than A for BoT-SORT and ByteTrack (+1.4 percentage points of
   count error; E1 −0.3 HOTA). But E2 cannot separate BoT-SORT A from ByteTrack A (count error 21.4 vs
   21.5 %, cell bias within 0.01, coverage within 0.005), while E1 puts BoT-SORT ahead by 1.0 HOTA; and
   by count error ByteTrack A (21.5 %) ranks above BoT-SORT B (22.8 %), the reverse of E1 (54.80 vs
   55.44). Interior births also do not follow E1 (OC-SORT A 5.22 × vs BoT-SORT A 5.31 ×).
6. **τ = 0.1 body heights / s separates standing from walking people only partly.** It labels 46–91 %
   of GT static-person track-windows stationary (46 % in MOT20-01 with 102 track-windows, 69 % in
   MOT20-03) and 4–23 % of pedestrian ones; τ = 0.2 raises the first to 82–97 % but also labels 16–43 % of pedestrians
   stationary. MOT20 pedestrians include people standing in a queue, so class 1 is not a clean "moving"
   label. Angle errors fall with τ = 0.2 (e.g. 8.2° → 6.8° in [2, 4)) because fewer and faster cells
   count as moving; that is a selection effect, not a better measurement.

## Limitations
- Four MOT20 training sequences, one camera height per sequence; pooled numbers are dominated by
  MOT20-05, and density bins are confounded with sequence. There is no held-out set and no uncertainty
  estimate.
- Pixel units without a homography: densities, speeds (px/s) and divergence cannot be compared across
  sequences or with metric crowd-safety thresholds.
- Predicted tracks are not interpolated across gaps (ADR-006), so the count error includes track gaps
  as well as missed detections (with perfect detections the trackers add < 0.5 % count error; this
  does not bound their share under real detections); 5.9–7.7 % of predicted track-windows for BoT-SORT and ByteTrack
  (10.4–16.8 % for OC-SORT) are too short for a velocity, against 2.2–2.8 % for GT (G = 16,
  `crowd_state_summary.csv`).
- Bottom-row flow is biased toward zero vertical motion because MOT20 boxes are cut at the image edge
  (ADR-006).

## Verification
- Tests: 129 passed; 33 cover the encoder (synthetic fields with known divergence, curl, counter-flow,
  entropy and stationary share; edge cases; bad inputs) and 11 cover E2 (GT vs GT gives zero error and
  full coverage; dropping 20 % of boxes lowers counts by ~20 %; splitting tracks raises births; known
  angle and speed errors). Rules were also broken on purpose (15 encoder and 10 E2 mutations); every
  mutation fails at least one test.
- Two design reviews of ADR-006 before and after the revision, run as separate agents, with data
  checks on GT and BoT-SORT A.
- Two independent re-implementations from the ADR text alone, run as separate agents: one recomputed
  every cell feature, mask and global feature of the GT and BoT-SORT A crowd states (all 4 sequences,
  G = 16 and 8, all τ) and matched them to float32 precision; the other recomputed every E2 table for 14
  tag/tracker runs (max difference 3e-5) and the τ check from `gt.txt`. Their findings (a missing clamp
  on `max_density_change`, input validation, cosmetic table issues) were fixed in `ee94059`, and all runs
  were redone; the E2 numbers did not change. Later E2 commits only added the `gt_mean_abs` and
  `gt_speed_median` columns; every other value is identical.
- Provenance: every crowd-state input sha256 equals the file on disk; every E2 input names the clean
  crowd-state run that wrote it.

## Files

| File | Content |
|---|---|
| `e2_counts.csv` | f0 error per tag, detections (`yolo26m_ft1_v3_1280` or `gt_people`), tracker, sequence (+ COMBINED), GT cell bin: cells, MAE, bias, p50 / p90 / p95 |
| `e2_windows.csv` | total_count error per GT people-per-frame bin |
| `e2_flow.csv` | GT-moving cells, coverage, angle and speed errors, GT median speed |
| `e2_features.csv` | f4–f9: both-valid cells, mask agreement, MAE, GT mean \|value\| |
| `e2_births_deaths.csv` | births / deaths, GT vs predicted, border vs interior |
| `e2_tau_check.csv` | share of GT class 1 / class 7 track-windows labelled stationary per τ |
| `crowd_state_summary.csv` | per crowd-state run and sequence: windows, dropped frames, mask shares, births, deaths |
| `provenance.json` | perfect-detector tracking runs, crowd-state runs (commit, inputs with sha256) and E2 inputs with the run that wrote each |
