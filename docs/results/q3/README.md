# Q3 results: where and why do tracking and measurement fail?

> Q3: *Where and why do tracking and measurement fail?* Steps 3–7 already show *where* (low visibility,
> dense cells, fragmented tracks). This step explains *why*: it traces every missed GT box (FN) and every ID
> switch (IDSW) of the six Step 4 runs back to a cause, and shows one example of each switch type.
> Script: [`scripts/tools/q3_failure_analysis.py`](../../../scripts/tools/q3_failure_analysis.py), run at commit
> `d44a153` (clean; `provenance.json` lists the sha256 of every input).

## What was run

```bash
python scripts/tools/q3_failure_analysis.py docs/results/q3
```

| | |
|---|---|
| Inputs | Step 3 detections (`yolo26m_ft1_v3_1280`), the 6 Step 4 tracking runs (BoT-SORT, ByteTrack, OC-SORT × profiles A, B), MOT20 GT |
| Matching | TrackEval's MOT20 preprocessing (predictions on distractors removed) and CLEAR matching (IoU ≥ 0.5, Hungarian, previous-frame continuity bonus), redone per frame |
| Check | the script stops unless FN, FP and IDSW equal the official E1 values (`docs/results/step4/e1_overall.csv`) for all 6 runs, and the detection matching gives the Step 3 recall for all 4 sequences; both hold exactly |
| Density / visibility | E1 grid: 16×16 cells, bottom-center anchor, scored GT people per cell; MOT20 visibility in four bins |
| Compute | Mac M4 Max CPU, about 75 s |

**FN cause.** A GT box the tracker missed is labelled by what the detector did with it (Step 3 matching):
*detector miss* (no detection with IoU ≥ 0.5), *detected, low score* (matched detection with score 0.1–0.6,
below the profile-A track-start / first-pass threshold) or *detected, high score* (score ≥ 0.6 and still no
matching track box, e.g. a track not yet confirmed or a box that drifted off).

**IDSW type.** At a switch the person (GT id) moves from track *a* to track *b*. *New track*: *b* was born
after the last frame in which *a* had the person, so the track was lost and restarted (fragmentation).
*Existing track*: *b* already existed and took the person over; "from another person" means *b* was matched
to another GT person in the previous frame (an identity transfer between two people).

## Results

### Why people are missed (FN), COMBINED over the 4 sequences

| Tracker | Profile | FN (% of GT boxes) | Detector miss | Detected, score 0.1–0.6 | Detected, score ≥ 0.6 |
|---|---|---|---|---|---|
| BoT-SORT | A | 274,262 (24.2 %) | **66.6 %** of FN | 29.5 % | 3.9 % |
| ByteTrack | A | 276,560 (24.4 %) | 65.9 % | 29.6 % | 4.4 % |
| OC-SORT | A | 408,043 (36.0 %) | 45.6 % | **41.0 %** | **13.4 %** |
| BoT-SORT | B | 287,585 (25.3 %) | 63.5 % | 30.5 % | 6.0 % |
| ByteTrack | B | 289,288 (25.5 %) | 63.2 % | 30.6 % | 6.3 % |
| OC-SORT | B | 327,285 (28.8 %) | 56.5 % | 36.8 % | 6.7 % |

![FN causes by density and visibility](q3_fn_breakdown.png)

BoT-SORT A, share of GT boxes missed, by cause:

| Bin | GT boxes | Missed | Detector miss | Detected, 0.1–0.6 | Detected, ≥ 0.6 |
|---|---|---|---|---|---|
| 1 person in cell | 454,752 | 15.7 % | 10.8 % | 4.4 % | 0.5 % |
| 2–3 | 586,999 | 27.3 % | 17.8 % | 8.3 % | 1.2 % |
| 4–7 | 92,439 | 46.2 % | 31.5 % | 13.0 % | 1.7 % |
| 8+ ⚠️ | 424 | 46.7 % | 23.6 % | 20.3 % | 2.8 % |
| visibility 0–25 % | 222,377 | 58.0 % | 42.5 % | 13.7 % | 1.8 % |
| 25–50 % | 294,582 | 27.1 % | 16.4 % | 9.6 % | 1.0 % |
| 50–75 % | 255,113 | 12.3 % | 7.4 % | 4.3 % | 0.7 % |
| 75–100 % | 362,542 | 9.4 % | 5.7 % | 3.1 % | 0.6 % |

⚠️ 8+ holds 424 boxes and is not read (as in E1).

### Why identities break (IDSW)

| Tracker | Profile | IDSW | New track (fragmentation) | Existing track | … of which from another person | Median gap before a new track |
|---|---|---|---|---|---|---|
| BoT-SORT | A | 2,295 | 1,231 (53.6 %) | 1,064 (46.4 %) | 469 (20.4 % of IDSW) | 44 frames |
| ByteTrack | A | 2,377 | 1,261 (53.1 %) | 1,116 (46.9 %) | 492 (20.7 %) | 43 |
| OC-SORT | A | 2,165 | 1,252 (57.8 %) | 913 (42.2 %) | 116 (5.4 %) | 56 |
| BoT-SORT | B | 2,073 | 1,062 (51.2 %) | 1,011 (48.8 %) | 474 (22.9 %) | 47 |
| ByteTrack | B | 2,153 | 1,090 (50.6 %) | 1,063 (49.4 %) | 502 (23.3 %) | 45.5 |
| OC-SORT | B | 2,455 | 1,208 (49.2 %) | 1,247 (50.8 %) | 196 (8.0 %) | 45 |

ID switches per 1,000 GT boxes, BoT-SORT A: by people in the cell 1.35 (1) / 2.36 (2–3) / 3.19 (4–7);
by visibility 3.76 (0–25 %) / 2.84 (25–50 %) / 1.50 (50–75 %) / 0.67 (75–100 %). All runs:
`q3_idsw_context.csv`.

### Examples (BoT-SORT A)

![Identity swap example](q3_example_idswap.jpg)

Identity swap: two people overlap; track #2032, which was on the neighbour in the frame before, takes over
the person, and the person's own track (#7) loses them. Selection rule (fixed in the script): an existing-track switch with
no gap, from another person, in a 2–3 or 4–7 cell, visibility ≥ 0.4, nearest the middle of the event list and
away from the image border.

![Fragmentation example](q3_example_fragmentation.jpg)

Fragmentation: inside a group (2–3 people in the cell) the track loses the person for 22 frames, and a new
track starts on the same person. Selection rule: a new-track switch after an 8–25-frame gap, same filters.

The densest-frame example of detector misses is in Step 3: [`frame_MOT20-05_1819.jpg`](../step3/frame_MOT20-05_1819.jpg).

## Findings

1. **Most missed people are never detected.** For BoT-SORT and ByteTrack two thirds of the FN (63–67 %) have no
   detection at IoU ≥ 0.5, and the share of GT boxes missed this way is the same for every tracker (16.1–16.4 %),
   so it is a detector limit that no tracker setting can recover. It grows with occlusion (42.5 % of boxes under
   25 % visible vs 5.7 % of fully visible ones) and with local density (10.8 % → 31.5 % from 1 to 4–7 people per
   cell).
2. **The next largest cause is low-confidence detections (29–41 % of FN).** The detector finds the person,
   but with a score of 0.1–0.6, which in profile A can neither start a track nor enter the first association
   pass. Trackers with a second low-score pass (BoT-SORT, ByteTrack) still lose 7.1–7.2 % of all GT boxes
   this way; OC-SORT A, which ignores these boxes completely, loses 14.7 %, which is most of its gap to the
   other two. Profile B (OC-SORT threshold 0.4) cuts it to 10.6 %.
3. **The tracker itself loses few well-detected people.** Only 3.9–4.4 % of the FN of BoT-SORT A and
   ByteTrack A (0.9–1.1 % of GT boxes) had a detection with score ≥ 0.6. OC-SORT A loses more (13.4 % of FN,
   4.8 % of GT boxes), consistent with its tracks being born and kept only from > 0.6 boxes.
4. **About half of the ID switches are fragmentation, not swaps.** For every run 49–58 % of switches go to a
   track born after the old one lost the person, typically after a gap of 43–56 frames (about 2 s), longer than
   the 30-frame lost-track lifetime. This fits the predicted births/deaths of 4–5× GT inside the crowd
   (E2). Interpolating gaps inside one track would not join them, because the old track is already deleted;
   that needs re-identification or a longer track memory.
5. **True identity transfers between people are a minority and come from occlusion.** 20–23 % of switches for
   BoT-SORT and ByteTrack (5–8 % for OC-SORT) are a track jumping from one GT person to another in consecutive
   frames, as in the overlap example. Switches are 5.6× more frequent per box for people under 25 % visible than
   for fully visible ones, and 2.4× more frequent at 4–7 than at 1 person per cell. OC-SORT makes far fewer of these
   transfers (116 vs 469 in profile A) but loses more people (finding 3).

**Answer to Q3.** Tracking fails mainly where people are occluded in dense cells. Two thirds of the misses are
detector misses that no tracker can recover, about a third are low-confidence detections that the trackers'
thresholds throw away, and only a few percent are lost by the tracker itself. Identity breaks are about half
fragmentation (a track lost for ~2 s and restarted) and half swaps, a fifth of them direct transfers between
overlapping people. The crowd-state errors of E2 follow from these: undercounting from the misses, and false
births/deaths from the fragmentation.

## Limitations
- The FN cause uses the Step 3 detection matching (IoU ≥ 0.5, one detection per GT box), not the tracker's own
  association; "detected" means a detection overlapped the box, not that the tracker received it unchanged.
- The IDSW types follow TrackEval's CLEAR definition (a switch is counted against the last track that had the
  person, even after a gap). "Existing track" includes tracks that were on an unscored person or on no one in the
  previous frame.
- Counts are descriptive, pooled over four sequences (MOT20-05 dominates) and not controlled for person size;
  the examples are single cases chosen by a fixed rule, not a representative sample.

## Files

| File | Content |
|---|---|
| `q3_fn_breakdown.csv` | per run and bin (density, visibility, all): GT boxes, tracked, detector miss, detected low / high score |
| `q3_idsw_breakdown.csv` | per run: IDSW by type, from another person, median gap, share of zero-gap existing-track switches |
| `q3_idsw_context.csv` | per run and bin: GT boxes, IDSW, IDSW per 1,000 GT boxes |
| `q3_fn_breakdown.png` | BoT-SORT A FN causes by density and visibility |
| `q3_example_idswap.jpg`, `q3_example_fragmentation.jpg` | example frames |
| `provenance.json` | commit, clean flag, input sha256, checks, the chosen example events |
