# ADR-005: One spatial convention for density: bottom-center anchor; crowd-state GT = all people

- Status: accepted · 2026-12-07 · owner: Taha
- Applies to: E1 grid tables (`src/odins_eye/eval/density.py`, `configs/e1.yaml`), Step 6 crowd state,
  Step 7 E2, visualisation (`src/odins_eye/viz/grid.py`)

## Context
E1 (PR #2) placed a person in the 16x16 grid by the box **center**; the visualisation (PR #4) by the
**bottom-center** (the feet). MOT20 boxes are 1.8–2.6 cells tall (median height 97–175 px vs cells of
55–67.5 px), so the two anchors put **79–97 % of scored GT boxes in a different grid row** (01 94.3 %,
02 97.0 %, 03 78.7 %, 05 92.3 %). E1, crowd state, E2 and the demo heatmap must describe the same cells.

MOT20 also labels standing people as distractors: class 7 (static person) has 2,574 / 11,128 / 22,310 /
90,843 boxes in 01/02/03/05, i.e. 7–14 % of the scored pedestrians. Classes 2, 8 and 12 do not occur in
MOT20 train; class 6 is a non-motorised vehicle, not a person.

## Decision
1. **Anchor: bottom-center everywhere** (A1): x = box center, y = box bottom, clipped to the image.
   This is the Design Report §7.2 M2 rule for body boxes; head tracks (`anchor = head` in `tracks-1.0`,
   not used in Phase 1) use the box center, as in `viz/grid.py`.
   E1 grid tables are regenerated with it (`density.anchor: bottom_center`; the function has no default,
   so every caller states its anchor). Crowd state, E2 and the visualisation use the same point.
2. **Crowd-state ground truth = all people** (G2): GT rows with class 1 (pedestrian) or class 7 (static
   person), regardless of `consider`; class 6 vehicles are excluded. Predicted tracks are used as they
   are, with no distractor filter, because the detector also finds standing people.
3. **Tracking evaluation is unchanged**: E1 stays the standard MOTChallenge protocol (TrackEval, scored
   pedestrians `consider=1`, class 1, predictions matched to distractors removed). Only the cell that a
   box is counted in changes.

## Consequences
- E1 overall and frame-density tables do not change; grid-density tables are regenerated.
- E1 (tracking) and E2 (crowd state) use different GT populations on purpose: E1 measures tracking with
  the benchmark's rule, E2 measures how well the crowd is described. E1 does not measure tracking quality
  on standing people, so E2 errors in cells with many standing people are not explained by E1 numbers.
- Viz GT mode currently draws scored pedestrians only; to show the crowd-state GT it must include class 7.
