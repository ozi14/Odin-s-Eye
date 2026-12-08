"""Acceptance test: FN that a perfectly associating tracker must have on GT-as-detections.

Feeding scored GT boxes in as detections leaves only the trackers' own confirmation rules as a
source of misses. This replays those rules per GT identity (BoxMOT 26 source, ADR-004):

  ByteTrack / BoT-SORT  a new track is output from its 2nd matched frame (frame 1 is the exception);
                        a lost track can be re-found up to 32 frames after its last match
                        (removed at +31, still in the lost pool for one more update).
  OC-SORT               output needs hit_streak >= min_hits, or frame <= min_hits; hit_streak
                        starts at 0 for a new track and resets after any missed frame; re-found up
                        to 31 frames after its last match (time_since_update > max_age removes).

Measured FN should be close to (and may be slightly below, when another track's box covers a
birth-frame GT box) this count; a large excess means boxes or IDs are being lost elsewhere.

Usage: python scripts/tools/acceptance_structural_fn.py [out_csv]
"""

from __future__ import annotations

import sys

import pandas as pd

from odins_eye.eval.sanity import scored_gt
from odins_eye.io.mot import read_mot_gt
from odins_eye.utils.paths import PROJECT_ROOT

SEQS = ["MOT20-01", "MOT20-02", "MOT20-03", "MOT20-05"]
LOST = 30  # max_lost_frames (ByteTrack/BoT-SORT) = max_age (OC-SORT)
MIN_HITS = 3


def unemitted_byte(frames: list[int]) -> int:
    """ByteTrack/BoT-SORT: GT boxes of one identity that the tracker cannot output."""
    lost, last, born, confirmed = 0, None, None, False
    for f in frames:
        if last is None or f - last > LOST + 2:  # (re)birth
            born, confirmed = f, f == 1
            emitted = confirmed
        elif not confirmed:
            if f == born + 1:
                confirmed = emitted = True
            else:  # the unconfirmed track was removed at born + 1: new birth now
                born, emitted = f, False
        else:
            emitted = True
        lost += not emitted
        last = f
    return lost


def unemitted_ocsort(frames: list[int]) -> int:
    """OC-SORT: GT boxes of one identity that the tracker cannot output."""
    lost, last, hits = 0, None, 0
    for f in frames:
        if last is None or f - last > LOST + 1:
            hits = 0  # new track: the creating box is not a hit
        elif f - last == 1:
            hits += 1
        else:
            hits = 1  # reset after the gap, then this update
        lost += not (hits >= MIN_HITS or f <= MIN_HITS)
        last = f
    return lost


def main() -> pd.DataFrame:
    rows = []
    for seq in SEQS:
        gt = scored_gt(read_mot_gt(PROJECT_ROOT / "data/raw/MOT20/train" / seq))
        by_id = gt.sort_values("frame").groupby("track_id")["frame"].apply(list)
        rows.append(
            {
                "seq": seq,
                "gt_boxes": len(gt),
                "gt_ids": len(by_id),
                "FN_bytetrack_botsort": sum(unemitted_byte(v) for v in by_id),
                "FN_ocsort": sum(unemitted_ocsort(v) for v in by_id),
            }
        )
    df = pd.DataFrame(rows).set_index("seq")
    df.loc["COMBINED"] = df.sum()
    return df


if __name__ == "__main__":
    table = main()
    if len(sys.argv) > 1:
        table.to_csv(sys.argv[1])
    print(table.to_string())
