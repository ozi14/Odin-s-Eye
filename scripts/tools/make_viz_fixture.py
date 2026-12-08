"""Create a deterministic SYNTHETIC sequence and GT/predicted tracks for visualization QA.

No model is run. The prediction file deliberately drops ID 2 for frames 40..55 and changes
ID 3 to 30 from frame 60; these are injected examples, not measured tracker performance.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from odins_eye.eval.sanity import scored_gt
from odins_eye.io.mot import read_mot_gt
from odins_eye.io.schemas import TRACKS_SCHEMA, write_table


def make_fixture(root: Path) -> Path:
    seq = root / "train" / "SYNTHETIC-01"
    if seq.exists():
        raise FileExistsError(seq)
    (seq / "img1").mkdir(parents=True)
    (seq / "gt").mkdir()
    (seq / "seqinfo.ini").write_text(
        "[Sequence]\nname=SYNTHETIC-01\nimDir=img1\nframeRate=25\n"
        "seqLength=100\nimWidth=960\nimHeight=640\nimExt=.jpg\n"
    )
    labels = []
    for frame in range(1, 101):
        image = np.full((640, 960, 3), (35, 30, 25), np.uint8)
        cv2.putText(
            image,
            "SYNTHETIC TEST SCENE - no model inference",
            (40, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
        for ident in range(1, 13):
            x = 100 + (ident % 4) * 140 + (frame * (1 if ident <= 6 else -1))
            y = 180 + (ident // 4) * 100
            cv2.rectangle(image, (x, y), (x + 26, y + 65), (100, 130, 160), -1)
            cv2.circle(image, (x + 13, y - 7), 10, (140, 170, 200), -1)
            labels.append(f"{frame},{ident},{x},{y - 17},26,82,1,1,1\n")
        if not cv2.imwrite(str(seq / "img1" / f"{frame:06d}.jpg"), image):
            raise OSError("cannot write synthetic frame")
    (seq / "gt" / "gt.txt").write_text("".join(labels))
    (seq / "synthetic_source.json").write_text(
        json.dumps(
            {
                "purpose": "Synthetic visualization QA; no model inference",
                "missed_track": 2,
                "missing_frames_inclusive": [40, 55],
                "id_change": {"from": 3, "to": 30, "frame": 60},
            },
            indent=2,
        )
        + "\n"
    )
    tracks = scored_gt(read_mot_gt(seq))
    write_table(tracks, root / "synthetic_gt.parquet", TRACKS_SCHEMA)
    pred = tracks[~((tracks.track_id == 2) & tracks.frame.between(40, 55))].copy()
    pred.loc[(pred.track_id == 3) & (pred.frame >= 60), "track_id"] = 30
    pred["score"] = 0.9
    write_table(pred, root / "synthetic_predictions.parquet", TRACKS_SCHEMA)
    return seq


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(make_fixture(args.root))
