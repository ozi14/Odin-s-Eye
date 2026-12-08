"""Verify rescaling and reject shortened previews instead of shifting GT alignment."""

import json
import runpy
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
import pytest

PREPARE = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "scripts/tools/prepare_mot20_preview.py")
)["prepare"]


@pytest.mark.parametrize("frames", [2, 3])
def test_preview_annotation_scaling_and_frame_count(tmp_path, frames):
    labels = tmp_path / "labels.zip"
    with ZipFile(labels, "w") as archive:
        prefix = "MOT20Labels/train/MOT20-01/"
        archive.writestr(
            prefix + "seqinfo.ini",
            "[Sequence]\nname=MOT20-01\nimDir=img1\nimExt=.jpg\n"
            "frameRate=25\nseqLength=3\nimWidth=64\nimHeight=48\n",
        )
        archive.writestr(prefix + "gt/gt.txt", "1,1,10,10,20,20,1,1,1\n")
    video = tmp_path / "preview.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (32, 24))
    assert writer.isOpened()
    for _ in range(frames):
        writer.write(np.zeros((24, 32, 3), np.uint8))
    writer.release()
    if frames == 2:
        with pytest.raises(ValueError, match="decoded frames"):
            PREPARE(video, labels, tmp_path / "data")
        assert not (tmp_path / "data/train/MOT20-01").exists()
    else:
        seq = PREPARE(video, labels, tmp_path / "data")
        row = pd.read_csv(seq / "gt/gt.txt", header=None).iloc[0]
        assert row.iloc[2:6].tolist() == [5, 5, 10, 10]
        provenance = json.loads((seq / "preview_source.json").read_text())
        assert provenance["scale_x"] == 0.5 and provenance["decoded_frames"] == 3
        assert len(list((seq / "img1").glob("*.jpg"))) == 3
