"""Prepare MOT20-01's official compressed preview + labels for visualization only.

This is NOT the benchmark's original image data. Labels are rescaled to the preview's
resolution. Never use the prepared preview for reported detector/tracker benchmark scores.
Downloads are explicit: this command reads local files and makes no network requests.
"""

from __future__ import annotations

import argparse
import configparser
import hashlib
import io
import json
import shutil
from pathlib import Path
from zipfile import ZipFile

import cv2
import pandas as pd


def prepare(video: Path, labels: Path, root: Path) -> Path:
    seq = root / "train" / "MOT20-01"
    if seq.exists():
        raise FileExistsError(seq)
    with ZipFile(labels) as archive:
        prefix = "MOT20Labels/train/MOT20-01/"
        ini = configparser.ConfigParser()
        ini.read_string(archive.read(prefix + "seqinfo.ini").decode())
        gt = pd.read_csv(io.BytesIO(archive.read(prefix + "gt/gt.txt")), header=None)
    s = ini["Sequence"]
    if s["name"] != "MOT20-01" or gt.shape[1] != 9:
        raise ValueError("expected MOT20-01 metadata and nine-column MOT annotations")
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise OSError(f"cannot read {video}")
        w, h = (int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if w <= 0 or h <= 0 or abs(fps - float(s["frameRate"])) > 0.01:
            raise ValueError("preview resolution/fps does not match annotation metadata")
        sx, sy = w / int(s["imWidth"]), h / int(s["imHeight"])
        if abs(sx - sy) > 0.001:
            raise ValueError("preview aspect ratio differs from annotation metadata")
        for col, factor in ((2, sx), (3, sy), (4, sx), (5, sy)):
            gt[col] = gt[col] * factor
        (seq / "img1").mkdir(parents=True)
        try:
            n = 0
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                n += 1
                if not cv2.imwrite(str(seq / "img1" / f"{n:06d}.jpg"), image):
                    raise OSError("cannot save preview frame")
            if n != int(s["seqLength"]):
                raise ValueError(f"preview has {n} decoded frames; expected {s['seqLength']}")
            s["imWidth"], s["imHeight"] = str(w), str(h)
            with (seq / "seqinfo.ini").open("w") as stream:
                ini.write(stream)
            (seq / "gt").mkdir()
            gt.to_csv(seq / "gt/gt.txt", index=False, header=False)

            def digest(path):
                h = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1 << 20), b""):
                        h.update(block)
                return h.hexdigest()

            (seq / "preview_source.json").write_text(
                json.dumps(
                    {
                        "purpose": "Visualization only; compressed preview, not benchmark input",
                        "video_url": "https://motchallenge.net/sequenceVideos/MOT20-01-raw.mp4",
                        "labels_url": "https://motchallenge.net/data/MOT20Labels.zip",
                        "attribution": "MOTChallenge / MOT20, Dendorfer et al. (2020)",
                        "license": "CC BY-NC-SA 3.0",
                        "license_url": "https://creativecommons.org/licenses/by-nc-sa/3.0/",
                        "video_sha256": digest(video),
                        "labels_sha256": digest(labels),
                        "scale_x": sx,
                        "scale_y": sy,
                        "decoded_frames": n,
                    },
                    indent=2,
                )
                + "\n"
            )
        except BaseException:
            shutil.rmtree(seq)
            raise
    finally:
        cap.release()
    return seq


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(prepare(args.video, args.labels, args.output))
