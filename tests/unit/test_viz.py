"""Known geometry, consecutive identity motion, and decoded output-video checks."""

from dataclasses import replace

import cv2
import numpy as np
import pandas as pd
import pytest

from odins_eye.io.schemas import TRACKS_SCHEMA, to_table
from odins_eye.viz.grid import motion_grid, occupancy
from odins_eye.viz.render import RenderConfig, density_overlay, render_sequence


def tracks(*observations):
    # frame, ID, left, top, right, bottom, anchor
    return to_table(
        pd.DataFrame(
            [
                dict(
                    video_id="TOY-01",
                    frame=f,
                    track_id=i,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    score=1.0,
                    anchor=a,
                )
                for f, i, x1, y1, x2, y2, a in observations
            ],
            columns=TRACKS_SCHEMA.names,
        ),
        TRACKS_SCHEMA,
    ).to_pandas()


def test_anchors_conserve_counts_and_exclude_outside_image():
    rows = tracks(
        (1, 1, 0, 0, 20, 40, "body"),  # bottom at y=40 -> row 1
        (1, 2, 0, 0, 20, 40, "head"),  # centre at y=20 -> row 0
        (1, 3, 60, 30, 80, 60, "body"),
        (1, 4, 190, 0, 210, 10, "body"),
    )  # completely outside, excluded
    got = occupancy(rows, 100, 80, 2, 2)
    np.testing.assert_array_equal(got, [[1, 0], [1, 1]])
    assert got.sum() == 3


def test_partly_visible_boxes_and_exact_bottom_boundary_stay_in_last_cell():
    rows = tracks((1, 1, 90, 60, 110, 90, "body"), (1, 2, 0, 70, 10, 80, "body"))
    np.testing.assert_array_equal(occupancy(rows, 100, 80, 2, 2), [[0, 0], [1, 1]])


def test_motion_uses_fps_and_current_cell_not_new_ids_or_gaps():
    before = tracks((1, 1, 0, 0, 10, 10, "body"), (1, 2, 10, 0, 20, 10, "body"))
    after = tracks((2, 1, 10, 0, 20, 10, "body"), (2, 3, 20, 0, 30, 10, "body"))
    velocity, coverage = motion_grid(after, before, 100, 80, 25, 2, 2)
    assert coverage.sum() == 1  # new ID 3 cannot inherit ID 2's movement
    np.testing.assert_allclose(velocity[0, 0], [250, 0])
    _, coverage = motion_grid(after.assign(frame=3), before, 100, 80, 25, 2, 2)
    assert coverage.sum() == 0  # no movement estimate across a missing observation
    _, coverage = motion_grid(after.assign(anchor="head"), before, 100, 80, 25, 2, 2)
    assert coverage.sum() == 0  # body/head anchors cannot be mixed into a velocity


def test_empty_grid_and_zero_heat_leave_frame_unchanged():
    empty = tracks()
    got = occupancy(empty, 32, 24)
    assert got.shape == (16, 16) and got.sum() == 0
    frame = np.full((24, 32, 3), 150, np.uint8)
    np.testing.assert_array_equal(density_overlay(frame, got, 8, 0.45), frame)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"density_max": 0},
        {"alpha": 2},
        {"mode": "bogus"},
        {"max_width": 0},
        {"arrow_seconds": 0},
        {"trail_seconds": -1},
        {"alpha": float("nan")},
    ],
)
def test_invalid_render_settings(kwargs):
    with pytest.raises(ValueError):
        RenderConfig(**kwargs)


def test_video_preserves_frame_range_fps_empty_frames_and_snapshots(toy_seq, tmp_path):
    # Frame 2 is empty. Frame 3 must not get flow/trails bridged over the gap.
    rows = tracks((1, 1, 1, 1, 10, 15, "body"), (3, 1, 3, 1, 12, 15, "body"))
    output = tmp_path / "video.avi"
    cfg = RenderConfig(codec="MJPG")
    summary = render_sequence(toy_seq, rows, output, cfg, snapshots=(3,), source="TEST")
    assert summary["frames"] == 3 and summary["fps"] == 25
    assert output.with_suffix(".json").is_file()
    assert output.with_name("video_frame_000003.jpg").is_file()
    metrics = pd.read_csv(output.with_suffix(".csv"))
    assert metrics["count"].tolist() == [1, 0, 1]
    assert metrics.motion_tracks.sum() == 0
    cap = cv2.VideoCapture(str(output))
    assert cap.get(cv2.CAP_PROP_FPS) == pytest.approx(25)
    n = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        assert image.shape == (24 + summary["banner_height"], 32, 3)
        n += 1
    cap.release()
    assert n == 3
    with pytest.raises(FileExistsError):
        render_sequence(toy_seq, rows, output, cfg)
    render_sequence(toy_seq, rows, tmp_path / "clip.avi", cfg, start=2, end=3)


def test_rejects_wrong_sequence_nonfinite_coords_and_detections_flow(toy_seq, tmp_path):
    rows = tracks((1, 1, 1, 1, 10, 15, "body"))
    cfg = RenderConfig(codec="MJPG")
    for bad in (rows.assign(video_id="WRONG"), rows.assign(x1=-np.inf), rows.assign(frame=99)):
        with pytest.raises(ValueError):
            render_sequence(toy_seq, bad, tmp_path / "bad.avi", cfg)
    with pytest.raises(ValueError, match="persistent track IDs"):
        render_sequence(
            toy_seq,
            rows.rename(columns={"track_id": "det_id"}),
            tmp_path / "bad.avi",
            replace(cfg, mode="flow"),
        )


def test_decode_failure_removes_partial_outputs(toy_seq, tmp_path):
    (toy_seq / "img1" / "000002.jpg").write_bytes(b"broken image")
    output = tmp_path / "broken.avi"
    with pytest.raises(OSError):
        render_sequence(toy_seq, tracks(), output, RenderConfig(codec="MJPG"), snapshots=(1,))
    assert not output.exists()
    assert not output.with_name("broken_frame_000001.jpg").exists()


def test_frame_local_detection_ids_do_not_create_motion(toy_seq, tmp_path):
    rows = tracks((1, 0, 1, 1, 10, 15, "body"), (2, 0, 10, 1, 20, 15, "body")).rename(
        columns={"track_id": "det_id"}
    )
    output = tmp_path / "detections.avi"
    summary = render_sequence(toy_seq, rows, output, RenderConfig(codec="MJPG"))
    assert not summary["identities"]
    assert pd.read_csv(output.with_suffix(".csv")).motion_tracks.sum() == 0


def test_hydra_config_and_cli_on_fixture(toy_seq, tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[2]
    with initialize_config_dir(config_dir=str(root / "configs"), version_base=None):
        cfg = compose(config_name="viz", overrides=["mode=density", "sequence=TOY-01"])
    assert cfg.render.grid_rows == 16 and cfg.source == "gt"
    existing_runs = set((root / "experiments").glob("*"))
    result = subprocess.run(
        [
            sys.executable,
            str(root / "scripts/30_visualize.py"),
            f"data.raw_dir={toy_seq.parent}",
            "data.split=.",
            "sequence=TOY-01",
            "end=2",
            "experiment.desc=test_cli",
            f"experiment.root={tmp_path / 'runs'}",
            f"hydra.run.dir={tmp_path / 'hydra'}",
        ],
        cwd=root,
        env=os.environ | {"PYTHONPATH": str(root / "src")},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert '"frames": 2' in result.stdout
    assert len(list((tmp_path / "runs").glob("*/demo.mp4"))) == 1
    assert set((root / "experiments").glob("*")) == existing_runs
