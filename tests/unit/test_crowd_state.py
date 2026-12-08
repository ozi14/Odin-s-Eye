"""Known-answer tests for the crowd-state encoder (ADR-006)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from odins_eye.crowd_state.encoder import (
    FEATURES,
    GLOBAL_FEATURES,
    CrowdStateConfig,
    encode_sequence,
    track_windows,
    window_length,
)
from odins_eye.io.seqinfo import SeqInfo

CFG16 = CrowdStateConfig(
    grid=16, window_s=1.0, min_velocity_frames=10, stationary_heights_per_s=0.1
)
CFG4 = CrowdStateConfig(grid=4, window_s=1.0, min_velocity_frames=10, stationary_heights_per_s=0.1)


def _info(size: int, length: int, fps: float = 25.0) -> SeqInfo:
    return SeqInfo("toy", Path("."), fps, length, im_width=size, im_height=size)


def _tracks(rows, anchor: str = "body", height: float = 8.0) -> pd.DataFrame:
    """rows: (frame, track_id, x, y) with (x, y) the anchor point (feet for body boxes)."""
    df = pd.DataFrame(rows, columns=["frame", "track_id", "x", "y"])
    half = height / 4
    if anchor == "body":
        y1, y2 = df.y - height, df.y
    else:
        y1, y2 = df.y - height / 2, df.y + height / 2
    return pd.DataFrame(
        {
            "video_id": "toy",
            "frame": df.frame.astype("int32"),
            "track_id": df.track_id.astype("int32"),
            "x1": df.x - half,
            "y1": y1,
            "x2": df.x + half,
            "y2": y2,
            "score": 1.0,
            "anchor": anchor,
        }
    )


def _field_tracks(velocity, size=160, grid=16, frames=25):
    """One person per cell, starting at the cell centre and moving with velocity(p) px/s."""
    cell = size / grid
    rows, tid = [], 0
    for r in range(grid):
        for c in range(grid):
            p0 = np.array([(c + 0.5) * cell, (r + 0.5) * cell])
            v = np.asarray(velocity(p0), dtype=float)
            tid += 1
            for f in range(1, frames + 1):
                x, y = p0 + v * (f - 1) / 25.0
                rows.append((f, tid, x, y))
    return _tracks(rows)


def _cell(cells: pd.DataFrame, window: int, row: int, col: int, grid: int = 16) -> pd.Series:
    sel = cells[(cells.window_id == window) & (cells.cell_id == row * grid + col)]
    assert len(sel) == 1
    return sel.iloc[0]


def test_window_length_rounds_half_up_and_uses_the_frame_rate():
    assert window_length(1.0, 25.0) == 25
    assert window_length(1.0, 30.0) == 30
    assert window_length(0.5, 25.0) == 13  # 12.5 -> 13, not banker's 12


def test_output_is_dense_and_has_the_adr_columns():
    cells, glob, meta = encode_sequence(_tracks([(1, 1, 5, 5)]), _info(160, 60), CFG16, "gt")
    assert len(cells) == 2 * 256  # 60 frames -> 2 full windows, every cell
    assert cells.cell_id.tolist()[:3] == [0, 1, 2]
    for col in [
        "video_id", "source", "config_hash", "window_id", "frame_start", "frame_end",
        "t_start_s", "t_end_s", "cell_id", "row", "col", "occupied", "flow_valid",
        "speed_valid", "dir_valid", "deriv_valid", "n_tracks", "n_velocity", "n_moving",
        "h_median", *FEATURES,
    ]:  # fmt: skip
        assert col in cells.columns, col
    assert len(FEATURES) == 12 and len(GLOBAL_FEATURES) == 8
    assert list(glob.window_id) == [0, 1]
    assert (glob.frame_start.tolist(), glob.frame_end.tolist()) == ([1, 26], [25, 50])
    assert meta["window_frames"] == 25 and meta["dropped_frames"] == 10
    assert np.isfinite(cells[FEATURES].to_numpy()).all()


def test_count_is_the_window_mean_of_anchors_per_frame():
    rows = [(f, 1, 5, 5) for f in range(1, 26)] + [(f, 2, 6, 6) for f in range(1, 11)]
    cells, glob, _ = encode_sequence(_tracks(rows), _info(160, 25), CFG16, "gt")
    c = _cell(cells, 0, 0, 0)
    assert c.f0_count == pytest.approx(1.4)  # 25 + 10 anchors over 25 frames
    assert c.f1_density == pytest.approx(1.4 / (10 * 10 / 10_000))
    assert c.occupied and c.n_tracks == 2
    assert c.n_velocity == 2  # both tracks have >= 10 frames
    assert glob.loc[0, "total_count"] == pytest.approx(1.4)
    assert cells.loc[cells.cell_id != 0, "f0_count"].eq(0).all()


def test_tracks_shorter_than_min_velocity_frames_only_count():
    rows = [(f, 1, 5 + f, 5) for f in range(1, 10)]  # 9 frames
    cells, _, _ = encode_sequence(_tracks(rows), _info(160, 25), CFG16, "gt")
    occupied = cells[cells.occupied]
    assert occupied.n_tracks.sum() == 1 and occupied.n_velocity.sum() == 0
    assert not occupied.flow_valid.any()
    assert occupied[["f2_vx", "f3_vy"]].eq(0).all().all()


def test_velocity_is_the_least_squares_slope_and_handles_gaps():
    # x moves 50 px/s (2 px per frame at 25 fps) with a gap of frames 6..19; y moves -25 px/s
    frames = [*range(1, 6), *range(20, 26)]
    rows = [(f, 1, 20 + 2 * (f - 1), 100 - (f - 1)) for f in frames]
    tw = track_windows(_tracks(rows), _info(320, 25), CFG4)
    assert len(tw) == 1
    assert tw.loc[0, "n"] == 11
    assert tw.loc[0, "vx"] == pytest.approx(50.0)
    assert tw.loc[0, "vy"] == pytest.approx(-25.0)


def test_home_cell_is_the_modal_cell_with_ties_to_the_latest_frame():
    # 4x4 grid on 320 px (80 px cells). Frames 1-13 in cell (0, 0), 14-25 in cell (0, 1).
    rows = [(f, 1, 70 if f <= 13 else 90, 40) for f in range(1, 26)]
    tw = track_windows(_tracks(rows), _info(320, 25), CFG4)
    assert tw.loc[0, "home_cell"] == 0
    # tie: 12 frames each, the latest frame is in cell 1
    rows = [(f, 1, 70 if f <= 12 else 90, 40) for f in range(1, 25)]
    tw = track_windows(_tracks(rows), _info(320, 25), CFG4)
    assert tw.loc[0, "home_cell"] == 1


def test_home_cell_is_never_a_cell_the_track_did_not_visit():
    # 12 frames in cell (1, 0) and 13 in cell (0, 1): the mean point (75.6, 74.4) lies in
    # cell (0, 0), which the track never visits. The modal cell is (0, 1).
    rows = [(f, 1, 60, 90) for f in range(1, 13)] + [(f, 1, 90, 60) for f in range(13, 26)]
    cells, _, _ = encode_sequence(_tracks(rows), _info(320, 25), CFG4, "gt")
    assert cells.loc[cells.flow_valid, "cell_id"].tolist() == [1]
    assert (cells.loc[cells.flow_valid, "f0_count"] > 0).all()
    assert _cell(cells, 0, 0, 0, grid=4).f0_count == 0


def test_translation_has_zero_divergence_and_curl():
    cells, _, _ = encode_sequence(_field_tracks(lambda p: (3.0, 1.0)), _info(160, 25), CFG16, "gt")
    assert cells.deriv_valid.all()
    assert cells.f5_divergence.abs().max() == pytest.approx(0, abs=1e-6)
    assert cells.f6_curl.abs().max() == pytest.approx(0, abs=1e-6)
    assert cells.f2_vx.to_numpy() == pytest.approx(3.0)
    assert cells.f3_vy.to_numpy() == pytest.approx(1.0)


def test_expansion_has_divergence_2k_including_one_sided_edges():
    k = 0.05
    centre = np.array([80.0, 80.0])
    cells, _, _ = encode_sequence(
        _field_tracks(lambda p: k * (p - centre)), _info(160, 25), CFG16, "gt"
    )
    assert cells.deriv_valid.all()
    assert cells.f5_divergence.to_numpy() == pytest.approx(2 * k, rel=1e-4)
    assert cells.f6_curl.abs().max() == pytest.approx(0, abs=1e-6)


def test_clockwise_rotation_on_screen_has_positive_curl():
    w = 0.05  # x right, y down: v = w (-(y - y0), x - x0) turns clockwise on screen
    c0 = np.array([80.0, 80.0])
    cells, _, _ = encode_sequence(
        _field_tracks(lambda p: (-w * (p[1] - c0[1]), w * (p[0] - c0[0]))),
        _info(160, 25),
        CFG16,
        "gt",
    )
    assert cells.f6_curl.to_numpy() == pytest.approx(2 * w, rel=1e-4)
    assert cells.f5_divergence.abs().max() == pytest.approx(0, abs=1e-6)


def test_derivatives_skip_cells_without_flow():
    # Two moving people in adjacent cells (0,0) and (0,1); everything else is empty.
    rows = [(f, 1, 5 + 0.04 * f, 5) for f in range(1, 26)] + [
        (f, 2, 15 + 0.12 * f, 5) for f in range(1, 26)
    ]
    cells, _, _ = encode_sequence(_tracks(rows), _info(160, 25), CFG16, "gt")
    assert cells.loc[~cells.flow_valid, ["f5_divergence", "f6_curl"]].eq(0).all().all()
    # x has a one-sided neighbour, y has none (rows above/below are empty or off-grid) -> undefined
    assert not cells.deriv_valid.any()
    assert cells.f5_divergence.eq(0).all()


def test_counter_flow_entropy_and_stationary_share():
    # 4x4 grid, 80 px cells, cell (1, 1) spans 80..160. Three walk right, one walks left (20 px/s).
    rows = []
    for tid, (x0, vx) in enumerate([(100, 20), (105, 20), (110, 20), (140, -20)], start=1):
        rows += [(f, tid, x0 + vx * (f - 1) / 25, 120) for f in range(1, 26)]
    cells, glob, _ = encode_sequence(_tracks(rows), _info(320, 25), CFG4, "gt")
    c = _cell(cells, 0, 1, 1, grid=4)
    assert c.n_moving == 4 and c.dir_valid
    assert c.f8_counter_flow == pytest.approx(0.25)
    assert c.f7_direction_entropy == pytest.approx(-(0.75 * np.log2(0.75) + 0.25 * np.log2(0.25)))
    assert c.f9_stationary == 0
    assert c.f2_vx == pytest.approx(10.0)  # (20 + 20 + 20 - 20) / 4
    assert c.f4_speed_std == pytest.approx(0.0)
    assert glob.loc[0, "max_counter_flow"] == pytest.approx(0.25)


def test_standing_people_are_stationary_and_have_no_direction():
    rows = [(f, tid, 100 + 10 * tid, 120) for tid in (1, 2, 3) for f in range(1, 26)]
    cells, _, _ = encode_sequence(_tracks(rows), _info(320, 25), CFG4, "gt")
    c = _cell(cells, 0, 1, 1, grid=4)
    assert c.n_velocity == 3 and c.n_moving == 0
    assert c.f9_stationary == 1 and not c.dir_valid
    assert c.f7_direction_entropy == 0 and c.f8_counter_flow == 0


def test_stationary_threshold_scales_with_body_height():
    # 1 px/s drift: moving for an 8 px person (threshold 0.8 px/s), stationary for a 20 px one
    # (threshold 2 px/s).
    small = _tracks([(f, 1, 100 + (f - 1) / 25, 120) for f in range(1, 26)], height=8)
    big = _tracks([(f, 2, 100 + (f - 1) / 25, 120) for f in range(1, 26)], height=20)
    tw = track_windows(pd.concat([small, big]), _info(320, 25), CFG4)
    assert tw.set_index("track_id").moving.to_dict() == {1: True, 2: False}


def test_heading_bins_follow_the_screen_convention():
    # Three people walking down the screen (+y) -> all in the 90 degree bin -> entropy 0.
    rows = [
        (f, tid, 100 + 10 * tid, 90 + 20 * (f - 1) / 25) for tid in (1, 2, 3) for f in range(1, 26)
    ]
    tw = track_windows(_tracks(rows), _info(320, 25), CFG4)
    assert tw.heading_deg.to_numpy() == pytest.approx(90.0)
    assert (tw.heading_bin == 2).all()


def test_births_and_deaths_skip_sequence_edges_and_dropped_frames():
    rows = [(f, 1, 5, 5) for f in range(1, 61)]  # whole sequence: no birth, no death
    rows += [(f, 2, 25, 5) for f in range(30, 41)]  # born in window 1 at cell (0, 2), dies there
    rows += [(f, 3, 45, 5) for f in range(55, 61)]  # born in a dropped frame
    cells, _, meta = encode_sequence(_tracks(rows), _info(160, 60), CFG16, "gt")
    born = cells[cells.f10_births > 0]
    assert born[["window_id", "cell_id"]].values.tolist() == [[1, 2]]
    assert born.f10_births.iloc[0] == pytest.approx(1.0)  # 1 track per 1 s window
    died = cells[cells.f11_deaths > 0]
    assert died[["window_id", "cell_id"]].values.tolist() == [[1, 2]]
    assert meta["births_in_dropped_frames"] == 1 and meta["deaths_in_dropped_frames"] == 0


def test_velocity_uses_the_unclipped_anchor_beyond_the_image_edge():
    # Feet move from y = H + 1 down by 25 px/s: the cell is the last row, the velocity
    # stays 25 px/s.
    rows = [(f, 1, 100, 321 + (f - 1)) for f in range(1, 26)]
    tw = track_windows(_tracks(rows), _info(320, 25), CFG4)
    assert tw.loc[0, "home_cell"] == 3 * 4 + 1
    assert tw.loc[0, "vy"] == pytest.approx(25.0)


def test_head_anchor_uses_the_box_centre_and_mixed_anchors_are_rejected():
    # box y 74..82: the centre (y = 78) is in row 0, the bottom (y = 82) would be in row 1
    head = _tracks([(f, 1, 100, 78) for f in range(1, 26)], anchor="head", height=8)
    tw = track_windows(head, _info(320, 25), CFG4)
    assert tw.loc[0, "home_cell"] == 0 * 4 + 1
    body = _tracks([(f, 2, 100, 120) for f in range(1, 26)])
    with pytest.raises(ValueError, match="anchor"):
        track_windows(pd.concat([head, body]), _info(320, 25), CFG4)


def test_global_features_and_first_window_changes_are_nan():
    rows = [(f, 1, 5, 5) for f in range(1, 51)] + [(f, 2, 25, 5) for f in range(26, 51)]
    _, glob, _ = encode_sequence(_tracks(rows), _info(160, 50), CFG16, "gt")
    assert glob.total_count.tolist() == pytest.approx([1.0, 2.0])
    assert np.isnan(glob.loc[0, "count_change"]) and np.isnan(glob.loc[0, "max_density_change"])
    assert glob.loc[1, "count_change"] == pytest.approx(1.0)
    assert glob.loc[1, "max_density_change"] == pytest.approx(1.0 / 0.01)  # one cell gains 1 person
    assert glob.loc[1, "mean_density"] == pytest.approx(
        100.0
    )  # both occupied cells hold 1 per 100 px^2


def test_config_hash_and_source_are_on_every_row():
    cells, glob, meta = encode_sequence(
        _tracks([(1, 1, 5, 5)]), _info(160, 25), CFG16, "tracks:x/y"
    )
    assert cells.source.eq("tracks:x/y").all() and glob.source.eq("tracks:x/y").all()
    assert cells.config_hash.nunique() == 1 and len(cells.config_hash.iloc[0]) == 12
    other = CrowdStateConfig(
        grid=16, window_s=1.0, min_velocity_frames=10, stationary_heights_per_s=0.2
    )
    assert (
        encode_sequence(_tracks([(1, 1, 5, 5)]), _info(160, 25), other, "gt")[0].config_hash.iloc[0]
        != (cells.config_hash.iloc[0])
    )
    assert meta["config_hash"] == cells.config_hash.iloc[0]


def test_counter_flow_reference_ignores_stationary_tracks():
    # Cell (1, 1): 3 walk right and 1 walks left at 1 px/s (moving: threshold 0.8 px/s for h = 8);
    # 10 people drift left at 0.7 px/s (stationary). With the moving tracks only, the mean
    # points right, so only the left walker is counter-flow (0.25); including the drifters
    # would flip it to 0.75.
    rows = []
    walkers = [(100, 1.0), (110, 1.0), (120, 1.0), (130, -1.0)]
    drifters = [(90 + 5 * i, -0.7) for i in range(10)]
    for tid, (x0, vx) in enumerate(walkers + drifters, start=1):
        rows += [(f, tid, x0 + vx * (f - 1) / 25, 120) for f in range(1, 26)]
    cells, _, _ = encode_sequence(_tracks(rows), _info(320, 25), CFG4, "gt")
    c = _cell(cells, 0, 1, 1, grid=4)
    assert (c.n_velocity, c.n_moving) == (14, 4)
    assert c.f8_counter_flow == pytest.approx(0.25)
    assert c.f9_stationary == pytest.approx(10 / 14)


def test_direction_features_need_three_moving_tracks():
    rows = [(f, 1, 100 + 20 * (f - 1) / 25, 120) for f in range(1, 26)]
    rows += [(f, 2, 140 - 20 * (f - 1) / 25, 120) for f in range(1, 26)]
    cells, glob, _ = encode_sequence(_tracks(rows), _info(320, 25), CFG4, "gt")
    c = _cell(cells, 0, 1, 1, grid=4)
    assert c.n_moving == 2 and not c.dir_valid
    assert c.f7_direction_entropy == 0 and c.f8_counter_flow == 0
    assert np.isnan(glob.loc[0, "max_counter_flow"])  # no dir_valid cell: undefined, not 0


@pytest.mark.parametrize(("angle", "expected_bin"), [(30.0, 1), (350.0, 0), (200.0, 4), (247.0, 5)])
def test_heading_bins_are_centred_on_multiples_of_45_degrees(angle, expected_bin):
    v = 20 * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    rows = [(f, 1, 160 + v[0] * (f - 1) / 25, 160 + v[1] * (f - 1) / 25) for f in range(1, 26)]
    tw = track_windows(_tracks(rows), _info(320, 25), CFG4)
    assert tw.loc[0, "heading_deg"] == pytest.approx(angle)
    assert tw.loc[0, "heading_bin"] == expected_bin


def test_crowd_state_files_round_trip_with_their_metadata(tmp_path):
    from odins_eye.crowd_state.io import read_crowd_state, write_crowd_state
    from odins_eye.io.schemas import SchemaError

    rows = [(f, 1, 100 + (f - 1), 120) for f in range(1, 51)]
    cells, glob, meta = encode_sequence(_tracks(rows), _info(320, 50), CFG4, "gt")
    cell_path, glob_path = write_crowd_state(cells, glob, meta, tmp_path, "toy")
    back, back_meta = read_crowd_state(cell_path)
    pd.testing.assert_frame_equal(back, cells[back.columns], check_dtype=False)
    assert back_meta["config_hash"] == meta["config_hash"] and back_meta["window_frames"] == 25
    gback, _ = read_crowd_state(glob_path, kind="global")
    assert np.isnan(gback.loc[0, "count_change"]) and gback.loc[1, "count_change"] == 0
    with pytest.raises(SchemaError, match="format"):
        read_crowd_state(glob_path)  # a global file is not a cell file


def test_global_undefined_values_are_nan_and_density_change_is_the_largest_rise():
    # Window 0: person 1 in cell 0 (velocity) and a 5-frame person in cell 4 (no velocity).
    # Window 1: cell 0 and cell 4 empty out (-100, -20 per 10^4 px^2), cell 2 gains a person (+100).
    rows = [(f, 1, 5, 5) for f in range(1, 26)] + [(f, 2, 25, 5) for f in range(26, 51)]
    rows += [(f, 3, 45, 5) for f in range(1, 6)]
    _, glob, meta = encode_sequence(_tracks(rows), _info(160, 50), CFG16, "gt")
    assert glob.loc[1, "max_density_change"] == pytest.approx(100.0)
    assert meta["track_windows"] == 3 and meta["track_windows_with_velocity"] == 2
    # Window 1 holds one frame of one person: no rise anywhere (0), no velocity, no direction.
    rows = [(f, 1, 5, 5) for f in range(1, 26)] + [(26, 2, 5, 5)]
    _, glob, _ = encode_sequence(_tracks(rows), _info(160, 50), CFG16, "gt")
    assert glob.loc[1, "max_density_change"] == pytest.approx(0.0)
    assert np.isnan(glob.loc[1, "vx"]) and np.isnan(glob.loc[1, "vy"])
    assert np.isnan(glob.loc[1, "max_counter_flow"])


def test_density_change_is_zero_when_no_cell_rises():
    # G = 1: the only cell goes from 2 people to 1, so nothing rises
    cfg = CrowdStateConfig(
        grid=1, window_s=1.0, min_velocity_frames=10, stationary_heights_per_s=0.1
    )
    rows = [(f, 1, 50, 50) for f in range(1, 51)] + [(f, 2, 60, 50) for f in range(1, 26)]
    _, glob, _ = encode_sequence(_tracks(rows), _info(160, 50), cfg, "gt")
    assert glob.loc[1, "max_density_change"] == 0.0


def test_a_sequence_without_tracks_gives_an_empty_crowd():
    empty = _tracks([(1, 1, 5, 5)]).iloc[:0]
    cells, glob, meta = encode_sequence(empty, _info(160, 50), CFG16, "gt")
    assert len(cells) == 2 * 256 and not cells.occupied.any()
    assert (cells[FEATURES] == 0).all().all()
    assert glob.total_count.tolist() == [0.0, 0.0] and meta["track_windows"] == 0


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda df: df.assign(anchor="foot"), "anchor"),
        (lambda df: df.assign(x1=np.where(df.frame == 3, np.nan, df.x1)), "finite"),
        (lambda df: pd.concat([df, df.iloc[:1]]), "twice"),
    ],
)
def test_bad_track_tables_are_rejected(change, message):
    tracks = _tracks([(f, 1, 50, 50) for f in range(1, 26)])
    with pytest.raises(ValueError, match=message):
        encode_sequence(change(tracks), _info(160, 25), CFG16, "gt")
