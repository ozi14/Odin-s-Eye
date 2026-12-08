"""E2 tests: predicted vs. GT crowd state (ADR-006)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from odins_eye.crowd_state.encoder import CrowdStateConfig, encode_sequence
from odins_eye.eval.crowd_state_error import (
    FEATURE_MASKS,
    _angle_deg,
    births_deaths_table,
    cell_bins,
    count_table,
    feature_table,
    flow_table,
    pair_cells,
    window_count_table,
)
from odins_eye.io.seqinfo import SeqInfo

CFG = CrowdStateConfig(grid=4, window_s=1.0, min_velocity_frames=10, stationary_heights_per_s=0.1)
INFO = SeqInfo("toy", Path("."), 25.0, 75, im_width=320, im_height=320)


def _tracks(rows, height=8.0):
    df = pd.DataFrame(rows, columns=["frame", "track_id", "x", "y"])
    return pd.DataFrame(
        {
            "video_id": "toy",
            "frame": df.frame,
            "track_id": df.track_id,
            "x1": df.x - 2,
            "y1": df.y - height,
            "x2": df.x + 2,
            "y2": df.y,
            "score": 1.0,
            "anchor": "body",
        }
    )


def _crowd(seed=0, n_people=40, frames=75):
    """People walking right with some noise, spread over the image."""
    rng = np.random.default_rng(seed)
    rows = []
    for tid in range(1, n_people + 1):
        x0, y0 = rng.uniform(20, 300, 2)
        vx, vy = rng.normal(15, 5), rng.normal(0, 5)
        start = int(rng.integers(1, 20))
        end = int(rng.integers(55, frames + 1))
        rows += [
            (f, tid, x0 + vx * (f - 1) / 25, y0 + vy * (f - 1) / 25) for f in range(start, end + 1)
        ]
    return _tracks(rows)


def _encode(tracks, source):
    cells, glob, _ = encode_sequence(tracks, INFO, CFG, source)
    return cells, glob


def test_cell_bins_split_empty_and_use_open_top_bins():
    f0 = pd.Series([0.0, 0.2, 1.0, 1.9, 2.0, 3.99, 4.0, 7.0, 8.0, 30.0])
    assert cell_bins(f0, [1, 2, 4]).tolist() == [
        "empty", "(0,1)", "[1,2)", "[1,2)", "[2,4)", "[2,4)", "4+", "4+", "4+", "4+",
    ]  # fmt: skip
    assert cell_bins(f0, [1, 2, 4, 8]).tolist()[-4:] == ["[4,8)", "[4,8)", "8+", "8+"]


def test_pairing_requires_the_same_config_and_cells():
    gt, _ = _encode(_crowd(), "gt")
    pred = gt.assign(source="tracks:x")
    assert len(pair_cells(gt, pred)) == len(gt)
    with pytest.raises(ValueError, match="config"):
        pair_cells(gt, pred.assign(config_hash="other"))
    with pytest.raises(ValueError, match="cells"):
        pair_cells(gt, pred.iloc[:-1])


def test_gt_against_itself_has_zero_error_and_full_coverage():
    gt, gglob = _encode(_crowd(), "gt")
    pairs = pair_cells(gt, gt.assign(source="copy"))
    counts = count_table(pairs, [1, 2, 4])
    assert (counts[["MAE", "bias", "p50", "p90", "p95"]] == 0).all().all()
    assert (
        counts.loc[("COMBINED", "empty"), "cells"] + counts.loc[("COMBINED", "(0,1)"), "cells"] > 0
    )
    flow = flow_table(pairs, [1, 2, 4], tau=0.1)
    moving = flow[flow.gt_moving_cells > 0]
    assert len(moving) and (moving.coverage == 1).all()
    assert (moving[["angle_err_median", "angle_err_mean", "speed_err_median"]] == 0).all().all()
    feats = feature_table(pairs, [1, 2, 4])
    both = feats[feats.both_valid > 0]
    assert len(both) and (both.MAE == 0).all() and (both.mask_agreement == 1).all()
    windows = window_count_table(gglob, gglob, [0, 50, 100])
    filled = windows[windows.windows > 0]
    assert len(filled) and (filled[["MAE", "bias", "rel_err_pct"]] == 0).all().all()
    bd = births_deaths_table(gt, gt)
    assert (bd.ratio.dropna() == 1).all()


def test_dropping_a_fifth_of_the_boxes_lowers_counts_by_a_fifth():
    tracks = _crowd(n_people=60)
    keep = np.random.default_rng(1).random(len(tracks)) >= 0.2
    gt, gglob = _encode(tracks, "gt")
    pred, pglob = _encode(tracks[keep], "pred")
    windows = window_count_table(gglob, pglob, [0])
    row = windows.loc[("COMBINED", "0+")]
    assert row.bias / gglob.total_count.mean() == pytest.approx(-0.2, abs=0.03)
    assert row.rel_err_pct == pytest.approx(20, abs=3)
    counts = count_table(pair_cells(gt, pred), [1, 2, 4]).loc["COMBINED"]
    occupied = counts.drop(index="empty")
    assert (occupied.loc[occupied.cells > 0, "bias"] < 0).all()


def test_splitting_tracks_raises_births_and_deaths():
    tracks = _crowd(n_people=30)
    split = tracks.copy()
    split.loc[split.frame >= 40, "track_id"] += 1000  # every track breaks at frame 40
    gt, _ = _encode(tracks, "gt")
    pred, _ = _encode(split, "pred")
    bd = births_deaths_table(gt, pred).set_index(["seq", "event", "where"])
    assert bd.loc[("toy", "births", "all"), "pred"] > bd.loc[("toy", "births", "all"), "gt"]
    assert bd.loc[("toy", "deaths", "all"), "ratio"] > 1


def test_births_in_window_zero_are_left_out():
    late = _tracks([(f, 1, 100, 100) for f in range(3, 76)])  # starts at frame 3 (window 0)
    later = _tracks([(f, 2, 200, 200) for f in range(30, 76)])  # starts in window 1
    cells, _ = _encode(pd.concat([late, later]), "gt")
    bd = births_deaths_table(cells, cells).set_index(["seq", "event", "where"])
    assert bd.loc[("toy", "births", "all"), "gt"] == 1


def test_flow_angle_and_speed_errors_have_known_answers():
    # GT: three people walk right at 20 px/s; prediction: the same people walk down at 40 px/s.
    # Positions restart every window so each window has the three people in cell (1, 1).
    tids, frames = (1, 2, 3), range(1, 76)
    right = [(f, i, 100 + 10 * i + 20 * ((f - 1) % 25) / 25, 120) for i in tids for f in frames]
    down = [(f, i, 100 + 10 * i, 90 + 40 * ((f - 1) % 25) / 25) for i in tids for f in frames]
    gt, _ = _encode(_tracks(right), "gt")
    pred, _ = _encode(_tracks(down), "pred")
    flow = flow_table(pair_cells(gt, pred), [1, 2, 4], tau=0.1).loc["COMBINED"]
    row = flow[flow.gt_moving_cells > 0]
    assert row.gt_moving_cells.sum() == 3 and (row.coverage == 1).all()
    assert row.angle_err_median.to_numpy() == pytest.approx(90.0)
    # errors in body heights per second (h = 8 px)
    assert row.speed_err_median.to_numpy() == pytest.approx((40 - 20) / 8)
    assert row.gt_speed_median.to_numpy() == pytest.approx(20 / 8)


def test_a_missed_moving_cell_lowers_coverage():
    walkers = _tracks(
        [
            (f, i, 100 + 10 * i + 20 * ((f - 1) % 25) / 25, 120)
            for i in (1, 2, 3)
            for f in range(1, 76)
        ]
    )
    gt, _ = _encode(walkers, "gt")
    pred, _ = _encode(walkers[walkers.frame > 25], "pred")  # the tracker misses window 0
    flow = flow_table(pair_cells(gt, pred), [1, 2, 4], tau=0.1)
    combined = flow.loc["COMBINED"]
    row = combined[combined.gt_moving_cells > 0].iloc[0]
    assert row.gt_moving_cells == 3 and row.coverage == pytest.approx(2 / 3)
    assert row.angle_err_median == pytest.approx(0, abs=1e-3)


def test_angle_error_wraps_around_360_degrees():
    # 350 deg vs 10 deg is 20 deg apart, not 340
    # (atan2 returns (-180, 180], so the wrap matters across 180 deg: 170 vs 190 = -170)
    a = np.radians([350.0, 10.0, 180.0, 170.0])
    b = np.radians([10.0, 350.0, 0.0, 190.0])
    got = _angle_deg(np.cos(a), np.sin(a), np.cos(b), np.sin(b))
    assert got == pytest.approx([20.0, 20.0, 180.0, 20.0])


def test_features_are_scored_only_where_both_masks_hold():
    # cell 0: both valid, error 1; cell 1: only the prediction is valid (its value must not count)
    base = {"video_id": "toy", "window_id": 0, "f0_count_gt": 1.0}
    rows = []
    for cell, gt_ok in ((0, True), (1, False)):
        row = base | {"cell_id": cell}
        for feature, mask in FEATURE_MASKS.items():
            row |= {f"{feature}_gt": 0.0, f"{feature}_pred": 1.0 if cell == 0 else 50.0}
            row |= {f"{mask}_gt": gt_ok, f"{mask}_pred": True}
        rows.append(row)
    table = feature_table(pd.DataFrame(rows), [1, 2, 4])
    for feature in FEATURE_MASKS:
        r = table.loc[("COMBINED", "[1,2)", feature)]
        assert (r.both_valid, r.either_valid) == (1, 2)
        assert r.mask_agreement == pytest.approx(0.5) and r.MAE == pytest.approx(1.0)
        assert r.gt_mean_abs == 0.0  # GT values are 0 in the scored cell


def test_window_table_counts_empty_bins_as_zero_and_rejects_extra_windows():
    _, gglob = _encode(_crowd(), "gt")
    table = window_count_table(gglob, gglob, [0, 50, 100])
    assert table["windows"].notna().all() and table.loc[("COMBINED", "100+"), "windows"] == 0
    extra = pd.concat([gglob, gglob.iloc[:1].assign(window_id=99)])
    with pytest.raises(ValueError, match="windows"):
        window_count_table(gglob, extra, [0, 50, 100])
