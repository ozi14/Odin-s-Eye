"""Visualization-only image-grid measurements; no crowd-state schema is introduced.

Body tracks use bottom-centre anchors, head tracks use box centres. Counts are people per
image cell, NOT people per square metre. Motion uses consecutive frames only and pixels/second.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def anchors(rows: pd.DataFrame) -> np.ndarray:
    points = rows[["x1", "y1", "x2", "y2"]].to_numpy(dtype=float)
    if not np.isfinite(points).all():
        raise ValueError("box coordinates must be finite")
    x = (points[:, 0] + points[:, 2]) / 2
    y = np.where(
        rows["anchor"].to_numpy() == "head", (points[:, 1] + points[:, 3]) / 2, points[:, 3]
    )
    return np.column_stack((x, y))


def image_grid(
    rows: pd.DataFrame, width: int, height: int, grid_rows: int, grid_cols: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return visible-box indices and cells; clip anchors of partly visible boxes to the edge."""
    if min(width, height, grid_rows, grid_cols) <= 0:
        raise ValueError("image and grid dimensions must be positive")
    p = anchors(rows)
    boxes = rows[["x1", "y1", "x2", "y2"]].to_numpy(float)
    valid = (boxes[:, 2] > 0) & (boxes[:, 0] < width) & (boxes[:, 3] > 0) & (boxes[:, 1] < height)
    p = np.clip(p[valid], [0, 0], [np.nextafter(float(width), 0), np.nextafter(float(height), 0)])
    cells = np.column_stack((p[:, 1] * grid_rows / height, p[:, 0] * grid_cols / width))
    cells = np.minimum(cells.astype(int), [grid_rows - 1, grid_cols - 1])
    return np.flatnonzero(valid), cells


def occupancy(
    rows: pd.DataFrame, width: int, height: int, grid_rows: int = 16, grid_cols: int = 16
) -> np.ndarray:
    """Count each visible box exactly once using its clipped image anchor."""
    _, cells = image_grid(rows, width, height, grid_rows, grid_cols)
    counts = np.zeros((grid_rows, grid_cols), dtype=np.int32)
    np.add.at(counts, (cells[:, 0], cells[:, 1]), 1)
    return counts


def motion_grid(
    current: pd.DataFrame,
    previous: pd.DataFrame,
    width: int,
    height: int,
    fps: float,
    grid_rows: int = 16,
    grid_cols: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Mean displacement/sec in each CURRENT anchor cell, plus the number of matched tracks.

    Call with adjacent frames. A gap, new ID, changed anchor type, or empty frame contributes
    no motion. Zero coverage means unknown motion, not a measured stationary crowd.
    """
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    _, _ = image_grid(current, width, height, grid_rows, grid_cols)
    flow = np.zeros((grid_rows, grid_cols, 2), dtype=float)
    coverage = np.zeros((grid_rows, grid_cols), dtype=np.int32)
    if current.empty or previous.empty:
        return flow, coverage
    # Both input tables may contain other frames; only actual consecutive observations match.
    a = current.assign(_x=anchors(current)[:, 0], _y=anchors(current)[:, 1])
    b = previous.assign(_x=anchors(previous)[:, 0], _y=anchors(previous)[:, 1])
    matches = a.merge(b, on=["video_id", "track_id", "anchor"], suffixes=("", "_prev"))
    matches = matches[matches["frame"] == matches["frame_prev"] + 1]
    valid, cells = image_grid(matches, width, height, grid_rows, grid_cols)
    velocity = (matches[["_x", "_y"]].to_numpy() - matches[["_x_prev", "_y_prev"]].to_numpy()) * fps
    np.add.at(flow, (cells[:, 0], cells[:, 1]), velocity[valid])
    np.add.at(coverage, (cells[:, 0], cells[:, 1]), 1)
    np.divide(flow, coverage[..., None], out=flow, where=coverage[..., None] > 0)
    return flow, coverage
