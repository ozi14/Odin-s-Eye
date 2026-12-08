"""M2 crowd-state encoder: tracks -> per-window grid features (ADR-006).

One call encodes one sequence. Every window x cell is a row (dense); undefined features are 0 and
the masks (`occupied`, `flow_valid`, `speed_valid`, `dir_valid`, `deriv_valid`) say which zeros are
measurements. Image coordinates: x right, y down; headings 0 deg = right, 90 deg = down on screen.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from odins_eye.io.seqinfo import SeqInfo

FEATURES = [
    "f0_count",
    "f1_density",
    "f2_vx",
    "f3_vy",
    "f4_speed_std",
    "f5_divergence",
    "f6_curl",
    "f7_direction_entropy",
    "f8_counter_flow",
    "f9_stationary",
    "f10_births",
    "f11_deaths",
]
GLOBAL_FEATURES = [
    "total_count",
    "count_change",
    "mean_density",
    "max_density",
    "max_density_change",
    "vx",
    "vy",
    "max_counter_flow",
]
MASKS = ["occupied", "flow_valid", "speed_valid", "dir_valid", "deriv_valid"]
ANCHOR_TYPES = ("body", "head")  # body -> feet, head -> box centre (ADR-005)
HEADING_BINS = 8  # bins centred on 0, 45, ..., 315 deg
MIN_SPEED_TRACKS = 2  # speed_valid: n_velocity >= 2
MIN_DIR_TRACKS = 3  # dir_valid: n_moving >= 3
DENSITY_AREA_PX2 = 10_000.0  # f1 = people per 10,000 px^2


@dataclass(frozen=True)
class CrowdStateConfig:
    """Every knob of the encoder; there are no hidden defaults (ADR-006)."""

    grid: int
    window_s: float
    min_velocity_frames: int
    stationary_heights_per_s: float

    def __post_init__(self) -> None:
        if self.grid < 1:
            raise ValueError("grid must be >= 1")
        if self.window_s <= 0:
            raise ValueError("window_s must be > 0")
        if self.min_velocity_frames < 2:
            raise ValueError("min_velocity_frames must be >= 2 (a slope needs two frames)")
        if self.stationary_heights_per_s < 0:
            raise ValueError("stationary_heights_per_s must be >= 0")

    @property
    def config_hash(self) -> str:
        canonical = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def window_length(window_s: float, fps: float) -> int:
    """Frames per window: window_s * fps rounded half up (ADR-006)."""
    frames = int(np.floor(window_s * fps + 0.5))
    if frames < 1:
        raise ValueError(f"window of {window_s} s at {fps} fps has no frame")
    return frames


def _prepare(tracks: pd.DataFrame, info: SeqInfo, cfg: CrowdStateConfig) -> pd.DataFrame:
    """Anchor point, cell and window of every track row, sorted by track and frame."""
    anchors = tracks["anchor"].unique()
    if len(anchors) > 1:
        raise ValueError(f"a sequence must use one anchor type, got {sorted(anchors)}")
    if len(anchors) and anchors[0] not in ANCHOR_TYPES:
        raise ValueError(f"anchor must be one of {ANCHOR_TYPES}, got {anchors[0]!r}")
    if len(tracks) and (tracks["frame"].max() > info.seq_length or tracks["frame"].min() < 1):
        raise ValueError(f"frames must lie in 1..{info.seq_length}")
    x1, y1, x2, y2 = (tracks[c].to_numpy(np.float64) for c in ("x1", "y1", "x2", "y2"))
    if not np.isfinite(np.concatenate([x1, y1, x2, y2])).all():
        raise ValueError("box coordinates must be finite")
    if tracks.duplicated(["track_id", "frame"]).any():
        raise ValueError("a track appears twice in the same frame")
    x = (x1 + x2) / 2
    y = (y1 + y2) / 2 if len(anchors) and anchors[0] == "head" else y2
    g = cfg.grid
    col = np.clip(np.floor(x / info.im_width * g), 0, g - 1).astype(np.int64)
    row = np.clip(np.floor(y / info.im_height * g), 0, g - 1).astype(np.int64)
    frames = tracks["frame"].to_numpy(np.int64)
    df = pd.DataFrame(
        {
            "track_id": tracks["track_id"].to_numpy(np.int64),
            "frame": frames,
            "x": x,  # unclipped: velocities use the real motion
            "y": y,
            "h": y2 - y1,
            "cell": row * g + col,
            "window_id": (frames - 1) // window_length(cfg.window_s, info.frame_rate),
        }
    )
    return df.sort_values(["track_id", "frame"], kind="stable").reset_index(drop=True)


def _track_windows(df: pd.DataFrame, info: SeqInfo, cfg: CrowdStateConfig) -> pd.DataFrame:
    keys = ["track_id", "window_id"]
    if df.empty:
        ints = [*keys, "n", "home_cell", "heading_bin"]
        floats = ["h", "vx", "vy", "speed", "heading_deg"]
        empty = {**{k: np.int64 for k in ints}, **{k: np.float64 for k in floats}}
        empty |= {"has_velocity": bool, "moving": bool}
        return pd.DataFrame({k: pd.Series(dtype=v) for k, v in empty.items()})
    # home cell = modal cell; ties go to the cell of the latest frame
    per_cell = df.groupby([*keys, "cell"], sort=False).agg(
        k=("frame", "size"), last=("frame", "max")
    )
    per_cell = per_cell.reset_index().sort_values(
        [*keys, "k", "last"], ascending=[True, True, False, False], kind="stable"
    )
    home = per_cell.drop_duplicates(keys).set_index(keys)["cell"]

    t = df["frame"] / info.frame_rate
    grouped = df.assign(t=t).groupby(keys, sort=True)
    n = grouped.size()
    dt = t - grouped["t"].transform("mean")
    dx = df["x"] - grouped["x"].transform("mean")
    dy = df["y"] - grouped["y"].transform("mean")
    sums = (
        pd.DataFrame({"sxx": dt * dt, "sx": dt * dx, "sy": dt * dy, **{k: df[k] for k in keys}})
        .groupby(keys, sort=True)
        .sum()
    )
    out = pd.DataFrame({"n": n, "home_cell": home.reindex(n.index), "h": grouped["h"].median()})
    has_velocity = (out["n"] >= cfg.min_velocity_frames) & (sums["sxx"] > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["vx"] = np.where(has_velocity, sums["sx"] / sums["sxx"], np.nan)
        out["vy"] = np.where(has_velocity, sums["sy"] / sums["sxx"], np.nan)
    out["speed"] = np.hypot(out["vx"], out["vy"])
    out["has_velocity"] = has_velocity
    out["moving"] = has_velocity & (out["speed"] >= cfg.stationary_heights_per_s * out["h"])
    heading = np.degrees(np.arctan2(out["vy"], out["vx"])) % 360
    out["heading_deg"] = np.where(out["moving"], heading, np.nan)
    bins = np.floor(((heading + 180 / HEADING_BINS) % 360) / (360 / HEADING_BINS))
    out["heading_bin"] = np.where(out["moving"], bins, -1).astype(np.int64)
    return out.reset_index()


def track_windows(tracks: pd.DataFrame, info: SeqInfo, cfg: CrowdStateConfig) -> pd.DataFrame:
    """Per (track, window): frames n, home cell, median height h, LSQ velocity (px/s), moving."""
    n_windows = info.seq_length // window_length(cfg.window_s, info.frame_rate)
    df = _prepare(tracks, info, cfg)
    return _track_windows(df[df["window_id"] < n_windows], info, cfg)


def _axis_derivative(
    field: np.ndarray, flow: np.ndarray, axis: int, spacing: float
) -> tuple[np.ndarray, np.ndarray]:
    """d(field)/d(axis) over flow cells: central, one-sided, or undefined (ADR-006)."""
    n = field.shape[axis]

    def shift(a: np.ndarray, step: int, fill) -> np.ndarray:
        out = np.full_like(a, fill)
        src = [slice(None)] * a.ndim
        dst = [slice(None)] * a.ndim
        if step > 0:  # value of the next cell along axis
            src[axis], dst[axis] = slice(1, n), slice(0, n - 1)
        else:  # value of the previous cell
            src[axis], dst[axis] = slice(0, n - 1), slice(1, n)
        out[tuple(dst)] = a[tuple(src)]
        return out

    nxt_has, prv_has = shift(flow, 1, False), shift(flow, -1, False)
    nxt, prv = shift(field, 1, 0.0), shift(field, -1, 0.0)
    central = (nxt - prv) / (2 * spacing)
    forward = (nxt - field) / spacing
    backward = (field - prv) / spacing
    deriv = np.where(
        nxt_has & prv_has, central, np.where(nxt_has, forward, np.where(prv_has, backward, 0.0))
    )
    return deriv, flow & (nxt_has | prv_has)


def encode_sequence(
    tracks: pd.DataFrame, info: SeqInfo, cfg: CrowdStateConfig, source: str
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (crowd_state rows, crowd_global rows, metadata) for one sequence."""
    L = window_length(cfg.window_s, info.frame_rate)
    n_windows = info.seq_length // L
    if n_windows == 0:
        raise ValueError(f"{info.name}: {info.seq_length} frames is shorter than one window ({L})")
    g = cfg.grid
    n_cells = g * g
    dt_window = L / info.frame_rate
    cell_area = (info.im_width / g) * (info.im_height / g)

    df = _prepare(tracks, info, cfg)
    kept = df[df["window_id"] < n_windows]
    shape = (n_windows, n_cells)

    count = np.zeros(shape)
    np.add.at(count, (kept["window_id"].to_numpy(), kept["cell"].to_numpy()), 1)
    f0 = count / L
    f1 = f0 / (cell_area / DENSITY_AREA_PX2)

    tw = _track_windows(kept, info, cfg)
    w_idx = tw["window_id"].to_numpy(np.int64)
    c_idx = tw["home_cell"].to_numpy(np.int64)
    n_tracks = np.zeros(shape, np.int64)
    np.add.at(n_tracks, (w_idx, c_idx), 1)

    vt = tw[tw["has_velocity"]]
    vw, vc = vt["window_id"].to_numpy(np.int64), vt["home_cell"].to_numpy(np.int64)
    n_velocity = np.zeros(shape, np.int64)
    np.add.at(n_velocity, (vw, vc), 1)
    vx_sum, vy_sum, s_sum, s2_sum = (np.zeros(shape) for _ in range(4))
    np.add.at(vx_sum, (vw, vc), vt["vx"].to_numpy())
    np.add.at(vy_sum, (vw, vc), vt["vy"].to_numpy())
    flow = n_velocity > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        f2 = np.where(flow, vx_sum / n_velocity, 0.0)
        f3 = np.where(flow, vy_sum / n_velocity, 0.0)
    # population std of speeds around the cell mean (two-pass, exact for equal speeds)
    speeds = vt["speed"].to_numpy()
    np.add.at(s_sum, (vw, vc), speeds)
    with np.errstate(invalid="ignore", divide="ignore"):
        s_mean = np.where(flow, s_sum / n_velocity, 0.0)
    np.add.at(s2_sum, (vw, vc), (speeds - s_mean[vw, vc]) ** 2)
    speed_valid = n_velocity >= MIN_SPEED_TRACKS
    with np.errstate(invalid="ignore", divide="ignore"):
        f4 = np.where(speed_valid, np.sqrt(s2_sum / n_velocity), 0.0)

    h_median = np.zeros(shape)
    if len(vt):
        med = vt.groupby(["window_id", "home_cell"])["h"].median()
        h_median[med.index.get_level_values(0), med.index.get_level_values(1)] = med.to_numpy()

    mt = vt[vt["moving"]]
    mw, mc = mt["window_id"].to_numpy(np.int64), mt["home_cell"].to_numpy(np.int64)
    n_moving = np.zeros(shape, np.int64)
    np.add.at(n_moving, (mw, mc), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        f9 = np.where(flow, 1.0 - n_moving / n_velocity, 0.0)
    dir_valid = n_moving >= MIN_DIR_TRACKS

    # counter-flow: heading > 90 deg from the mean velocity of the moving tracks <=> dot < 0
    mvx, mvy = np.zeros(shape), np.zeros(shape)
    np.add.at(mvx, (mw, mc), mt["vx"].to_numpy())
    np.add.at(mvy, (mw, mc), mt["vy"].to_numpy())
    dot = mt["vx"].to_numpy() * mvx[mw, mc] + mt["vy"].to_numpy() * mvy[mw, mc]
    against = np.zeros(shape)
    np.add.at(against, (mw, mc), (dot < 0).astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        f8 = np.where(dir_valid, against / n_moving, 0.0)

    hist = np.zeros((*shape, HEADING_BINS))
    np.add.at(hist, (mw, mc, mt["heading_bin"].to_numpy(np.int64)), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = hist / hist.sum(axis=2, keepdims=True)
        entropy = -np.nansum(np.where(p > 0, p * np.log2(p), 0.0), axis=2)
    f7 = np.where(dir_valid, entropy, 0.0)

    # mask-aware derivatives on the (rows, cols) grid of every window
    grid_shape = (n_windows, g, g)
    vx_g, vy_g, flow_g = f2.reshape(grid_shape), f3.reshape(grid_shape), flow.reshape(grid_shape)
    dvx_dx, def_x = _axis_derivative(vx_g, flow_g, 2, info.im_width / g)
    dvy_dx, _ = _axis_derivative(vy_g, flow_g, 2, info.im_width / g)
    dvx_dy, def_y = _axis_derivative(vx_g, flow_g, 1, info.im_height / g)
    dvy_dy, _ = _axis_derivative(vy_g, flow_g, 1, info.im_height / g)
    deriv_valid = (def_x & def_y).reshape(shape)
    f5 = np.where(deriv_valid, (dvx_dx + dvy_dy).reshape(shape), 0.0)
    f6 = np.where(deriv_valid, (dvy_dx - dvx_dy).reshape(shape), 0.0)

    # births / deaths over the whole sequence, counted where the track starts / ends
    births, deaths = np.zeros(shape), np.zeros(shape)
    lost = {"births": 0, "deaths": 0}
    if len(df):
        by_track = df.groupby("track_id", sort=False)
        for name, row, keep, target in (
            ("births", by_track.head(1), lambda f: f > 1, births),
            ("deaths", by_track.tail(1), lambda f: f < info.seq_length, deaths),
        ):
            row = row[keep(row["frame"])]
            inside = row["window_id"] < n_windows
            lost[name] = int((~inside).sum())
            row = row[inside]
            np.add.at(target, (row["window_id"].to_numpy(), row["cell"].to_numpy()), 1)
    f10, f11 = births / dt_window, deaths / dt_window

    window = np.repeat(np.arange(n_windows), n_cells)
    cell = np.tile(np.arange(n_cells), n_windows)
    frame_start = 1 + window * L
    frame_end = (window + 1) * L
    features = [f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11]
    cells = pd.DataFrame(
        {
            "video_id": info.name,
            "source": source,
            "config_hash": cfg.config_hash,
            "window_id": window.astype(np.int32),
            "frame_start": frame_start.astype(np.int32),
            "frame_end": frame_end.astype(np.int32),
            "t_start_s": ((frame_start - 1) / info.frame_rate).astype(np.float32),
            "t_end_s": (frame_end / info.frame_rate).astype(np.float32),
            "cell_id": cell.astype(np.int16),
            "row": (cell // g).astype(np.int16),
            "col": (cell % g).astype(np.int16),
            "occupied": (f0 > 0).ravel(),
            "flow_valid": flow.ravel(),
            "speed_valid": speed_valid.ravel(),
            "dir_valid": dir_valid.ravel(),
            "deriv_valid": deriv_valid.ravel(),
            "n_tracks": n_tracks.ravel().astype(np.int16),
            "n_velocity": n_velocity.ravel().astype(np.int16),
            "n_moving": n_moving.ravel().astype(np.int16),
            "h_median": h_median.ravel().astype(np.float32),
            **{
                name: arr.ravel().astype(np.float32)
                for name, arr in zip(FEATURES, features, strict=True)
            },
        }
    )

    occupied = f0 > 0
    total = f0.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_density = np.where(
            occupied.any(axis=1), (f1 * occupied).sum(axis=1) / occupied.sum(axis=1), np.nan
        )
    change = np.full(n_windows, np.nan)
    change[1:] = np.diff(total) / dt_window
    density_change = np.full(n_windows, np.nan)  # largest per-cell rise (M4 'density rise')
    if n_windows > 1:
        density_change[1:] = np.maximum(np.diff(f1, axis=0).max(axis=1), 0.0) / dt_window
    vel_count = np.bincount(vw, minlength=n_windows)
    with np.errstate(invalid="ignore", divide="ignore"):
        g_vx = np.where(vel_count > 0, np.bincount(vw, vt["vx"], n_windows) / vel_count, np.nan)
        g_vy = np.where(vel_count > 0, np.bincount(vw, vt["vy"], n_windows) / vel_count, np.nan)
    max_cf = np.where(dir_valid.any(axis=1), np.where(dir_valid, f8, 0.0).max(axis=1), np.nan)
    w_ids = np.arange(n_windows)
    glob = pd.DataFrame(
        {
            "video_id": info.name,
            "source": source,
            "config_hash": cfg.config_hash,
            "window_id": w_ids.astype(np.int32),
            "frame_start": (1 + w_ids * L).astype(np.int32),
            "frame_end": ((w_ids + 1) * L).astype(np.int32),
            "t_start_s": (w_ids * L / info.frame_rate).astype(np.float32),
            "t_end_s": ((w_ids + 1) * L / info.frame_rate).astype(np.float32),
            "total_count": total,
            "count_change": change,
            "mean_density": mean_density,
            "max_density": f1.max(axis=1),
            "max_density_change": density_change,
            "vx": g_vx,
            "vy": g_vy,
            "max_counter_flow": max_cf,
        }
    ).astype({name: np.float32 for name in GLOBAL_FEATURES})

    meta = {
        "source": source,
        "config_hash": cfg.config_hash,
        **asdict(cfg),
        "window_frames": L,
        "fps": info.frame_rate,
        "anchor": str(tracks["anchor"].iloc[0]) if len(tracks) else "body",
        "n_windows": n_windows,
        "track_windows": len(tw),
        "track_windows_with_velocity": len(vt),
        "dropped_frames": info.seq_length - n_windows * L,
        "births_in_dropped_frames": lost["births"],
        "deaths_in_dropped_frames": lost["deaths"],
        "units": {"position": "px", "velocity": "px/s", "density": "people per 10,000 px^2"},
        "image": [info.im_width, info.im_height],
    }
    return cells, glob, meta
