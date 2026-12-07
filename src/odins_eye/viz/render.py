"""OpenCV overlays and a streaming writer for MOTChallenge sequences."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from odins_eye.io.frames import iter_frames
from odins_eye.io.schemas import DETECTIONS_SCHEMA, TRACKS_SCHEMA, to_table
from odins_eye.io.seqinfo import read_seqinfo
from odins_eye.viz.grid import anchors, motion_grid, occupancy


@dataclass(frozen=True)
class RenderConfig:
    mode: str = "combined"
    grid_rows: int = 16
    grid_cols: int = 16
    density_max: float = 8.0
    alpha: float = 0.45
    trail_seconds: float = 1.0
    arrow_seconds: float = 0.5
    max_width: int = 1280
    min_score: float = 0.0
    codec: str = "mp4v"

    def __post_init__(self):
        if self.mode not in {"boxes", "density", "flow", "density_flow", "combined"}:
            raise ValueError("mode must be boxes, density, flow, density_flow or combined")
        if min(self.grid_rows, self.grid_cols, self.max_width) <= 0:
            raise ValueError("grid dimensions and max_width must be positive")
        scalars = (
            self.density_max,
            self.alpha,
            self.trail_seconds,
            self.arrow_seconds,
            self.min_score,
        )
        if not all(math.isfinite(v) for v in scalars):
            raise ValueError("render settings must be finite")
        if self.density_max <= 0 or not 0 <= self.alpha <= 1:
            raise ValueError("density_max must be positive; alpha must be in [0, 1]")
        if self.trail_seconds < 0 or self.arrow_seconds <= 0 or not 0 <= self.min_score <= 1:
            raise ValueError("invalid trail_seconds, arrow_seconds or min_score")
        if len(self.codec) != 4:
            raise ValueError("codec must be a four-character code")


def track_color(track_id: int) -> tuple[int, int, int]:
    """Deterministic, bright BGR colour; independent of Python's randomized hash."""
    hsv = np.uint8([[[int(track_id * 47 % 180), 190, 245]]])
    return tuple(int(v) for v in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def density_overlay(image: np.ndarray, counts: np.ndarray, maximum: float, alpha: float):
    h, w = image.shape[:2]
    scaled = np.uint8(np.clip(counts / maximum, 0, 1) * 255)
    heat = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    heat = cv2.resize(heat, (w, h), interpolation=cv2.INTER_NEAREST)
    mask = cv2.resize((counts > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    blended = cv2.addWeighted(image, 1 - alpha, heat, alpha, 0)
    return np.where(mask[..., None] > 0, blended, image).astype(np.uint8)


def draw_frame(
    image: np.ndarray,
    rows: pd.DataFrame,
    previous: pd.DataFrame,
    fps: float,
    cfg: RenderConfig,
    trails: dict[int, list[tuple[int, int]]],
    identities: bool = True,
) -> tuple[np.ndarray, dict]:
    """Render at native resolution. Caller owns bounded, consecutive-frame trail history."""
    canvas = image.copy()
    h, w = image.shape[:2]
    counts = occupancy(rows, w, h, cfg.grid_rows, cfg.grid_cols)
    if cfg.mode in {"density", "density_flow", "combined"}:
        canvas = density_overlay(canvas, counts, cfg.density_max, cfg.alpha)
    coverage = np.zeros_like(counts)
    flow = np.zeros((*counts.shape, 2))
    if cfg.mode in {"flow", "density_flow", "combined"} and identities:
        flow, coverage = motion_grid(rows, previous, w, h, fps, cfg.grid_rows, cfg.grid_cols)
        for r, c in np.argwhere(coverage > 0):
            start = np.array([(c + 0.5) * w / cfg.grid_cols, (r + 0.5) * h / cfg.grid_rows])
            delta = flow[r, c] * cfg.arrow_seconds
            # Keep arrows legible without extending farther than 2 cells.
            length = np.linalg.norm(delta)
            limit = 2 * min(w / cfg.grid_cols, h / cfg.grid_rows)
            if length > limit:
                delta *= limit / length
            if length >= 1:
                end = np.clip(start + delta, [0, 0], [w - 1, h - 1])
                cv2.arrowedLine(
                    canvas,
                    tuple(start.astype(int)),
                    tuple(end.astype(int)),
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                    tipLength=0.3,
                )
    if cfg.mode in {"boxes", "combined"}:
        for row in rows.itertuples(index=False):
            ident = row.track_id if identities else row.det_id
            color = track_color(ident) if identities else (0, 210, 255)
            p1 = (int(np.clip(row.x1, 0, w - 1)), int(np.clip(row.y1, 0, h - 1)))
            p2 = (int(np.clip(row.x2, 0, w - 1)), int(np.clip(row.y2, 0, h - 1)))
            cv2.rectangle(canvas, p1, p2, color, 2)
            label = f"#{ident} {row.score:.2f}" if identities else f"det {row.score:.2f}"
            cv2.putText(
                canvas,
                label,
                (p1[0], max(15, p1[1] - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
            points = trails.get(ident, []) if identities else []
            if len(points) > 1:
                cv2.polylines(canvas, [np.array(points, dtype=np.int32)], False, color, 2)
    return canvas, {
        "count": len(rows),
        "in_grid": int(counts.sum()),
        "peak_cell_count": int(counts.max()),
        "motion_tracks": int(coverage.sum()),
    }


def render_sequence(
    seq_dir: str | Path,
    rows: pd.DataFrame,
    output: str | Path,
    cfg: RenderConfig | None = None,
    *,
    start: int = 1,
    end: int | None = None,
    source: str = "predictions",
    snapshots: tuple[int, ...] = (),
) -> dict:
    """Write one video + JSON provenance + per-frame CSV. Never loads all images into RAM.

    Snapshots use original frame indices. Existing output/sidecars are refused to avoid
    overwriting experiments. Output timing is always the sequence's own fps.
    """
    cfg = cfg or RenderConfig()
    info = read_seqinfo(seq_dir)
    end = info.seq_length if end is None else end
    if not 1 <= start <= end <= info.seq_length:
        raise ValueError("frame range must be within seqinfo.ini")
    if not math.isfinite(info.frame_rate) or info.frame_rate <= 0:
        raise ValueError("seqinfo.ini fps must be positive and finite")
    identities = "track_id" in rows.columns
    schema = TRACKS_SCHEMA if identities else DETECTIONS_SCHEMA
    rows = to_table(rows, schema).to_pandas()
    anchors(rows)  # reject nonfinite coordinates even outside the requested frame range
    if not np.isfinite(rows["score"]).all():
        raise ValueError("scores must be finite")
    if not rows.empty and (set(rows.video_id) != {info.name}):
        raise ValueError(f"expected only video_id {info.name!r}")
    if (rows.frame > info.seq_length).any():
        raise ValueError("track frames exceed sequence length")
    if not identities and cfg.mode == "flow":
        raise ValueError("flow needs persistent track IDs; detections alone have none")
    if any(f < start or f > end for f in snapshots):
        raise ValueError("snapshot frames must be in the rendered range")
    output = Path(output)
    if output.suffix.lower() not in {".mp4", ".avi"}:
        raise ValueError("output must be .mp4 or .avi")
    sidecar = output.with_suffix(".json")
    metrics_path = output.with_suffix(".csv")
    snapshot_paths = {f: output.with_name(f"{output.stem}_frame_{f:06d}.jpg") for f in snapshots}
    targets = [output, sidecar, metrics_path, *snapshot_paths.values()]
    if any(p.exists() for p in targets):
        raise FileExistsError("output or sidecar already exists; choose a new output name")
    output.parent.mkdir(parents=True, exist_ok=True)
    factor = min(1.0, cfg.max_width / info.im_width)
    content_size = (
        max(2, int(info.im_width * factor) // 2 * 2),
        max(2, int(info.im_height * factor) // 2 * 2),
    )
    banner_height = 104
    size = (content_size[0], content_size[1] + banner_height)
    selected = rows[rows.score >= cfg.min_score]
    # Store integer group indices, not one copied DataFrame per frame.
    groups = selected.groupby("frame", sort=False).indices
    empty = selected.iloc[:0]

    def at(frame):
        idx = groups.get(frame)
        return empty if idx is None else selected.iloc[idx]

    previous = at(start - 1)
    trails: dict[int, list[tuple[int, int]]] = {}
    trail_length = max(1, round(cfg.trail_seconds * info.frame_rate))
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*cfg.codec), info.frame_rate, size)
    if not writer.isOpened():
        writer.release()
        output.unlink(missing_ok=True)
        raise OSError(f"cannot open video writer: {cfg.codec} -> {output}")
    metrics = []
    try:
        for frame, image in iter_frames(seq_dir, start, end):
            current = at(frame)
            if identities:
                present = set(current.track_id)
                trails = {k: v for k, v in trails.items() if k in present}
                for ident, p in zip(current.track_id, anchors(current), strict=True):
                    history = trails.setdefault(ident, [])
                    history.append(tuple(p.astype(int)))
                    del history[:-trail_length]
            image, stats = draw_frame(
                image, current, previous, info.frame_rate, cfg, trails, identities
            )
            previous = current
            content = cv2.resize(image, content_size, interpolation=cv2.INTER_AREA)
            # Put labels outside the footage so far-away people are never obscured by the HUD.
            image = np.full((size[1], size[0], 3), 18, dtype=np.uint8)
            image[banner_height:] = content
            label = f"{info.name} | frame {frame}/{info.seq_length} | people {stats['count']}"
            cv2.putText(
                image,
                label,
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                image,
                source,
                (10, 46),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (180, 220, 255),
                1,
                cv2.LINE_AA,
            )
            legend = f"{cfg.grid_rows}x{cfg.grid_cols} image grid (uncalibrated)"
            if cfg.mode in {"flow", "density_flow", "combined"}:
                legend += (
                    f"; motion: {stats['motion_tracks']} tracks"
                    if identities
                    else "; no track IDs: no flow"
                )
            cv2.putText(
                image,
                legend,
                (10, 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )
            if cfg.mode in {"density", "density_flow", "combined"} and size[0] >= 320:
                ramp = np.linspace(0, 255, 160, dtype=np.uint8)[None, :]
                bar = cv2.applyColorMap(np.repeat(ramp, 10, axis=0), cv2.COLORMAP_TURBO)
                image[82:92, 10:170] = bar
                cv2.putText(
                    image,
                    f"0 to {cfg.density_max:g}+ people/cell; empty cells clear",
                    (180, 92),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (220, 220, 220),
                    1,
                    cv2.LINE_AA,
                )
            writer.write(image)
            if frame in snapshot_paths and not cv2.imwrite(str(snapshot_paths[frame]), image):
                raise OSError(f"cannot save snapshot for frame {frame}")
            metrics.append({"frame": frame, "time_seconds": (frame - 1) / info.frame_rate, **stats})
    except BaseException:
        writer.release()
        for p in targets:
            p.unlink(missing_ok=True)
        raise
    finally:
        writer.release()
    summary = {
        "video_id": info.name,
        "source": source,
        "identities": identities,
        "seq_dir": str(Path(seq_dir).resolve()),
        "start": start,
        "end": end,
        "frames": len(metrics),
        "fps": info.frame_rate,
        "width": size[0],
        "height": size[1],
        "banner_height": banner_height,
        "original_width": info.im_width,
        "original_height": info.im_height,
        "config": asdict(cfg),
        "density_units": "people per image cell (uncalibrated)",
        "flow_units": "pixels per second; consecutive matched tracks only",
        "arrow_note": "mean motion direction; displayed length capped at two cells",
        "snapshots": [str(p) for p in snapshot_paths.values()],
    }
    pd.DataFrame(metrics).to_csv(metrics_path, index=False)
    sidecar.write_text(json.dumps(summary, indent=2) + "\n")
    return summary
