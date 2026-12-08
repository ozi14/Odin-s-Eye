"""M1 tracking: run a BoxMOT tracker on saved detections-1.0 boxes -> tracks-1.0 (ADR-004).

Every tracker reads the same detection file. Five shared concepts are set identically for all
trackers, but each tracker spells them differently, so `boxmot_kwargs` translates them:

    shared concept    ByteTrack                   OC-SORT          BoT-SORT
    min_conf          min_conf                    min_conf         track_low_thresh
    high_thresh       track_thresh                det_thresh       track_high_thresh
    birth_thresh      det_thresh (attribute)      = high_thresh    new_track_thresh
    max_lost_frames   max_lost_frames, max_age    max_age          max_lost_frames, max_age
    min_hits          min_hits (unused)           min_hits         min_hits (unused)

ByteTrack and BoT-SORT confirm a track when it matches a second time; only OC-SORT reads
min_hits. OC-SORT starts tracks from every unmatched high-score box, so its birth threshold
cannot differ from high_thresh. BoxMOT ByteTrack ties birth to track_thresh in its constructor,
so a different birth value is set on the attribute it reads (`det_thresh`).
With max_lost_frames = 30, ByteTrack and BoT-SORT can re-find a track after 31 missed frames and
OC-SORT after 30: the removed track stays in the lost pool for one more update in the original
ByteTrack code order too. This one-frame difference is inherited, not tuned (ADR-004).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

import numpy as np
import pandas as pd

from odins_eye.io.schemas import DETECTIONS_SCHEMA, TRACKS_SCHEMA

SHARED_KEYS = ("min_conf", "high_thresh", "birth_thresh", "max_lost_frames", "min_hits")

# shared concept -> BoxMOT constructor field(s), per tracker
_KNOBS: dict[str, dict[str, tuple[str, ...]]] = {
    "bytetrack": {
        "min_conf": ("min_conf",),
        "high_thresh": ("track_thresh",),
        "max_lost_frames": ("max_lost_frames", "max_age"),
        "min_hits": ("min_hits",),
    },
    "ocsort": {
        "min_conf": ("min_conf",),
        "high_thresh": ("det_thresh",),
        "max_lost_frames": ("max_age",),
        "min_hits": ("min_hits",),
    },
    "botsort": {
        "min_conf": ("track_low_thresh",),
        "high_thresh": ("track_high_thresh",),
        "birth_thresh": ("new_track_thresh",),
        "max_lost_frames": ("max_lost_frames", "max_age"),
        "min_hits": ("min_hits",),
    },
}


def boxmot_kwargs(name: str, shared: Mapping, specific: Mapping) -> tuple[dict, dict[str, float]]:
    """Return (constructor kwargs, attributes to set after construction) for one tracker."""
    if name not in _KNOBS:
        raise ValueError(f"unknown tracker {name!r}; choose from {sorted(_KNOBS)}")
    if set(shared) != set(SHARED_KEYS):
        raise ValueError(f"shared settings must be exactly {SHARED_KEYS}, got {sorted(shared)}")
    knobs = _KNOBS[name]
    kwargs: dict = {}
    for concept, fields in knobs.items():
        for field in fields:
            kwargs[field] = shared[concept]
    clash = set(specific) & set(kwargs)
    if clash:
        raise ValueError(f"{name}: {sorted(clash)} are shared settings; set them under `shared`")
    kwargs |= dict(specific)

    attrs: dict[str, float] = {}
    if name in ("bytetrack", "botsort") and shared["birth_thresh"] < shared["high_thresh"]:
        raise ValueError(
            f"{name}: birth_thresh below high_thresh never applies (births come "
            "only from the high pool)"
        )
    if name == "bytetrack":
        attrs["det_thresh"] = shared["birth_thresh"]
    elif name == "ocsort" and shared["birth_thresh"] != shared["high_thresh"]:
        raise ValueError("ocsort: birth_thresh must equal high_thresh (no separate birth knob)")
    return kwargs, attrs


def build_tracker(name: str, shared: Mapping, specific: Mapping):
    """Create the tracker and check that every requested setting is the one it will use.

    Returns (tracker, effective): effective["config"] holds all BoxMOT config fields,
    effective["runtime"] the tracker attributes with a requested name (what the update loop
    reads), effective["attributes"] the post-construction overrides. Raises if BoxMOT changed or
    dropped a value in the config or at runtime. Whether an override is actually READ is a
    behaviour question, covered by the unit tests (e.g. a 0.65 box must not start a track when
    birth is 0.7).
    """
    from boxmot.trackers.common import factory

    kwargs, attrs = boxmot_kwargs(name, shared, specific)
    tracker = factory.create_tracker(name, **kwargs)
    for attr, value in attrs.items():
        setattr(tracker, attr, value)

    config = dataclasses.asdict(tracker.config)
    config.pop("edgetam", None)  # optional segmentation guidance, never used here
    scalar = (bool, int, float, str)  # e.g. asso_func "iou" becomes a function at runtime
    runtime = {
        k: getattr(tracker, k)
        for k in kwargs
        if isinstance(getattr(tracker, k, None), scalar) and isinstance(kwargs[k], scalar)
    }
    wrong = {k: (v, config.get(k, "<missing>")) for k, v in kwargs.items() if config.get(k) != v}
    wrong |= {f"runtime.{k}": (kwargs[k], v) for k, v in runtime.items() if v != kwargs[k]}
    if wrong:
        raise ValueError(f"{name}: settings not applied (requested, effective): {wrong}")
    return tracker, {"config": config, "runtime": runtime, "attributes": dict(attrs)}


def track_sequence(
    dets: pd.DataFrame, tracker, seq_length: int, anchor: str = "body"
) -> pd.DataFrame:
    """Feed every frame 1..seq_length (empty ones too) to `tracker`; return tracks-1.0 rows.

    Boxes are what the tracker reports (its updated state); score is the matched detection's.
    """
    if len(dets) and int(dets["frame"].max()) > seq_length:
        raise ValueError(f"detections reach frame {dets['frame'].max()} > seq_length {seq_length}")
    if dets["video_id"].nunique() > 1:
        raise ValueError("track_sequence takes one video at a time")
    video_id = str(dets["video_id"].iloc[0]) if len(dets) else ""

    dets = dets.sort_values(["frame", "det_id"], kind="stable")
    frames = dets["frame"].to_numpy()
    arr = np.zeros((len(dets), 6), dtype=np.float32)  # x1 y1 x2 y2 score cls(0 = person)
    arr[:, :5] = dets[["x1", "y1", "x2", "y2", "score"]].to_numpy(np.float32)
    starts = np.searchsorted(frames, np.arange(1, seq_length + 2))

    out = []
    for f in range(1, seq_length + 1):
        rows = tracker.update(arr[starts[f - 1] : starts[f]], None)
        if len(rows):
            out.append(np.column_stack([np.full(len(rows), f), rows[:, :6]]))
    cols = ["frame", "x1", "y1", "x2", "y2", "track_id", "score"]
    res = pd.DataFrame(np.concatenate(out) if out else np.empty((0, 7)), columns=cols)
    res = res.astype({"frame": "int32", "track_id": "int32"})
    res["video_id"] = video_id
    res["anchor"] = anchor
    return res[TRACKS_SCHEMA.names].sort_values(["frame", "track_id"], ignore_index=True)


def detections_from_tracks(tracks: pd.DataFrame) -> pd.DataFrame:
    """Turn a tracks-1.0 table (e.g. scored GT) into detections-1.0: IDs dropped, ranked by score.

    This is the input of the acceptance test: GT boxes fed in as detections.
    """
    dets = tracks.sort_values(["frame", "score"], ascending=[True, False], kind="stable")
    dets = dets.drop(columns="track_id").reset_index(drop=True)
    dets["det_id"] = dets.groupby("frame").cumcount().astype("int32")
    return dets[DETECTIONS_SCHEMA.names]
