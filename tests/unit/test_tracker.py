import numpy as np
import pandas as pd
import pytest

from odins_eye.io.schemas import DETECTIONS_SCHEMA, TRACKS_SCHEMA, to_table
from odins_eye.perception.tracker import (
    boxmot_kwargs,
    build_tracker,
    detections_from_tracks,
    track_sequence,
)

SHARED = {
    "min_conf": 0.1,
    "high_thresh": 0.6,
    "birth_thresh": 0.6,
    "max_lost_frames": 30,
    "min_hits": 3,
}
TRACKERS = ["bytetrack", "ocsort", "botsort"]
SPECIFIC = {"botsort": {"use_embeddings": False, "use_cmc": False}}


def walkers(n_frames: int = 20, skip: tuple[int, ...] = ()) -> pd.DataFrame:
    """Two people walking apart at 2 px/frame; frames in `skip` have no detections."""
    rows = []
    for f in range(1, n_frames + 1):
        if f in skip:
            continue
        for x0, dx in ((100, 2), (400, -2)):
            x = x0 + dx * f
            rows.append(("SEQ", f, x, 200, x + 40, 300, 0.9, "body"))
    cols = ["video_id", "frame", "x1", "y1", "x2", "y2", "score", "anchor"]
    df = pd.DataFrame(rows, columns=cols)
    df["det_id"] = df.groupby("frame").cumcount()
    return df[DETECTIONS_SCHEMA.names]


def test_shared_concepts_map_to_each_trackers_own_knob_names():
    byte, byte_attrs = boxmot_kwargs("bytetrack", SHARED, {})
    assert byte["track_thresh"] == 0.6 and byte["min_conf"] == 0.1
    assert byte["max_lost_frames"] == 30 and byte["max_age"] == 30 and byte["min_hits"] == 3
    assert byte_attrs == {"det_thresh": 0.6}  # birth is an attribute, not a config field

    oc, oc_attrs = boxmot_kwargs("ocsort", SHARED, {})
    assert oc["det_thresh"] == 0.6 and oc["max_age"] == 30 and oc["min_conf"] == 0.1
    assert oc_attrs == {}

    bot, _ = boxmot_kwargs("botsort", SHARED, {})
    assert bot["track_low_thresh"] == 0.1 and bot["track_high_thresh"] == 0.6
    assert bot["new_track_thresh"] == 0.6 and bot["max_lost_frames"] == 30


def test_method_specific_settings_cannot_silently_override_shared_ones():
    with pytest.raises(ValueError, match="shared"):
        boxmot_kwargs("bytetrack", SHARED, {"track_thresh": 0.5})


def test_ocsort_cannot_express_a_separate_birth_threshold():
    with pytest.raises(ValueError, match="birth"):
        boxmot_kwargs("ocsort", SHARED | {"birth_thresh": 0.7}, {})


@pytest.mark.parametrize("name", ["bytetrack", "botsort"])
def test_birth_below_high_is_rejected_because_it_could_never_take_effect(name):
    with pytest.raises(ValueError, match="birth"):
        boxmot_kwargs(name, SHARED | {"birth_thresh": 0.5}, SPECIFIC.get(name, {}))


@pytest.mark.parametrize("name", ["bytetrack", "botsort"])
@pytest.mark.parametrize(("score", "born"), [(0.65, False), (0.75, True)])
def test_birth_threshold_decides_whether_a_box_starts_a_track(name, score, born):
    dets = walkers(n_frames=10)
    dets["score"] = np.float32(score)  # above high (0.6): enters the first pass either way
    tracker, _ = build_tracker(name, SHARED | {"birth_thresh": 0.7}, SPECIFIC.get(name, {}))
    assert (len(track_sequence(dets, tracker, seq_length=10)) > 0) == born


def test_a_runtime_value_that_differs_from_the_request_is_caught(monkeypatch):
    import boxmot.trackers.common.factory as factory

    real = factory.create_tracker

    def drifting(*args, **kwargs):  # a BoxMOT that stores the config but runs another value
        tracker = real(*args, **kwargs)
        tracker.track_thresh = 0.5
        return tracker

    monkeypatch.setattr(factory, "create_tracker", drifting)
    with pytest.raises(ValueError, match="track_thresh"):
        build_tracker("bytetrack", SHARED, {})


@pytest.mark.parametrize("name", TRACKERS)
def test_built_tracker_really_uses_every_requested_setting(name):
    shared = SHARED | ({"birth_thresh": 0.7} if name != "ocsort" else {})
    tracker, effective = build_tracker(name, shared, SPECIFIC.get(name, {}))
    kwargs, attrs = boxmot_kwargs(name, shared, SPECIFIC.get(name, {}))
    for key, value in kwargs.items():
        assert effective["config"][key] == value
    birth_attr = {"bytetrack": "det_thresh", "botsort": "new_track_thresh"}.get(name)
    if birth_attr:  # OC-SORT has no separate birth knob (tested above)
        assert getattr(tracker, birth_attr) == 0.7
    assert effective["attributes"] == attrs


@pytest.mark.parametrize("name", TRACKERS)
@pytest.mark.parametrize("profile", ["A", "B"])
def test_every_shipped_tracker_config_builds_in_both_profiles(name, profile):
    from omegaconf import OmegaConf

    from odins_eye.utils.paths import CONFIG_DIR

    cfg = OmegaConf.load(CONFIG_DIR / "tracker" / f"{name}.yaml")
    shared = OmegaConf.load(CONFIG_DIR / "track.yaml").shared if profile == "A" else cfg.published
    tracker, effective = build_tracker(
        name, OmegaConf.to_container(shared), OmegaConf.to_container(cfg.specific)
    )
    assert effective["runtime"]  # the runtime check really ran on something


@pytest.mark.parametrize("name", TRACKERS)
def test_two_walkers_keep_one_id_each_on_their_own_frames(name):
    dets = walkers()
    tracker, _ = build_tracker(name, SHARED, SPECIFIC.get(name, {}))
    tracks = track_sequence(dets, tracker, seq_length=20)

    to_table(tracks, TRACKS_SCHEMA)  # valid tracks-1.0
    assert sorted(tracks["frame"].unique()) == list(range(1, 21))  # 1-based, nothing shifted
    assert len(tracks) == 40 and tracks["track_id"].nunique() == 2
    left = tracks.groupby("track_id")["x1"].first().sort_values()
    for track_id, x0 in zip(left.index, (100, 400), strict=True):
        own = tracks[tracks["track_id"] == track_id].sort_values("frame")
        dx = 2 if x0 == 100 else -2
        np.testing.assert_allclose(own["x1"], x0 + dx * own["frame"], atol=2.0)
    np.testing.assert_allclose(tracks["score"], 0.9, atol=1e-6)
    assert (tracks["video_id"] == "SEQ").all() and (tracks["anchor"] == "body").all()


@pytest.mark.parametrize("name", TRACKERS)
def test_empty_frames_still_advance_the_tracker(name):
    dets = walkers(n_frames=20, skip=(8, 9, 10))
    tracker, _ = build_tracker(name, SHARED, SPECIFIC.get(name, {}))
    tracks = track_sequence(dets, tracker, seq_length=20)

    assert not tracks["frame"].isin([8, 9, 10]).any()  # no box invented in empty frames
    after = tracks[tracks["frame"] >= 11]
    before = tracks[tracks["frame"] <= 7]
    assert set(after["track_id"]) == set(before["track_id"])  # 3-frame gap < 30: same IDs
    assert tracker.frame_count == 20  # one update per frame, empty ones included


def test_detections_past_the_sequence_end_are_rejected():
    tracker, _ = build_tracker("bytetrack", SHARED, {})
    with pytest.raises(ValueError, match="seq_length"):
        track_sequence(walkers(n_frames=5), tracker, seq_length=4)


def test_gt_tracks_become_valid_detections_ranked_per_frame():
    gt = pd.DataFrame(
        [
            ("SEQ", 2, 7, 0, 0, 5, 5, 1.0, "body"),
            ("SEQ", 1, 3, 1, 1, 4, 4, 1.0, "body"),
            ("SEQ", 2, 9, 9, 9, 12, 12, 1.0, "body"),
        ],
        columns=TRACKS_SCHEMA.names,
    )
    dets = detections_from_tracks(gt)
    to_table(dets, DETECTIONS_SCHEMA)
    assert dets[["frame", "det_id"]].values.tolist() == [[1, 0], [2, 0], [2, 1]]
    assert "track_id" not in dets.columns and (dets["score"] == 1.0).all()
