"""Step 4: track saved detections with one BoxMOT tracker -> tracks-1.0 Parquet (ADR-004).

Usage
    python scripts/20_track.py tracker=bytetrack                 # profile A (shared settings)
    python scripts/20_track.py tracker=ocsort profile=B          # authors' static MOT20 values
    python scripts/20_track.py tracker=botsort detections=gt     # acceptance test on GT boxes
    python scripts/20_track.py tracker=botsort detections=gt_people   # perfect detector for E2

Outputs
    data/interim/tracks/<detections>/<tracker>_<profile>/<seq>.parquet
    experiments/<date>_track_<tracker>_<profile>__<detections>/
        config.yaml, git.json, env.json, tracker_settings.json (requested + effective),
        inputs.json (sha256 of every detection file), outputs.json, summary.csv
"""

from __future__ import annotations

import json
import time
from importlib.metadata import version

import hydra
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from odins_eye.eval.sanity import scored_gt
from odins_eye.io.mot import read_mot_gt
from odins_eye.io.schemas import DETECTIONS_SCHEMA, TRACKS_SCHEMA, read_table, write_table
from odins_eye.io.seqinfo import read_seqinfo
from odins_eye.perception.tracker import (
    boxmot_kwargs,
    build_tracker,
    detections_from_tracks,
    track_sequence,
)
from odins_eye.utils.env import runtime_info
from odins_eye.utils.paths import PROJECT_ROOT
from odins_eye.utils.run import git_state, new_run_dir, sha256_file


def _write_json(path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")


def load_detections(cfg: DictConfig, seq: str) -> tuple[pd.DataFrame, dict]:
    """Return one sequence's detections-1.0 table and a record of the file it came from."""
    seq_dir = PROJECT_ROOT / cfg.data.raw_dir / cfg.data.split / seq
    if cfg.detections == "gt":  # acceptance test: scored GT boxes, score 1.0, IDs removed
        path = seq_dir / "gt" / "gt.txt"
        dets = detections_from_tracks(scored_gt(read_mot_gt(seq_dir, anchor=cfg.data.anchor)))
    elif cfg.detections == "gt_people":  # perfect detector for E2: every GT person (ADR-005)
        path = seq_dir / "gt" / "gt.txt"
        gt = read_mot_gt(seq_dir, anchor=cfg.data.anchor)
        people = gt[gt["mot_class"].isin(list(cfg.gt_people_classes))][TRACKS_SCHEMA.names]
        dets = detections_from_tracks(people.reset_index(drop=True))
    else:
        path = PROJECT_ROOT / "data/interim/detections" / cfg.detections / f"{seq}.parquet"
        dets = read_table(path, DETECTIONS_SCHEMA)
    if (dets["video_id"] != seq).any():
        raise SystemExit(f"{path}: every video_id must be {seq}")
    record = {"path": str(path.relative_to(PROJECT_ROOT)), "sha256": sha256_file(path)}
    return dets, record | {"rows": len(dets)}


@hydra.main(version_base=None, config_path="../configs", config_name="track")
def main(cfg: DictConfig) -> None:
    if cfg.profile not in ("A", "B"):
        raise SystemExit("profile must be A (shared settings) or B (published MOT20 values)")
    if git_state()["dirty"] and not cfg.allow_dirty:
        raise SystemExit("Uncommitted changes: commit first (or allow_dirty=true for a smoke run).")

    name = f"{cfg.tracker.name}_{cfg.profile}"
    shared = OmegaConf.to_container(cfg.shared if cfg.profile == "A" else cfg.tracker.published)
    specific = OmegaConf.to_container(cfg.tracker.specific)
    out_dir = (PROJECT_ROOT / cfg.out_dir / cfg.detections / name).resolve()
    if not out_dir.is_relative_to(PROJECT_ROOT):  # run records store repo-relative paths
        raise SystemExit(f"out_dir must be inside the repository, got {out_dir}")
    if out_dir.exists() and any(out_dir.glob("*.parquet")):
        if not cfg.overwrite:
            raise SystemExit(f"{out_dir.relative_to(PROJECT_ROOT)} exists; set overwrite=true")
        for stale in out_dir.glob("*.parquet"):  # no leftovers from sequences not rerun
            stale.unlink()

    _, effective = build_tracker(cfg.tracker.name, shared, specific)  # fails on any ignored knob
    kwargs, attrs = boxmot_kwargs(cfg.tracker.name, shared, specific)
    run = new_run_dir(cfg.experiment.id, f"{name}__{cfg.detections}", cfg)
    _write_json(run / "env.json", runtime_info() | {"boxmot": version("boxmot")})
    _write_json(
        run / "tracker_settings.json",
        {
            "tracker": cfg.tracker.name,
            "profile": cfg.profile,
            "shared": shared,
            "specific": specific,
            "boxmot_kwargs": kwargs,
            "attributes_set_after_construction": attrs,
            "effective": effective,
        },
    )

    inputs, outputs, rows = {}, {}, []
    for seq in cfg.data.sequences:
        info = read_seqinfo(PROJECT_ROOT / cfg.data.raw_dir / cfg.data.split / seq)
        dets, inputs[seq] = load_detections(cfg, seq)
        tracker, _ = build_tracker(cfg.tracker.name, shared, specific)  # fresh state and IDs
        t0 = time.perf_counter()
        tracks = track_sequence(dets, tracker, info.seq_length, anchor=cfg.data.anchor)
        seconds = time.perf_counter() - t0
        if tracker.frame_count != info.seq_length:
            raise SystemExit(f"{seq}: {tracker.frame_count} updates != {info.seq_length} frames")
        path = write_table(tracks, out_dir / f"{seq}.parquet", TRACKS_SCHEMA)
        outputs[seq] = {"path": str(path.relative_to(PROJECT_ROOT)), "sha256": sha256_file(path)}
        rows.append(
            {
                "seq": seq,
                "frames": info.seq_length,
                "updates": tracker.frame_count,
                "det_rows": len(dets),
                "track_rows": len(tracks),
                "track_ids": tracks["track_id"].nunique(),
                "seconds": round(seconds, 2),
                "fps": round(info.seq_length / seconds, 1),
            }
        )
        print(json.dumps(rows[-1]))

    _write_json(run / "inputs.json", inputs)
    _write_json(run / "outputs.json", outputs)
    summary = pd.DataFrame(rows)
    summary.to_csv(run / "summary.csv", index=False)
    print(summary.to_string(index=False))
    rel = out_dir.relative_to(PROJECT_ROOT)
    print(f"\ntracks -> {rel}/   run -> {run.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
