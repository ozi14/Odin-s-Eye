"""Step 6: tracks-1.0 (or MOT20 GT) -> crowd_state-1.0 + crowd_global-1.0 Parquet (ADR-006).

Usage
    python scripts/40_crowd_state.py source=gt                                   # GT: class 1 + 7
    python scripts/40_crowd_state.py tracks=yolo26m_ft1_v3_1280/botsort_A        # predicted tracks
    python scripts/40_crowd_state.py source=gt crowd_state.grid=8                # sensitivity

Outputs
    data/interim/crowd_state/<tag>/<gt | detections/tracker_profile>/
        <seq>.parquet (cells), <seq>_global.parquet (windows)
        tag = g<G>_w<window_s>s_n<min_velocity_frames>_tau<stationary_heights_per_s>
    experiments/<date>_crowd_<tag>__<source>/
        config.yaml, git.json, env.json, inputs.json (sha256 of every input), outputs.json,
        summary.csv
"""

from __future__ import annotations

import json
import time

import hydra
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from odins_eye.crowd_state.encoder import CrowdStateConfig, encode_sequence
from odins_eye.crowd_state.io import write_crowd_state
from odins_eye.io.mot import read_mot_gt
from odins_eye.io.schemas import TRACKS_SCHEMA, read_table
from odins_eye.io.seqinfo import read_seqinfo
from odins_eye.utils.env import runtime_info
from odins_eye.utils.paths import PROJECT_ROOT
from odins_eye.utils.run import git_state, new_run_dir, sha256_file


def _write_json(path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")


def tag(cs: CrowdStateConfig) -> str:
    return (
        f"g{cs.grid}_w{cs.window_s:g}s_n{cs.min_velocity_frames}_tau{cs.stationary_heights_per_s:g}"
    )


def load_source(cfg: DictConfig, seq: str) -> tuple[pd.DataFrame, dict]:
    """One sequence's tracks (predicted or GT people) and a record of the file they came from."""
    seq_dir = PROJECT_ROOT / cfg.data.raw_dir / cfg.data.split / seq
    if cfg.source == "gt":
        path = seq_dir / "gt" / "gt.txt"
        gt = read_mot_gt(seq_dir, anchor=cfg.data.anchor)
        tracks = gt[gt["mot_class"].isin(list(cfg.gt_classes))].reset_index(drop=True)
    else:
        path = PROJECT_ROOT / "data/interim/tracks" / cfg.tracks / f"{seq}.parquet"
        tracks = read_table(path, TRACKS_SCHEMA)
    if (tracks["video_id"] != seq).any():
        raise SystemExit(f"{path}: every video_id must be {seq}")
    record = {"path": str(path.relative_to(PROJECT_ROOT)), "sha256": sha256_file(path)}
    return tracks, record | {"rows": len(tracks), "track_ids": int(tracks["track_id"].nunique())}


@hydra.main(version_base=None, config_path="../configs", config_name="crowd_state")
def main(cfg: DictConfig) -> None:
    if cfg.source not in ("gt", "tracks"):
        raise SystemExit("source must be gt or tracks")
    if git_state()["dirty"] and not cfg.allow_dirty:
        raise SystemExit("Uncommitted changes: commit first (or allow_dirty=true for a smoke run).")
    cs = CrowdStateConfig(**OmegaConf.to_container(cfg.crowd_state))
    if cfg.source == "gt":
        classes = "+".join(str(c) for c in cfg.gt_classes)
        source, src_dir = f"gt:class{classes}", "gt"
    else:
        source, src_dir = f"tracks:{cfg.tracks}", cfg.tracks
    out_dir = (PROJECT_ROOT / cfg.out_dir / tag(cs) / src_dir).resolve()
    if not out_dir.is_relative_to(PROJECT_ROOT):
        raise SystemExit(f"out_dir must be inside the repository, got {out_dir}")
    if out_dir.exists() and any(out_dir.glob("*.parquet")):
        if not cfg.overwrite:
            raise SystemExit(f"{out_dir.relative_to(PROJECT_ROOT)} exists; set overwrite=true")
        for stale in out_dir.glob("*.parquet"):
            stale.unlink()

    run = new_run_dir(cfg.experiment.id, f"{tag(cs)}__{src_dir.replace('/', '_')}", cfg)
    _write_json(run / "env.json", runtime_info())
    inputs, outputs, rows = {}, {}, []
    for seq in cfg.data.sequences:
        info = read_seqinfo(PROJECT_ROOT / cfg.data.raw_dir / cfg.data.split / seq)
        tracks, inputs[seq] = load_source(cfg, seq)
        t0 = time.perf_counter()
        cells, glob, meta = encode_sequence(tracks, info, cs, source)
        seconds = time.perf_counter() - t0
        meta |= {"input": inputs[seq]}
        cell_path, glob_path = write_crowd_state(cells, glob, meta, out_dir, seq)
        outputs[seq] = {
            p.name: {"path": str(p.relative_to(PROJECT_ROOT)), "sha256": sha256_file(p)}
            for p in (cell_path, glob_path)
        }
        occ = cells[cells.occupied]
        rows.append(
            {
                "seq": seq,
                "frames": info.seq_length,
                "windows": meta["n_windows"],
                "dropped_frames": meta["dropped_frames"],
                "track_rows": len(tracks),
                "mean_people_per_frame": round(float(glob.total_count.mean()), 2),
                "occupied_cells": round(float(cells.occupied.mean()), 4),
                "flow_of_occupied": round(float(occ.flow_valid.mean()), 4),
                "speed_of_occupied": round(float(occ.speed_valid.mean()), 4),
                "dir_of_occupied": round(float(occ.dir_valid.mean()), 4),
                "deriv_of_occupied": round(float(occ.deriv_valid.mean()), 4),
                "track_windows_without_velocity": round(
                    1 - meta["track_windows_with_velocity"] / max(meta["track_windows"], 1), 4
                ),
                "births": int(
                    round(float(cells.f10_births.sum()) * meta["window_frames"] / info.frame_rate)
                ),
                "deaths": int(
                    round(float(cells.f11_deaths.sum()) * meta["window_frames"] / info.frame_rate)
                ),
                "births_in_dropped_frames": meta["births_in_dropped_frames"],
                "deaths_in_dropped_frames": meta["deaths_in_dropped_frames"],
                "seconds": round(seconds, 2),
            }
        )
        print(json.dumps(rows[-1]))

    _write_json(run / "inputs.json", inputs)
    _write_json(run / "outputs.json", outputs)
    summary = pd.DataFrame(rows)
    summary.to_csv(run / "summary.csv", index=False)
    print(summary.to_string(index=False))
    print(
        f"\ncrowd state -> {out_dir.relative_to(PROJECT_ROOT)}/"
        f"   run -> {run.relative_to(PROJECT_ROOT)}/"
    )


if __name__ == "__main__":
    main()
