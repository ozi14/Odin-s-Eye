"""Step 7 (E2): how accurately is crowd state measured from predicted tracks? (ADR-006, Q2)

Usage
    python scripts/92_e2.py

Inputs: crowd_state-1.0 files from scripts/40_crowd_state.py (GT and every tracker, per tag).
Every input must match, by sha256, an output of a clean crowd-state run; the run record lists them.

Outputs: experiments/<date>_e2_mot20/
    e2_counts.csv        per tag, tracker, sequence (+ COMBINED), GT cell bin: f0 MAE, bias,
                         |error| quantiles
    e2_windows.csv       per GT people-per-frame bin: total_count MAE, bias, relative error
    e2_flow.csv          GT-moving cells: coverage, angle error, speed error
    e2_features.csv      f4-f9 where both masks hold: MAE and mask agreement
    e2_births_deaths.csv fragmentation diagnostic
    e2_tau_check.csv     share of GT static persons (class 7) and pedestrians labelled stationary
    inputs.json, config.yaml, git.json, env.json
"""

from __future__ import annotations

import json
from pathlib import Path

import hydra
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from odins_eye.crowd_state.encoder import CrowdStateConfig, track_windows
from odins_eye.crowd_state.io import read_crowd_state
from odins_eye.eval.crowd_state_error import (
    births_deaths_table,
    count_table,
    feature_table,
    flow_table,
    pair_cells,
    window_count_table,
)
from odins_eye.io.mot import read_mot_gt
from odins_eye.io.seqinfo import read_seqinfo
from odins_eye.utils.env import runtime_info
from odins_eye.utils.paths import PROJECT_ROOT
from odins_eye.utils.run import git_state, new_run_dir, sha256_file


def _producers() -> dict[str, dict]:
    """sha256 -> the crowd-state run that wrote that file (from its outputs.json and git.json)."""
    out = {}
    for run in sorted((PROJECT_ROOT / "experiments").glob("*_crowd_*")):
        outputs, git = run / "outputs.json", run / "git.json"
        if not outputs.exists():
            continue
        state = json.loads(git.read_text())
        for files in json.loads(outputs.read_text()).values():
            for rec in files.values():
                out[rec["sha256"]] = {
                    "run": run.name,
                    "commit": state["commit"],
                    "dirty": state["dirty"],
                }
    return out


def _load(folder: Path, seqs, producers, record) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    cells, globs, meta = [], [], None
    for seq in seqs:
        for kind, name in (("cells", f"{seq}.parquet"), ("global", f"{seq}_global.parquet")):
            path = folder / name
            sha = sha256_file(path)
            made_by = producers.get(sha)
            if made_by is None or made_by["dirty"]:
                raise SystemExit(f"{path}: not the output of a clean crowd-state run ({made_by})")
            record[str(path.relative_to(PROJECT_ROOT))] = {"sha256": sha, **made_by}
            df, meta = read_crowd_state(path, kind)
            (cells if kind == "cells" else globs).append(df)
    return pd.concat(cells, ignore_index=True), pd.concat(globs, ignore_index=True), meta


def _tag_rows(df: pd.DataFrame, tag: str, detections: str, tracker: str) -> pd.DataFrame:
    df = df.reset_index(drop=isinstance(df.index, pd.RangeIndex))
    df.insert(0, "tracker", tracker)
    df.insert(0, "detections", detections)
    df.insert(0, "tag", tag)
    return df


def tau_check(cfg: DictConfig, base: dict) -> pd.DataFrame:
    """Share of GT track-windows (with a velocity) labelled stationary, per class and tau."""
    rows = []
    for seq in cfg.data.sequences:
        seq_dir = PROJECT_ROOT / cfg.data.raw_dir / cfg.data.split / seq
        info = read_seqinfo(seq_dir)
        gt = read_mot_gt(seq_dir, anchor=cfg.data.anchor)
        gt = gt[gt["mot_class"].isin([1, 7])]
        cls = gt.groupby("track_id")["mot_class"].first()  # one class per MOT20 identity
        for tau in cfg.tau_check:
            cs = CrowdStateConfig(
                grid=base["grid"],
                window_s=base["window_s"],
                min_velocity_frames=base["min_velocity_frames"],
                stationary_heights_per_s=float(tau),
            )
            tw = track_windows(gt, info, cs)
            tw = tw[tw["has_velocity"]]
            tw = tw.assign(mot_class=tw["track_id"].map(cls).to_numpy())
            for c, g in tw.groupby("mot_class"):
                rows.append(
                    {
                        "seq": seq,
                        "mot_class": int(c),
                        "tau": float(tau),
                        "track_windows": len(g),
                        "stationary_share": float((~g["moving"].astype(bool)).mean()),
                    }
                )
    return pd.DataFrame(rows)


@hydra.main(version_base=None, config_path="../configs", config_name="e2")
def main(cfg: DictConfig) -> None:
    if git_state()["dirty"] and not cfg.allow_dirty:
        raise SystemExit("Uncommitted changes: commit first (or allow_dirty=true for a smoke run).")
    crowd_dir = PROJECT_ROOT / cfg.crowd_dir
    producers = _producers()
    seqs = list(cfg.data.sequences)
    inputs: dict = {}
    names = ("counts", "windows", "flow", "features", "births_deaths")
    tables: dict[str, list[pd.DataFrame]] = {k: [] for k in names}
    main_meta = None
    for spec in cfg.runs:
        gt_cells, gt_glob, gt_meta = _load(crowd_dir / spec.tag / "gt", seqs, producers, inputs)
        main_meta = main_meta or gt_meta
        edges = list(spec.cell_edges)
        detections = spec.get("detections", cfg.detections)
        for tracker in spec.trackers:
            folder = crowd_dir / spec.tag / detections / tracker
            cells, glob, meta = _load(folder, seqs, producers, inputs)
            if meta["config_hash"] != gt_meta["config_hash"]:
                raise SystemExit(f"{folder}: config differs from the GT crowd state")
            pairs = pair_cells(gt_cells, cells)
            tau = meta["stationary_heights_per_s"]
            for key, table in (
                ("counts", count_table(pairs, edges)),
                ("windows", window_count_table(gt_glob, glob, list(cfg.frame_edges))),
                ("flow", flow_table(pairs, edges, tau)),
                ("features", feature_table(pairs, edges)),
                ("births_deaths", births_deaths_table(gt_cells, cells)),
            ):
                tables[key].append(_tag_rows(table, spec.tag, detections, tracker))
            print(f"{spec.tag} {detections}/{tracker}: {len(pairs):,} cell pairs")

    run = new_run_dir(cfg.experiment.id, "mot20", cfg)
    (run / "env.json").write_text(json.dumps(runtime_info(), indent=2, default=str) + "\n")
    (run / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")
    for key, parts in tables.items():
        pd.concat(parts, ignore_index=True).to_csv(run / f"e2_{key}.csv", index=False)
    tau_check(cfg, main_meta).to_csv(run / "e2_tau_check.csv", index=False)
    print(f"\nE2 tables -> {run.relative_to(PROJECT_ROOT)}/")
    print(OmegaConf.to_yaml(cfg.runs))


if __name__ == "__main__":
    main()
