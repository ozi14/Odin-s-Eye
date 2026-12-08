"""Collect Step 4 / E1 results into comparison tables and check their provenance.

For every tracks folder data/interim/tracks/<detections>/<tracker>_<profile>/ this finds the
newest E1 run that scored it (by the predictions_dir in its config.yaml, not by folder name) and
the tracking run E1 read (the newest one finished before E1 started). It then checks that
  - the parquet files on disk still have that tracking run's sha256 (outputs.json),
  - neither run was made on a dirty tree,
  - every tracking run on the same detections read identical input files (inputs.json path and
    sha256), and those files are unchanged on disk,
and writes overall, frame-density and grid-density tables, provenance.json, and copies of the
scored tracking runs' records (tracking_summary.csv, tracker_settings/, env.json).

Usage: python scripts/tools/e1_compare.py <out_dir>
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

from odins_eye.utils.paths import EXPERIMENTS_DIR, PROJECT_ROOT
from odins_eye.utils.run import sha256_file

OVERALL = ["HOTA", "DetA", "AssA", "LocA", "MOTA", "IDF1", "IDSW", "FP", "FN", "IDs", "GT_IDs"]


def _mtime(path: Path) -> float:
    return path.stat().st_mtime


def collect() -> tuple[list[dict], dict]:
    """One row per tracks folder: its newest E1 run and the tracking run that E1 actually scored.

    Runs are ordered by when they were written, not by folder name. The scored tracking run is the
    newest one whose outputs.json was written before the E1 run started (config.yaml), and the
    files on disk must still have that run's hashes, so E1 provably read those bytes.
    """
    e1_runs: dict[str, list[Path]] = {}
    for cfg_path in EXPERIMENTS_DIR.glob("*_e1_*/config.yaml"):
        pred = yaml.safe_load(cfg_path.read_text()).get("predictions_dir")
        if pred and (cfg_path.parent / "metrics.csv").is_file():
            e1_runs.setdefault(pred.rstrip("/"), []).append(cfg_path.parent)

    rows, provenance = [], {}
    for pred, runs in sorted(e1_runs.items()):
        detections, name = Path(pred).parts[-2:]
        tracker, profile = name.rsplit("_", 1)
        e1 = max(runs, key=lambda p: _mtime(p / "config.yaml"))
        pattern = re.compile(rf"\d{{8}}_track_{re.escape(name)}__{re.escape(detections)}(-\d+)?")
        track_runs = [
            p
            for p in EXPERIMENTS_DIR.iterdir()
            if pattern.fullmatch(p.name)
            and (p / "outputs.json").is_file()
            and _mtime(p / "outputs.json") < _mtime(e1 / "config.yaml")
        ]
        if not track_runs:
            raise SystemExit(f"no tracking run finished before {e1.name} for {pred}")
        track = max(track_runs, key=lambda p: _mtime(p / "outputs.json"))
        outputs = json.loads((track / "outputs.json").read_text())
        for rec in outputs.values():
            if sha256_file(PROJECT_ROOT / rec["path"]) != rec["sha256"]:
                raise SystemExit(f"{rec['path']} differs from what {e1.name} scored ({track.name})")
        gits = {
            k: json.loads((run / "git.json").read_text())
            for k, run in (("track", track), ("e1", e1))
        }
        if any(g["dirty"] for g in gits.values()):
            raise SystemExit(f"{pred}: a run was made on a dirty tree: {gits}")
        provenance[pred] = {
            "e1_run": e1.name,
            "track_run": track.name,
            "track_commit": gits["track"],
            "e1_commit": gits["e1"],
            "inputs": json.loads((track / "inputs.json").read_text()),
        }
        rows.append({"detections": detections, "tracker": tracker, "profile": profile, "e1": e1})
    return rows, provenance


def check_same_inputs(provenance: dict) -> dict[str, bool]:
    """Per detection set: every tracking run read the same files, and they are still on disk."""
    by_dets: dict[str, set] = {}
    for pred, rec in provenance.items():
        dets = Path(pred).parts[-2]
        digest = tuple(sorted((s, r["path"], r["sha256"]) for s, r in rec["inputs"].items()))
        by_dets.setdefault(dets, set()).add(digest)
    same = {}
    for dets, digests in by_dets.items():
        on_disk = all(
            (PROJECT_ROOT / p).is_file() and sha256_file(PROJECT_ROOT / p) == h
            for d in digests
            for _, p, h in d
        )
        same[dets] = len(digests) == 1 and on_disk
    return same


def write_run_records(provenance: dict, out_dir: Path) -> None:
    """Copy the scored tracking runs' records: timing, tracker settings, one shared env.json."""
    summaries, envs = [], {}
    (out_dir / "tracker_settings").mkdir(parents=True, exist_ok=True)
    for pred, rec in sorted(provenance.items()):
        run = EXPERIMENTS_DIR / rec["track_run"]
        detections, name = Path(pred).parts[-2:]
        s = pd.read_csv(run / "summary.csv")
        s.insert(0, "run", name)
        s.insert(0, "detections", detections)
        summaries.append(s)
        envs[rec["track_run"]] = (run / "env.json").read_text()
        if detections != "gt":
            settings = (run / "tracker_settings.json").read_text()
            (out_dir / "tracker_settings" / f"{name}.json").write_text(settings)
    if len(set(envs.values())) != 1:
        raise SystemExit(f"tracking runs ran in different environments: {sorted(envs)}")
    pd.concat(summaries).to_csv(out_dir / "tracking_summary.csv", index=False)
    (out_dir / "env.json").write_text(next(iter(envs.values())))


def main(out_dir: Path) -> None:
    rows, provenance = collect()
    same = check_same_inputs(provenance)
    if not all(same.values()):
        raise SystemExit(f"tracking runs on the same detections read different files: {same}")

    overall, frame, grid = [], [], []
    for r in rows:
        idx = {"detections": r["detections"], "tracker": r["tracker"], "profile": r["profile"]}
        m = pd.read_csv(r["e1"] / "metrics.csv", index_col="seq").loc["COMBINED"]
        overall.append(idx | m[OVERALL].to_dict())
        for kind, sink in (("frame_density", frame), ("grid_density", grid)):
            t = pd.read_csv(r["e1"] / f"{kind}.csv")
            t = t[t["seq"] == "COMBINED"]
            for _, b in t.iterrows():
                sink.append(idx | b.drop("seq").to_dict())

    overall = pd.DataFrame(overall)
    ceiling = overall[overall["detections"] == "gt"].set_index(["tracker", "profile"])["HOTA"]
    overall["HOTA_ceiling_gt_input"] = [
        ceiling.get((t, p)) for t, p in zip(overall["tracker"], overall["profile"], strict=True)
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    overall.to_csv(out_dir / "e1_overall.csv", index=False)
    pd.DataFrame(frame).to_csv(out_dir / "e1_frame_density.csv", index=False)
    pd.DataFrame(grid).to_csv(out_dir / "e1_grid_density.csv", index=False)
    (out_dir / "provenance.json").write_text(
        json.dumps({"same_detection_files": same, "runs": provenance}, indent=2) + "\n"
    )
    write_run_records(provenance, out_dir)
    print(overall.round(2).to_string(index=False))
    for kind, data in (("frame", frame), ("grid", grid)):
        d = pd.DataFrame(data)
        d = d[d["detections"] != "gt"]
        order = list(dict.fromkeys(d["density_bin"]))  # E1 bin order, not alphabetical
        pivot = d.pivot_table(
            index="density_bin", columns=["detections", "tracker", "profile"], values="HOTA"
        )  # detections level kept: never average two detection sets
        pivot = pivot.reindex(order)
        print(f"\nHOTA by {kind} density (COMBINED)\n{pivot.round(2).to_string()}")
    print(f"\nsame detection files per detection set: {same}\nwritten to {out_dir}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT_ROOT / "docs/results/step4")
