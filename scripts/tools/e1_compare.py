"""Collect Step 4 / E1 results into comparison tables and check their provenance.

For every tracks folder data/interim/tracks/<detections>/<tracker>_<profile>/ this finds the
latest E1 run that scored it (by the predictions_dir in its config.yaml, not by folder name) and
the latest tracking run that wrote it. It then checks that
  - the parquet files E1 scored are byte-identical to the tracking run's outputs.json,
  - every tracking run on the same detections read identical input files (inputs.json sha256),
and writes overall, frame-density and grid-density tables plus provenance.json.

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


def _latest(paths: list[Path]) -> Path:
    """Newest run: date prefix first, then the same-day -2, -3, ... suffix."""

    def key(p: Path) -> tuple[str, int]:
        m = re.fullmatch(r"(\d{8})_.*?(?:-(\d+))?", p.name)
        return (m.group(1), int(m.group(2) or 1))

    return max(paths, key=key)


def collect() -> tuple[list[dict], dict]:
    e1_runs: dict[str, list[Path]] = {}
    for cfg_path in EXPERIMENTS_DIR.glob("*_e1_*/config.yaml"):
        pred = yaml.safe_load(cfg_path.read_text()).get("predictions_dir")
        if pred:
            e1_runs.setdefault(pred.rstrip("/"), []).append(cfg_path.parent)

    rows, provenance = [], {}
    for pred, runs in sorted(e1_runs.items()):
        detections, name = Path(pred).parts[-2:]
        tracker, profile = name.rsplit("_", 1)
        e1 = _latest(runs)
        pattern = re.compile(rf"\d{{8}}_track_{re.escape(name)}__{re.escape(detections)}(-\d+)?")
        track_runs = [p for p in EXPERIMENTS_DIR.iterdir() if pattern.fullmatch(p.name)]
        if not track_runs:
            raise SystemExit(f"no tracking run record for {pred}")
        track = _latest(track_runs)
        outputs = json.loads((track / "outputs.json").read_text())
        for rec in outputs.values():
            if sha256_file(PROJECT_ROOT / rec["path"]) != rec["sha256"]:
                raise SystemExit(f"{rec['path']} changed after {track.name} wrote it")
        provenance[pred] = {
            "e1_run": e1.name,
            "track_run": track.name,
            "track_commit": json.loads((track / "git.json").read_text()),
            "e1_commit": json.loads((e1 / "git.json").read_text()),
            "inputs": json.loads((track / "inputs.json").read_text()),
        }
        rows.append({"detections": detections, "tracker": tracker, "profile": profile, "e1": e1})
    return rows, provenance


def check_same_inputs(provenance: dict) -> dict[str, bool]:
    by_dets: dict[str, set] = {}
    for pred, rec in provenance.items():
        dets = Path(pred).parts[-2]
        digest = tuple(sorted((s, r["sha256"]) for s, r in rec["inputs"].items()))
        by_dets.setdefault(dets, set()).add(digest)
    return {dets: len(digests) == 1 for dets, digests in by_dets.items()}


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
    print(overall.round(2).to_string(index=False))
    for kind, data in (("frame", frame), ("grid", grid)):
        d = pd.DataFrame(data)
        d = d[d["detections"] != "gt"]
        order = list(dict.fromkeys(d["density_bin"]))  # E1 bin order, not alphabetical
        pivot = d.pivot_table(index="density_bin", columns=["tracker", "profile"], values="HOTA")
        pivot = pivot.reindex(order)
        print(f"\nHOTA by {kind} density (COMBINED)\n{pivot.round(2).to_string()}")
    print(f"\nsame detection files per detection set: {same}\nwritten to {out_dir}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else PROJECT_ROOT / "docs/results/step4")
