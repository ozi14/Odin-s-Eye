"""Render GT, tracks-1.0 or detections-1.0 as an annotated demo video (no detector needed)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from odins_eye.eval.sanity import scored_gt
from odins_eye.io.mot import read_mot_gt
from odins_eye.io.schemas import DETECTIONS_SCHEMA, TRACKS_SCHEMA, read_table
from odins_eye.utils.paths import PROJECT_ROOT
from odins_eye.utils.run import new_run_dir
from odins_eye.viz.render import RenderConfig, render_sequence


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@hydra.main(version_base=None, config_path="../configs", config_name="viz")
def main(cfg: DictConfig) -> None:
    seq_dir = PROJECT_ROOT / cfg.data.raw_dir / cfg.data.split / cfg.sequence
    if cfg.source == "gt":
        if cfg.input_path is not None:
            raise ValueError("input_path is only used for tracks or detections")
        rows = scored_gt(read_mot_gt(seq_dir))
        source_path = seq_dir / "gt" / "gt.txt"
        label = "GROUND TRUTH (annotations, not predictions)"
    elif cfg.source in {"tracks", "detections"}:
        if not cfg.input_path:
            raise ValueError("input_path is required for tracks or detections")
        source_path = PROJECT_ROOT / cfg.input_path
        schema = TRACKS_SCHEMA if cfg.source == "tracks" else DETECTIONS_SCHEMA
        rows = read_table(source_path, schema)
        label = "PREDICTED TRACKS" if cfg.source == "tracks" else "DETECTIONS (no tracking)"
    else:
        raise ValueError("source must be gt, tracks or detections")
    preview = seq_dir / "preview_source.json"
    if preview.is_file():
        label += " | COMPRESSED PREVIEW"
    synthetic = seq_dir / "synthetic_source.json"
    if synthetic.is_file():
        label = "SYNTHETIC ground truth" if cfg.source == "gt" else "SYNTHETIC injected test tracks"
        label += " (no model inference)"
    options = RenderConfig(mode=cfg.mode, **OmegaConf.to_container(cfg.render, resolve=True))
    run = new_run_dir(
        cfg.experiment.id, cfg.experiment.desc, cfg, root=PROJECT_ROOT / cfg.experiment.root
    )
    if preview.is_file():
        (run / "preview_source.json").write_text(preview.read_text())
    if synthetic.is_file():
        (run / "synthetic_source.json").write_text(synthetic.read_text())
    (run / "input.json").write_text(
        json.dumps(
            {
                "path": str(source_path.resolve()),
                "sha256": file_hash(source_path),
                "seqinfo_sha256": file_hash(seq_dir / "seqinfo.ini"),
            },
            indent=2,
        )
        + "\n"
    )
    summary = render_sequence(
        seq_dir,
        rows,
        run / "demo.mp4",
        options,
        start=cfg.start,
        end=cfg.end,
        source=label,
        snapshots=tuple(cfg.snapshots),
    )
    print(json.dumps(summary, indent=2))
    print(f"Video, frame metrics, snapshots and provenance: {run}")


if __name__ == "__main__":
    main()
