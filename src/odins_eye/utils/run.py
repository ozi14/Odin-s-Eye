"""Experiment folders: experiments/YYYYMMDD_<id>_<desc>/ with config and git state."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from odins_eye.utils.paths import EXPERIMENTS_DIR, PROJECT_ROOT


def sha256_file(path: str | Path) -> str:
    """Hex sha256 of a file, read in 1 MiB chunks (pins the exact inputs of a run)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state() -> dict:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def new_run_dir(
    exp_id: str, desc: str, cfg: DictConfig | None = None, *, root: str | Path = EXPERIMENTS_DIR
) -> Path:
    """Create a fresh run folder under root; a same-day rerun gets a -2, -3, ... suffix."""
    base = Path(root) / f"{dt.date.today():%Y%m%d}_{exp_id}_{desc}"
    path, n = base, 2
    while path.exists():
        path, n = base.with_name(f"{base.name}-{n}"), n + 1
    path.mkdir(parents=True)
    (path / "git.json").write_text(json.dumps(git_state(), indent=2) + "\n")
    if cfg is not None:
        (path / "config.yaml").write_text(OmegaConf.to_yaml(cfg, resolve=True))
    return path
