"""Read and write crowd_state-1.0 / crowd_global-1.0 Parquet files (ADR-006)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from odins_eye.crowd_state.encoder import FEATURES, GLOBAL_FEATURES, MASKS
from odins_eye.io.schemas import SCHEMA_KEY, SchemaError

META_KEY = b"odins_eye.crowd_meta"
CELL_FORMAT, GLOBAL_FORMAT = "crowd_state-1.0", "crowd_global-1.0"

_KEYS = [
    ("video_id", pa.string()),
    ("source", pa.string()),
    ("config_hash", pa.string()),
    ("window_id", pa.int32()),
    ("frame_start", pa.int32()),
    ("frame_end", pa.int32()),
    ("t_start_s", pa.float32()),
    ("t_end_s", pa.float32()),
]
CELL_SCHEMA = pa.schema(
    [pa.field(n, t, nullable=False) for n, t in _KEYS]
    + [pa.field(n, pa.int16(), nullable=False) for n in ("cell_id", "row", "col")]
    + [pa.field(n, pa.bool_(), nullable=False) for n in MASKS]
    + [pa.field(n, pa.int16(), nullable=False) for n in ("n_tracks", "n_velocity", "n_moving")]
    + [pa.field("h_median", pa.float32(), nullable=False)]
    + [pa.field(n, pa.float32(), nullable=False) for n in FEATURES],
    metadata={SCHEMA_KEY: CELL_FORMAT.encode()},
)
GLOBAL_SCHEMA = pa.schema(
    [pa.field(n, t, nullable=False) for n, t in _KEYS]
    + [pa.field(n, pa.float32()) for n in GLOBAL_FEATURES],  # NaN where undefined (ADR-006)
    metadata={SCHEMA_KEY: GLOBAL_FORMAT.encode()},
)


def _write(df: pd.DataFrame, schema: pa.Schema, meta: dict, path: Path) -> Path:
    try:
        table = pa.Table.from_pandas(df[schema.names], schema=schema, preserve_index=False)
    except (KeyError, pa.ArrowInvalid, pa.ArrowTypeError) as exc:
        raise SchemaError(f"cannot write {schema.metadata[SCHEMA_KEY].decode()}: {exc}") from exc
    table = table.replace_schema_metadata(
        {**schema.metadata, META_KEY: json.dumps(meta, sort_keys=True, default=str).encode()}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)
    return path


def write_crowd_state(
    cells: pd.DataFrame, glob: pd.DataFrame, meta: dict, out_dir: str | Path, seq: str
) -> tuple[Path, Path]:
    """Write `<seq>.parquet` (cells) and `<seq>_global.parquet` into out_dir."""
    out_dir = Path(out_dir)
    return (
        _write(cells, CELL_SCHEMA, meta, out_dir / f"{seq}.parquet"),
        _write(glob, GLOBAL_SCHEMA, meta, out_dir / f"{seq}_global.parquet"),
    )


def read_crowd_state(path: str | Path, kind: str = "cells") -> tuple[pd.DataFrame, dict]:
    """Read one crowd-state file, check its format, return (table, metadata)."""
    schema = CELL_SCHEMA if kind == "cells" else GLOBAL_SCHEMA
    table = pq.read_table(path)
    md = table.schema.metadata or {}
    if md.get(SCHEMA_KEY) != schema.metadata[SCHEMA_KEY]:
        got = md.get(SCHEMA_KEY, b"<none>").decode()
        raise SchemaError(
            f"{path}: format {got!r}, expected {schema.metadata[SCHEMA_KEY].decode()!r}"
        )
    if not table.schema.equals(schema, check_metadata=False):
        raise SchemaError(f"{path}: schema mismatch")
    return table.to_pandas(), json.loads(md[META_KEY])
