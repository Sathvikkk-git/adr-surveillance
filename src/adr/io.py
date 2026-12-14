"""Small loading/saving helpers.

Why a separate module: analysis functions elsewhere stay *pure*
(DataFrame in -> DataFrame out), which makes them easy to test. Everything that
touches the disk is concentrated here and in ``scripts/``.
"""

from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path

import pandas as pd

from adr import config


class DataNotFoundError(FileNotFoundError):
    """Raised when a raw file is missing, with instructions to fix it."""


def raw_path(split: str) -> Path:
    """Return the raw file for ``split`` ("train" or "test").

    Uses the UCI ``.tsv`` if present, otherwise the Kaggle ``.csv`` copy (D20).
    If neither exists, returns the ``.tsv`` path (so error messages name it).
    """
    if split not in config.SPLIT_CANDIDATES:
        raise ValueError(f"split must be one of {sorted(config.SPLIT_CANDIDATES)}, got {split!r}")
    for name in config.SPLIT_CANDIDATES[split]:
        p = config.DATA_RAW / name
        if p.exists():
            return p
    return config.DATA_RAW / config.SPLIT_FILES[split]


def load_raw(split: str, path: Path | None = None) -> pd.DataFrame:
    """Load one raw split and rename ``Unnamed: 0`` to ``uniqueID``.

    The rename happens here, at the single entry point for raw data, so every
    later stage sees the same documented column name (decision D2). The ID is
    kept as a join key, never used as a model feature.

    Args:
        split: "train" or "test".
        path: optional explicit file path (used by tests); defaults to data/raw/.
    """
    path = Path(path) if path is not None else raw_path(split)
    if not path.exists():
        raise DataNotFoundError(
            f"{path} not found. Run `python scripts/01_get_data.py` first "
            f"(or place {path.name} or its .csv copy in {path.parent})."
        )
    sep = config.SEPARATORS.get(path.suffix.lower())
    if sep is None:
        raise ValueError(f"Unsupported raw file type {path.suffix!r}; expected .tsv or .csv")
    df = pd.read_csv(path, sep=sep)
    if config.RAW_ID_COLUMN in df.columns:
        df = df.rename(columns={config.RAW_ID_COLUMN: config.ID_COLUMN})
    missing = [c for c in config.EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path.name}: expected columns missing: {missing}; got {list(df.columns)}")
    return df[config.EXPECTED_COLUMNS]


def sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 fingerprint of a file.

    Recorded in data/raw/MANIFEST.txt so anyone can check they analysed the
    exact same files.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_tsvs(zip_path: Path, dest: Path, names: list[str] | None = None) -> list[Path]:
    """Extract only the named TSV files from the dataset zip into ``dest``.

    Members are matched by file name and written by file name only, so a
    malicious or oddly structured zip cannot write outside ``dest``.
    """
    names = names or list(config.SPLIT_FILES.values())
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with zipfile.ZipFile(zip_path) as zf:
        by_name = {Path(m).name: m for m in zf.namelist() if not m.endswith("/")}
        missing = [n for n in names if n not in by_name]
        if missing:
            raise ValueError(f"{zip_path} does not contain {missing}; it has {sorted(by_name)}")
        for name in names:
            out = dest / name
            with zf.open(by_name[name]) as src, open(out, "wb") as dst:
                for chunk in iter(lambda: src.read(1 << 20), b""):
                    dst.write(chunk)
            written.append(out)
    return written


def save_parquet(df: pd.DataFrame, path: Path) -> Path:
    """Write ``df`` to Parquet, creating parent folders.

    Parquet (not CSV) keeps data types and handles commas/newlines inside
    review text safely.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def load_parquet(path: Path) -> pd.DataFrame:
    """Read a Parquet file written by :func:`save_parquet`."""
    return pd.read_parquet(path)


def load_merged() -> pd.DataFrame:
    """Join clean reviews + sentiment + ADR flags on ``uniqueID``.

    Joining by ID (never by row position) keeps rows aligned even if a stage reorders them.
    ``validate="one_to_one"`` stops silently duplicated or lost rows.
    """
    clean = pd.read_parquet(config.DATA_INTERIM / "reviews_clean.parquet")
    sent = pd.read_parquet(config.DATA_INTERIM / "sentiment.parquet")
    flags = pd.read_parquet(config.DATA_INTERIM / "adr_flags.parquet")
    m = clean.merge(sent, on=config.ID_COLUMN, how="left", validate="one_to_one")
    m = m.merge(flags, on=config.ID_COLUMN, how="left", validate="one_to_one")
    if len(m) != len(clean):
        raise AssertionError("merge changed the number of rows")
    return m
