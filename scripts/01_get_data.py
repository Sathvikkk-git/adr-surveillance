"""Phase 1 — get the raw data.

Puts drugsComTrain_raw.tsv and drugsComTest_raw.tsv (or their Kaggle .csv
copies) in data/raw/ and records
their sizes and SHA-256 hashes in data/raw/MANIFEST.txt.

Order of attempts:
  1. Both TSVs already in data/raw/      -> nothing to do (safe to re-run).
  2. drugsCom_raw.zip already in data/raw/ -> extract it (manual-download route).
  3. Otherwise download the zip from the official UCI archive, then extract.

Usage:
    python scripts/01_get_data.py
"""

from __future__ import annotations

import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone

from adr import config
from adr.io import extract_tsvs, load_raw, raw_path, sha256

MANUAL_HELP = f"""
Could not download the dataset automatically.
Download it manually instead:
  1. Open {config.DATASET_URL}
     (or the dataset page: https://archive.ics.uci.edu/dataset/462/drug+review+dataset+drugs+com)
  2. Save {config.DATASET_ZIP} into: {config.DATA_RAW}
  3. Run this script again; it will extract the zip.
Alternatively, place the Kaggle CSV copies (drugsComTrain_raw.csv and
drugsComTest_raw.csv) in the same folder; the loader accepts them too.
"""


def download(url: str, dest) -> None:
    """Download ``url`` to ``dest`` via a temporary file (no half-written zip on failure)."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url} ...")
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)
    tmp.replace(dest)
    print(f"Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


def write_manifest() -> None:
    lines = [
        "source: UCI archive (.tsv) or Kaggle copy (.csv); see file names below",
        f"written: {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "",
        "file\tbytes\tsha256",
    ]
    for split in config.SPLIT_FILES:
        p = raw_path(split)
        lines.append(f"{p.name}\t{p.stat().st_size}\t{sha256(p)}")
    manifest = config.DATA_RAW / "MANIFEST.txt"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {manifest}")
    print("\n".join(lines[3:]))


def check_shapes() -> bool:
    """Load both splits and compare with the shapes observed in the original audit."""
    ok = True
    for split, expected in config.EXPECTED_SHAPES.items():
        df = load_raw(split)
        status = "OK" if df.shape == expected else f"MISMATCH (expected {expected})"
        ok &= df.shape == expected
        print(f"{split:5s} shape {df.shape}  {status}   first column: {df.columns[0]}")
    return ok


def main() -> int:
    config.ensure_dirs()
    tsvs = [raw_path(s) for s in config.SPLIT_FILES]

    if all(p.exists() for p in tsvs):
        print("Raw files already present in", config.DATA_RAW, "- skipping download.")
    else:
        zip_path = config.DATA_RAW / config.DATASET_ZIP
        if not zip_path.exists():
            try:
                download(config.DATASET_URL, zip_path)
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                print(f"Download failed: {e}")
                print(MANUAL_HELP)
                return 1
        else:
            print(f"Using existing {zip_path}")
        for p in extract_tsvs(zip_path, config.DATA_RAW):
            print(f"Extracted {p.name} ({p.stat().st_size / 1e6:.1f} MB)")

    write_manifest()
    print()
    if not check_shapes():
        print("\nShapes differ from the original audit. Stop and investigate before Phase 2 "
              "(different file version or loading difference).")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
