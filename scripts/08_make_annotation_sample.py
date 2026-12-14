"""Phase 8, part 1 - write the blind annotation file annotation/gold_sample.csv.

300 reviews drawn at random from the unseen-text test rows (D23/D26). The file shows the drug,
the condition and the review text only: no extractor output, no rating (so nothing can anchor you).

It will NOT overwrite an existing file, because that file holds your labels. Use --force only to
start again from scratch.

Usage:
    python scripts/08_make_annotation_sample.py
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from adr import config, labeling

OUT = config.ROOT / "annotation" / "gold_sample.csv"
COLS = ["uniqueID", "split", "drugName", "condition", "review", "text_in_train", "is_canonical_in_split",
        "is_empty_clean"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite an existing annotation file")
    args = ap.parse_args()
    if OUT.exists() and not args.force:
        print(f"STOPPED: {OUT} already exists and may contain your labels. Use --force to overwrite it.")
        return 1
    src = config.DATA_INTERIM / "reviews_clean.parquet"
    if not src.exists():
        print(f"STOPPED: {src} not found. Run scripts/03_preprocess.py first.")
        return 1
    df = pd.read_parquet(src, columns=COLS)
    pool = labeling.eligible_rows(df)
    sample = labeling.make_annotation_sample(df)
    assert len(sample) == config.GOLD_SAMPLE_SIZE and sample["uniqueID"].is_unique
    assert set(sample["uniqueID"]) <= set(pool["uniqueID"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(OUT, index=False, encoding="utf-8-sig")        # utf-8-sig so Excel reads it correctly
    words = sample["review"].str.split().str.len()
    print(f"eligible unseen-text test reviews: {len(pool):,}")
    print(f"wrote {len(sample)} reviews to {OUT}")
    print(f"review length in the sample: median {words.median():.0f} words, max {words.max()}; "
          f"about {words.sum() / 200 / 60:.1f} hours of reading at 200 words/minute")
    return 0


if __name__ == "__main__":
    sys.exit(main())
