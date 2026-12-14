"""Phase 3 - preprocessing.

Loads the raw train and test splits, applies the hand-approved condition fixes, builds the
two cleaned text versions (D8), extracts doses (D5), tags repeated review texts (D23) and
writes one table every later stage reads:

  data/interim/reviews_clean.parquet
  reports/tables/preprocess_summary.json

Stops with an error if resources/condition_fixes.csv still has unapproved rows (D24).

Usage:
    python scripts/03_preprocess.py
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from adr import config, preprocessing
from adr.io import DataNotFoundError, load_raw, save_parquet


def main() -> int:
    config.ensure_dirs()
    fixes = pd.read_csv(config.RESOURCES / "condition_fixes.csv", encoding="utf-8")
    frames, raws = [], {}
    try:
        for split in ("train", "test"):
            raws[split] = load_raw(split)
            frames.append(preprocessing.preprocess(raws[split], split, fixes))
    except (DataNotFoundError, preprocessing.ConditionFixesNotApproved) as exc:
        print(f"STOPPED: {exc}")
        return 1

    df = preprocessing.add_text_groups(pd.concat(frames, ignore_index=True))
    expected = sum(len(r) for r in raws.values())
    assert len(df) == expected, f"row count changed: {len(df)} != {expected}"
    save_parquet(df, config.DATA_INTERIM / "reviews_clean.parquet")

    summary: dict = {"rows_total": int(len(df)), "splits": {}}
    for split, part in df.groupby("split"):
        raw = raws[split]
        changed = (part["condition"].fillna("") != part["condition_raw"].fillna(""))
        was_missing = part["condition_raw"].isna()
        summary["splits"][split] = {
            "rows": int(len(part)),
            "condition_changed_by_fixes_or_html": int((changed & ~was_missing).sum()),
            "condition_missing_filled_unknown": int(was_missing.sum()),
            "condition_unknown_total": int((part["condition"] == preprocessing.UNKNOWN).sum()),
            "ve_fallback_fired": int(part["ve_fallback"].sum()),
            "empty_review_clean": int(part["is_empty_clean"].sum()),
            "rows_with_dose_mention": int((part["dose_mentions"] != "").sum()),
            "dates_unparsed": int(part["date"].isna().sum()),
            "raw_rows": int(len(raw)),
        }
    test = df[df["split"] == "test"]
    summary["text_groups"] = {
        "distinct_texts": int(df["text_group_id"].nunique()),
        "canonical_rows_all_data": int(df["is_canonical"].sum()),
        "canonical_rows_train": int((df["is_canonical_in_split"] & (df["split"] == "train")).sum()),
        "canonical_rows_test": int((df["is_canonical_in_split"] & (df["split"] == "test")).sum()),
        "test_rows_text_in_train": int(test["text_in_train"].sum()),
        "unseen_text_test_rows": int((~test["text_in_train"]).sum()),
        "unseen_text_test_rows_canonical": int(
            ((~test["text_in_train"]) & test["is_canonical_in_split"]).sum()),
    }
    out = config.TABLES / "preprocess_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print("\n5 random before / after examples (seed %d):" % config.RANDOM_STATE)
    for _, r in df.sample(5, random_state=config.RANDOM_STATE).iterrows():
        print(f"- [{r['split']} #{r['uniqueID']}] condition: {r['condition_raw']!r} -> {r['condition']!r}")
        print(f"    raw   : {r['review'][:140]!r}")
        print(f"    light : {r['review_light'][:140]!r}")
        print(f"    clean : {r['review_clean'][:140]!r}")
        print(f"    doses : {r['dose_mentions']!r}")
    print(f"\nWrote {config.DATA_INTERIM / 'reviews_clean.parquet'} and {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
