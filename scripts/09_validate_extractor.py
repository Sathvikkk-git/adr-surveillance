"""Phase 8, part 2 - score the ADR extractor against your 300 human labels.

Reads annotation/gold_sample.csv (filled in by you), compares it with data/interim/adr_flags.parquet and writes:
  reports/tables/extractor_validation.json   precision, recall, F1, accuracy with 95% intervals; confusion matrix
  reports/tables/extractor_errors.csv        every false positive / false negative with its evidence; fill in `error_type`
  reports/figures/extractor_confusion.png

The gold set must not be used to tune the lexicon (record any lexicon change in DECISIONS.md).

Usage:
    python scripts/09_validate_extractor.py
    python scripts/09_validate_extractor.py --gold OTHER.csv --out-dir SOMEWHERE   (dry run; used only to test the script)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from adr import config, eda, labeling

GOLD = config.ROOT / "annotation" / "gold_sample.csv"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, default=GOLD)
    ap.add_argument("--out-dir", type=Path, default=None, help="write outputs here instead of reports/")
    args = ap.parse_args()
    tables = args.out_dir / "tables" if args.out_dir else config.TABLES
    figures = args.out_dir / "figures" if args.out_dir else config.FIGURES
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    flags_path = config.DATA_INTERIM / "adr_flags.parquet"
    mentions_path = config.DATA_INTERIM / "adr_mentions.parquet"
    if not args.gold.exists() or not flags_path.exists():
        print("STOPPED: need annotation/gold_sample.csv (scripts/08) and data/interim/adr_flags.parquet (scripts/07).")
        return 1
    gold = pd.read_csv(args.gold, dtype={"human_adr": str}, encoding="utf-8-sig").fillna("")
    try:
        labeling.read_gold(gold)
    except ValueError as e:
        print(f"STOPPED: {e}")
        return 2
    flags = pd.read_parquet(flags_path)
    res = labeling.extractor_metrics(gold, flags)
    (tables / "extractor_validation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    g = labeling.read_gold(gold).merge(flags, on=config.ID_COLUMN, validate="one_to_one")
    ment = pd.read_parquet(mentions_path, columns=[config.ID_COLUMN, "canonical_adr", "negated", "matches_condition", "sentence"])
    ment = ment[ment[config.ID_COLUMN].isin(g[config.ID_COLUMN])]
    ment["status"] = ment.apply(lambda r: "negated" if r["negated"] else ("condition" if r["matches_condition"] else "COUNTED"), axis=1)
    ev = (ment.assign(item=lambda d: "[" + d["status"] + "] " + d["canonical_adr"] + ": " + d["sentence"].str[:160])
          .groupby(config.ID_COLUMN)["item"].apply(" || ".join))
    err = g[g["human_adr"] != g["potential_adr"]].copy()
    err["error"] = err.apply(lambda r: "false positive" if r["potential_adr"] == 1 else "false negative", axis=1)
    err["extractor_evidence"] = err[config.ID_COLUMN].map(ev).fillna("(no lexicon match)")
    err["error_type"] = ""
    err[[config.ID_COLUMN, "error", "drugName", "condition", "human_adr", "human_terms", "notes", "adr_list",
         "extractor_evidence", "review", "error_type"]].sort_values("error").to_csv(
        tables / "extractor_errors.csv", index=False, encoding="utf-8-sig")

    n = res["n"]
    eda.plot_confusion(res["confusion_rows_human_0_1_cols_extractor_0_1"], figures / "extractor_confusion.png",
                       "Extractor vs human labels",
                       f"{n} unseen-text test reviews, labelled by hand. Rows: your label. Columns: the extractor's flag (potential ADR).",
                       "Human label (potential ADR)", "Extractor flag (potential ADR)")

    def fmt(m):
        return f"{m['value']:.3f} (95% CI {m['ci95_low']:.3f}-{m['ci95_high']:.3f})"
    print(f"n = {n}; humans found a potential ADR in {fmt(res['human_positive_rate'])}")
    for k in ("precision", "recall", "f1", "accuracy"):
        print(f"{k:9s} {fmt(res[k])}")
    print(f"confusion [[tn, fp], [fn, tp]] = {res['confusion_rows_human_0_1_cols_extractor_0_1']}")
    print(f"flag-everything baseline: precision {res['baseline_flag_everything']['precision']:.3f}")
    print(f"errors to categorise: {len(err)} -> {tables / 'extractor_errors.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
