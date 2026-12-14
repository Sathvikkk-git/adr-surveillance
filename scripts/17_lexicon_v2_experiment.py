"""D43 experiment: does a bigger word list (v2: +23 terms mined from TRAINING reviews only) score better on the gold set?

Scores the v1 list (the one the pipeline uses) and the v2 list on the 300 labelled reviews and writes
reports/tables/lexicon_v2_experiment.json. It does NOT change the pipeline's flags. Adopting v2 would mean re-running steps 07-15.
"""
from __future__ import annotations

import ast
import json
import re
import sys

import pandas as pd

from adr import adr_extraction as ax, config, labeling

SRC = (config.ROOT / "scripts" / "07_extract_adr.py").read_text(encoding="utf-8")
COLS = ast.literal_eval(re.search(r"^COLS\s*=\s*(\[.*?\])", SRC, re.S | re.M).group(1))
LISTS = {"v1": config.RESOURCES / "adr_lexicon_approved_v1.csv", "v2": config.RESOURCES / "adr_lexicon_approved_v2_experiment.csv"}


def main() -> int:
    gold = labeling.read_gold(pd.read_csv(config.ANNOTATION / "gold_sample.csv", dtype={"human_adr": str}, encoding="utf-8-sig").fillna(""))
    df = pd.read_parquet(config.DATA_INTERIM / "reviews_clean.parquet", columns=COLS)
    df = df[df[config.ID_COLUMN].isin(gold[config.ID_COLUMN])]
    neg, out = ax.load_negation(), {}
    for name, path in LISTS.items():
        lex = ax.load_lexicon(path)
        _, flags = ax.extract_frame(df, lex, neg)
        out[name] = labeling.extractor_metrics(gold, flags)
        out[name]["rows_in_list"] = int(len(pd.read_csv(path)))
        r = out[name]
        print(f"{name}: precision {r['precision']['value']:.3f}, recall {r['recall']['value']:.3f}, F1 {r['f1']['value']:.3f} "
              f"({r['f1']['ci95_low']:.3f}-{r['f1']['ci95_high']:.3f}), confusion {r['confusion_rows_human_0_1_cols_extractor_0_1']}")
    (config.TABLES / "lexicon_v2_experiment.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
