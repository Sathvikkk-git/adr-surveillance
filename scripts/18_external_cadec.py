"""D45 - external check of the word list on CADEC (forum posts annotated by people, CSIRO).

Put the downloaded CADEC folder (or its zip, unzipped) anywhere under data/external/cadec/ and run:
    python scripts/18_external_cadec.py
It scores the pipeline's own word list (no changes, no tuning) and writes reports/tables/external_cadec.json.
"""
from __future__ import annotations

import json
import sys

from adr import adr_extraction as ax, config, external

ROOT = config.ROOT / "data" / "external" / "cadec"


def main() -> int:
    if not ROOT.exists() or not any(ROOT.rglob("*.ann")):
        print(f"STOPPED: no CADEC files found under {ROOT}.\nDownload CADEC (free, CSIRO Data Licence): https://data.csiro.au/collection/csiro:10948 "
              f"(DOI 10.4225/08/570FB102BDAD2), unzip it into that folder, and run this again.")
        return 2
    posts = external.load_posts(ROOT)
    if posts.empty:
        print("STOPPED: found .ann files but no matching text files (expected a `text` folder next to `original`).")
        return 2
    res = external.score(posts, ax.load_lexicon(), ax.load_negation())
    (config.TABLES / "external_cadec.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    pr, rc, f1 = res["precision"], res["recall"], res["f1"]
    print(f"CADEC: {res['n_posts']} posts, {100 * res['share_posts_with_adr']:.1f}% have a human-marked ADR")
    print(f"word list: precision {pr['value']:.3f} ({pr['ci95_low']:.3f}-{pr['ci95_high']:.3f}), recall {rc['value']:.3f} "
          f"({rc['ci95_low']:.3f}-{rc['ci95_high']:.3f}), F1 {f1['value']:.3f} ({f1['ci95_low']:.3f}-{f1['ci95_high']:.3f})")
    print(f"confusion [[tn, fp], [fn, tp]] = {res['confusion_rows_human_0_1_cols_extractor_0_1']}")
    print(f"{res['n_adr_phrases']} human-marked ADR phrases; the word list contains a term from {100 * res['phrase_coverage']:.1f}% of them")
    print(f"flag-everything baseline precision: {res['share_posts_with_adr']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
