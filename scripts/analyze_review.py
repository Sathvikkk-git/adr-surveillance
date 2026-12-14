"""Analyse one new review with the saved pipeline (Phase 12, D33).

Usage:
    python scripts/analyze_review.py --drug "Sertraline" --text "Helped my mood but I had terrible nausea and no headaches."
    python scripts/analyze_review.py --drug "Sertraline" --condition Depression --text "..."
"""

from __future__ import annotations

import argparse
import sys

from adr import config, inference


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", required=True)
    ap.add_argument("--drug", default="")
    ap.add_argument("--condition", default="Unknown")
    args = ap.parse_args()
    need = [config.MODELS / "logreg.joblib", config.MODELS / "tfidf_vectorizer.joblib", config.ADR_LEXICON]
    if any(not p.exists() for p in need):
        print("STOPPED: run scripts 05, 07 and 12 first (vectorizer, lexicon, model).")
        return 1
    print(inference.format_report(inference.analyze(args.text, args.drug, args.condition)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
