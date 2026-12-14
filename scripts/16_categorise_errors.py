"""Phase 8 - error categories for the extractor's mistakes on the gold set (read by hand, one decision per row).

Reads reports/tables/extractor_errors.csv (written by 09_validate_extractor.py), writes the `error_type` column back and a
count table reports/tables/extractor_error_types.csv. Re-run it after every re-run of step 09 (step 09 recreates the file).
The categories were assigned by me reading each review next to the extractor's evidence; they are judgements, not code output.
"""
from __future__ import annotations

import sys

import pandas as pd

from adr import config

FP = {  # false positives: the extractor flagged, the labeller did not
    "condition_or_history": [49949, 197006, 196510, 117437, 163788, 65979, 141642, 75656, 173216, 197949, 49791, 127660, 186969,
                             214470, 114758, 38301, 20894, 41214, 77901, 120625, 58948, 57076],
    "negation_missed": [204726, 51245, 216187],
    "other_drug_or_cause": [153688, 121434, 105480, 95814, 5534],
    "not_own_experience": [12630, 82430, 147645, 43720],
    "borderline_guideline_gap": [101667, 83598],
}
FN = {  # false negatives: the labeller found an ADR, the extractor flagged nothing
    "negation_wrong": [230252],
    "removed_from_lexicon_D37": [192131, 217080],
    "unspecific_or_narrative": [112407, 89783, 21304, 23279, 137772, 25109],
}
# every other false negative: the wording is simply not in the lexicon
DEFAULT_FN = "term_not_in_lexicon"


def main() -> int:
    p = config.TABLES / "extractor_errors.csv"
    if not p.exists():
        print("STOPPED: run scripts/09_validate_extractor.py first.")
        return 1
    e = pd.read_csv(p)
    lookup = {uid: t for t, ids in {**FP, **FN}.items() for uid in ids}
    e["error_type"] = [lookup.get(u, DEFAULT_FN if k == "false negative" else None) for u, k in zip(e["uniqueID"], e["error"])]
    unassigned = e[e["error_type"].isna()]
    if len(unassigned):
        print("STOPPED: false positives without a category:", unassigned["uniqueID"].tolist())
        return 1
    wrong = [(u, lookup[u], k) for u, k in zip(e["uniqueID"], e["error"]) if u in lookup and
             ((k == "false positive") != any(lookup[u] in d for d in [FP]))]
    assert not wrong, wrong
    e.to_csv(p, index=False)
    t = e.groupby(["error", "error_type"]).size().rename("n").reset_index().sort_values(["error", "n"], ascending=[True, False])
    t.to_csv(config.TABLES / "extractor_error_types.csv", index=False)
    print(t.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
