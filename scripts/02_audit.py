"""Phase 2 — reproducible data audit.

Runs every check in ``adr.audit`` on each available split and writes:
  reports/tables/audit_summary.json            all scalar numbers
  reports/tables/audit_top_drugs.csv           top-10 drugs per split
  reports/tables/audit_top_conditions.csv      top-10 conditions per split
  reports/tables/audit_suspicious_conditions.csv  values needing a decision
  reports/tables/audit_repeated_text_examples.csv same review under >1 drug name
  reports/tables/condition_fix_suggestions.csv    one row per label to fix (both splits)
  reports/audit_summary.md                     human-readable summary

If a split's file is missing, it is reported as NOT AVAILABLE and the script
exits with code 3 after writing what it could (so a partial audit is never
mistaken for a complete one).

Usage:
    python scripts/02_audit.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

import pandas as pd

from adr import audit, config
from adr.io import DataNotFoundError, load_raw, raw_path

# Numbers from the original Colab audit (DECISIONS.md / project plan section 8.3).
# The script compares against them so any difference is noticed immediately.
COLAB_REFERENCE = {
    "train": {"rows": 161_297, "missing_condition": 899, "exact_duplicate_rows": 0,
              "unique_drugs": 3_436, "unique_conditions_incl_missing": 885,
              "rating": (1.0, 10.0), "usefulCount": (0.0, 1291.0),
              "mean_chars": 458.73, "mean_words": 84.7},
    "test": {"rows": 53_766, "missing_condition": 295, "exact_duplicate_rows": 0},
}


def compare_with_colab(split: str, res: dict) -> list[tuple[str, object, object, str]]:
    ref = COLAB_REFERENCE[split]
    got = {
        "rows": res["rows"],
        "missing_condition": res["missing"]["condition"],
        "exact_duplicate_rows": res["duplicates"]["exact_duplicate_rows"],
        "unique_drugs": res["unique_drugs"],
        "unique_conditions_incl_missing": res["unique_conditions_incl_missing"],
        "rating": (res["numeric_ranges"]["rating"]["min"], res["numeric_ranges"]["rating"]["max"]),
        "usefulCount": (res["numeric_ranges"]["usefulCount"]["min"],
                        res["numeric_ranges"]["usefulCount"]["max"]),
        "mean_chars": res["review_length"]["characters"]["mean"],
        "mean_words": round(res["review_length"]["words"]["mean"], 1),
    }
    rows = []
    for k, expected in ref.items():
        actual = got[k]
        ok = (abs(actual - expected) < 0.01) if isinstance(expected, float) else actual == expected
        rows.append((k, expected, actual, "match" if ok else "DIFFERENT"))
    return rows


def md_table(headers: list[str], rows: list) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main() -> int:
    config.ensure_dirs()
    frames: dict[str, pd.DataFrame] = {}
    files: dict[str, str] = {}
    for split in config.SPLIT_FILES:
        try:
            frames[split] = load_raw(split)
            files[split] = raw_path(split).name
        except DataNotFoundError as e:
            print(f"WARNING: {split} split NOT AVAILABLE — {e}")

    if not frames:
        print("No raw data found. Run scripts/01_get_data.py first.")
        return 1

    results = {split: audit.audit_split(df) for split, df in frames.items()}
    for split in results:
        results[split]["source_file"] = files[split]
    if {"train", "test"} <= frames.keys():
        results["cross_split"] = audit.cross_split_overlap(frames["train"], frames["test"])
    results["generated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    results["splits_missing"] = [s for s in config.SPLIT_FILES if s not in frames]

    (config.TABLES / "audit_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    top_d, top_c, susp = [], [], []
    for split, df in frames.items():
        top_d.append(audit.top_values(df, "drugName").assign(split=split, rank=range(1, 11)))
        top_c.append(audit.top_values(df, "condition").assign(split=split, rank=range(1, 11)))
        susp.append(audit.suspicious_conditions(df).assign(split=split))
    pd.concat([audit.repeated_text_examples(df).assign(split=split) for split, df in frames.items()]
              ).to_csv(config.TABLES / "audit_repeated_text_examples.csv", index=False)
    pd.concat(top_d).to_csv(config.TABLES / "audit_top_drugs.csv", index=False)
    pd.concat(top_c).to_csv(config.TABLES / "audit_top_conditions.csv", index=False)
    susp_df = pd.concat(susp, ignore_index=True)
    # Suggestions use BOTH splits so the spelling reference is as large as possible.
    fixes = audit.condition_fix_suggestions(pd.concat(frames.values(), ignore_index=True))
    fixes.to_csv(config.TABLES / "condition_fix_suggestions.csv", index=False)
    susp_df.to_csv(config.TABLES / "audit_suspicious_conditions.csv", index=False)

    # ---- human-readable summary -------------------------------------------
    lines = ["# Data audit summary", "",
             f"Generated by `scripts/02_audit.py` on {results['generated_utc']}.", ""]
    if results["splits_missing"]:
        lines += [f"**Incomplete audit — missing split(s): {', '.join(results['splits_missing'])}.**", ""]
    hdr = ["Check"] + list(frames)
    def row(label, fn):
        return [label] + [fn(results[s]) for s in frames]
    lines += [md_table(hdr, [
        row("Source file", lambda r: r["source_file"]),
        row("Rows × columns", lambda r: f"{r['rows']:,} × {r['columns']}"),
        row("Missing `condition`", lambda r: f"{r['missing']['condition']:,}"),
        row("Missing in other columns",
            lambda r: sum(v for k, v in r["missing"].items() if k != "condition")),
        row("Exact duplicate rows", lambda r: r["duplicates"]["exact_duplicate_rows"]),
        row("Duplicate rows ignoring ID", lambda r: r["duplicates"]["exact_duplicate_rows_ignoring_id"]),
        row("Rows whose review text repeats", lambda r: f"{r['duplicates']['rows_with_repeated_review_text']:,}"),
        row("Repeated-text groups", lambda r: f"{r['repeated_text']['groups']:,}"),
        row("…of which span >1 drug name", lambda r: f"{r['repeated_text']['groups_spanning_multiple_drug_names']:,}"),
        row("…of which same drug name", lambda r: r["repeated_text"]["groups_same_drug_name"]),
        row("`uniqueID` unique", lambda r: r["uniqueID_unique"]),
        row("Unique drugs", lambda r: f"{r['unique_drugs']:,}"),
        row("Unique conditions (incl. junk)", lambda r: f"{r['unique_conditions']:,}"),
        row("Rows with HTML-fragment condition", lambda r: r["condition_html_fragment_rows"]),
        row("Rating min–max", lambda r: f"{r['numeric_ranges']['rating']['min']:g}–{r['numeric_ranges']['rating']['max']:g}"),
        row("Rating mean", lambda r: r["numeric_ranges"]["rating"]["mean"]),
        row("usefulCount min–max", lambda r: f"{r['numeric_ranges']['usefulCount']['min']:g}–{r['numeric_ranges']['usefulCount']['max']:g}"),
        row("Review chars: mean (min–max)", lambda r: f"{r['review_length']['characters']['mean']} ({r['review_length']['characters']['min']}–{r['review_length']['characters']['max']:,})"),
        row("Review words: mean (min–max)", lambda r: f"{r['review_length']['words']['mean']} ({r['review_length']['words']['min']}–{r['review_length']['words']['max']:,})"),
        row("Reviews that are just \"-\"", lambda r: r["reviews_equal_to_dash"]),
        row("Date format / unparsed", lambda r: f"`{r['date']['format']}` / {r['date']['unparsed']}"),
        row("Date range", lambda r: f"{r['date']['min_date']} – {r['date']['max_date']}"),
    ]), ""]
    lines += ["## Why review texts repeat", "",
              "Drugs.com shows one review on both the brand-name page and the generic page, so the "
              "same text appears under two drug names (same date and rating). Examples: "
              "`reports/tables/audit_repeated_text_examples.csv`. This double-counts reviews in "
              "per-drug counts and statistics; how to handle it is decided before Phase 3.", ""]
    if "cross_split" in results:
        cs = results["cross_split"]
        lines += ["## Overlap between train and test", "",
                  "Most overlapping texts are the brand/generic duplicates landing on opposite "
                  "sides of the split (same text, different drug name). A model tested on these "
                  "rows has effectively seen them in training.", "",
                  md_table(["Check", "Value"], [[k, f"{v:,}"] for k, v in cs.items()]), ""]

    lines += ["## Comparison with the original Colab audit", ""]
    for split in frames:
        lines += [f"**{split}**", "",
                  md_table(["Item", "Colab", "Now", "Result"], compare_with_colab(split, results[split])), ""]

    for split, df in frames.items():
        lines += [f"## Top 10 drugs and conditions ({split})", ""]
        d, c = audit.top_values(df, "drugName"), audit.top_values(df, "condition")
        lines += [md_table(["Rank", "Drug", "Reviews", "Condition", "Reviews"],
                           [[i + 1, d.iloc[i, 0], f"{d.iloc[i, 1]:,}", c.iloc[i, 0], f"{c.iloc[i, 1]:,}"]
                            for i in range(10)]), ""]

    lines += ["## Suspicious condition values", "",
              "Full list: `reports/tables/audit_suspicious_conditions.csv`. These need a human "
              "decision in `resources/condition_fixes.csv` before Phase 3. Combined suggestions "
              "(both splits): `reports/tables/condition_fix_suggestions.csv`.", ""]
    agg = (susp_df.groupby(["split", "reason"])
           .agg(values=("value", "count"), rows=("reviews", "sum")).reset_index())
    lines += [md_table(["Split", "Reason", "Distinct values", "Rows"], agg.values.tolist()), ""]
    trunc = susp_df[susp_df.reason != "html_fragment"].head(80)
    if len(trunc):
        lines += ["Non-HTML flags (up to 80):", "",
                  md_table(["Split", "Value", "Reason", "Suggested value", "Rows"],
                           trunc[["split", "value", "reason", "suggested_value", "reviews"]].values.tolist()), ""]

    (config.REPORTS / "audit_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {config.TABLES / 'audit_summary.json'} and {config.REPORTS / 'audit_summary.md'}")
    return 3 if results["splits_missing"] else 0


if __name__ == "__main__":
    sys.exit(main())
