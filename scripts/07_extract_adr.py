"""Phase 7 - lexicon-based potential-ADR extraction with negation and condition rules (D10, D12).

Writes:
  data/interim/adr_mentions.parquet            every mention, with its evidence sentence (long table)
  data/interim/adr_flags.parquet               one row per review: counts, potential_adr, adr_list
  reports/tables/adr_top_terms.csv             potential-ADR counts per canonical ADR (one row per text)
  reports/tables/adr_by_drug_top.csv           top-20 drugs: their 5 most frequent ADRs, count and rate per 100 reviews
  reports/tables/adr_summary.json              lexicon status, share flagged per split, negation rate
  reports/tables/adr_lexicon_usage.csv         per lexicon row: how often it matched (for the human review)
  reports/tables/adr_lexicon_review.csv        per canonical ADR: counts and 4 example sentences (for the human review)

A DRAFT lexicon is refused unless --draft is given. With --draft the outputs are PREVIEW ONLY and the
summary says so: they exist to help the human review of the lexicon, and must not be quoted as results.

Usage:
    python scripts/07_extract_adr.py --draft      # before the lexicon review
    python scripts/07_extract_adr.py              # after status = APPROVED
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import pandas as pd

from adr import adr_extraction as ax
from adr import config
from adr.io import save_parquet

COLS = ["uniqueID", "split", "drugName", "condition", "review_light", "is_canonical", "is_canonical_in_split"]


def pct(x: float) -> float:
    return round(100 * float(x), 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", action="store_true", help="also use DRAFT lexicon rows (preview only)")
    args = ap.parse_args()
    config.ensure_dirs()
    src = config.DATA_INTERIM / "reviews_clean.parquet"
    if not src.exists():
        print(f"STOPPED: {src} not found. Run scripts/03_preprocess.py first.")
        return 1
    statuses = ("APPROVED", "DRAFT") if args.draft else ("APPROVED",)
    try:
        lex = ax.load_lexicon(config.ADR_LEXICON, statuses=statuses)
    except ax.LexiconNotApproved as e:
        print(f"STOPPED: {e}\nReview resources/adr_lexicon_approved.csv, then set status to APPROVED "
              f"(or run with --draft for a preview).")
        return 2
    neg = ax.load_negation()

    t0 = time.time()
    df = pd.read_parquet(src, columns=COLS)
    mentions, flags = ax.extract_frame(df, lex, neg)
    save_parquet(mentions, config.DATA_INTERIM / "adr_mentions.parquet")
    save_parquet(flags, config.DATA_INTERIM / "adr_flags.parquet")
    print(f"extracted in {time.time() - t0:.0f}s: {len(mentions):,} mentions in {mentions['uniqueID'].nunique():,} reviews")

    m = df.merge(flags, on=config.ID_COLUMN, how="left", validate="one_to_one")
    assert len(m) == len(df) and m["potential_adr"].notna().all()
    counted = mentions[~mentions["negated"] & ~mentions["matches_condition"]]
    mm = mentions.merge(df[[config.ID_COLUMN, "split", "is_canonical"]], on=config.ID_COLUMN)
    mm_c = mm[mm["is_canonical"]]                                  # one row per text (D26)
    counted_c = mm_c[~mm_c["negated"] & ~mm_c["matches_condition"]]
    one = m[m["is_canonical"]]

    # ---- top terms (one row per text) ----------------------------------------------------
    per_text = counted_c.drop_duplicates([config.ID_COLUMN, "canonical_adr"])
    top = (per_text.groupby(["canonical_adr", "body_system"]).size().rename("n_reviews").reset_index()
           .sort_values("n_reviews", ascending=False))
    top["per_100_reviews"] = (100 * top["n_reviews"] / len(one)).round(2)
    top.to_csv(config.TABLES / "adr_top_terms.csv", index=False)

    # ---- top-20 drugs (all rows: a review shown under two drug names counts for both, as in D28) -----
    per_row = counted.drop_duplicates([config.ID_COLUMN, "canonical_adr"]).merge(
        df[[config.ID_COLUMN, "drugName"]], on=config.ID_COLUMN, suffixes=("_m", ""))
    n_by_drug = df["drugName"].value_counts()
    rows = []
    for drug in n_by_drug.head(20).index:
        sub = per_row[per_row["drugName"] == drug]["canonical_adr"].value_counts().head(5)
        for rank, (adr, n) in enumerate(sub.items(), 1):
            rows.append({"drugName": drug, "n_reviews_of_drug": int(n_by_drug[drug]), "rank": rank,
                         "canonical_adr": adr, "n_reviews_with_adr": int(n),
                         "per_100_reviews_of_drug": round(100 * n / n_by_drug[drug], 2)})
    pd.DataFrame(rows).to_csv(config.TABLES / "adr_by_drug_top.csv", index=False)

    # ---- summary ---------------------------------------------------------------------------
    def share(frame):
        return {"reviews": int(len(frame)), "flagged": int(frame["potential_adr"].sum()),
                "share_flagged_pct": pct(frame["potential_adr"].mean())}

    summary = {
        "lexicon_statuses_used": list(statuses),
        "PREVIEW_ONLY_lexicon_not_reviewed": bool(args.draft),
        "lexicon_rows": lex.n_rows,
        "canonical_adrs_in_lexicon": len({e.canonical for e in lex.groups.values()}),
        "negation_window_words": config.NEGATION_WINDOW,
        "mentions_total": int(len(mentions)),
        "mentions_one_row_per_text": int(len(mm_c)),
        "share_mentions_negated_pct": pct(mm_c["negated"].mean()),
        "share_mentions_condition_overlap_pct": pct((~mm_c["negated"] & mm_c["matches_condition"]).mean()),
        "share_mentions_counted_pct": pct((~mm_c["negated"] & ~mm_c["matches_condition"]).mean()),
        "flagged_one_row_per_text": share(one),
        "flagged_train_one_row_per_text_in_split": share(m[(m["split"] == "train") & m["is_canonical_in_split"]]),
        "flagged_test_one_row_per_text_in_split": share(m[(m["split"] == "test") & m["is_canonical_in_split"]]),
        "flagged_all_rows": share(m),
        "canonical_adrs_with_zero_counted_reviews": sorted(
            {e.canonical for e in lex.groups.values()} - set(per_text["canonical_adr"])),
    }
    (config.TABLES / "adr_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ---- material for the human review of the lexicon -------------------------------------------
    usage = (mm_c.groupby("surface_form").agg(canonical_adr=("canonical_adr", "first"), n_mentions=("uniqueID", "size"),
                                              share_negated=("negated", "mean"),
                                              share_condition_overlap=("matches_condition", "mean"))
             .round(3).reset_index())
    allrows = pd.read_csv(config.ADR_LEXICON, dtype=str).fillna("")
    allrows = allrows[allrows["status"].str.upper().isin(statuses)]
    allrows["surface_form"] = allrows["surface_form"].str.lower()
    usage = allrows[["surface_form", "canonical_adr", "body_system", "status"]].merge(
        usage.drop(columns="canonical_adr"), on="surface_form", how="left")
    usage["n_mentions"] = usage["n_mentions"].fillna(0).astype(int)
    usage.sort_values(["canonical_adr", "n_mentions"], ascending=[True, False]).to_csv(
        config.TABLES / "adr_lexicon_usage.csv", index=False)

    ex_rows = []
    for adr, g in mm_c.groupby("canonical_adr"):
        c = g[~g["negated"] & ~g["matches_condition"]]
        sample = c.sample(min(4, len(c)), random_state=config.RANDOM_STATE) if len(c) else c
        ex_rows.append({"canonical_adr": adr, "body_system": g["body_system"].iloc[0], "n_mentions": len(g),
                        "n_reviews_counted": c["uniqueID"].nunique(), "share_negated": round(g["negated"].mean(), 3),
                        "share_condition_overlap": round(g["matches_condition"].mean(), 3),
                        **{f"example_{i + 1}": (f"[{r.surface_form}] " + r.sentence[:200]) for i, r in enumerate(sample.itertuples())}})
    pd.DataFrame(ex_rows).sort_values("n_reviews_counted", ascending=False).to_csv(
        config.TABLES / "adr_lexicon_review.csv", index=False, encoding="utf-8")

    # ---- print ----------------------------------------------------------------------------
    print(json.dumps(summary, indent=2))
    print("\nTop 20 potential ADRs (one row per text):")
    print(top.head(20).to_string(index=False))
    for title, sel in [("negated", mm_c["negated"]), ("condition overlap", ~mm_c["negated"] & mm_c["matches_condition"])]:
        print(f"\n--- 10 random {title} mentions ---")
        for r in mm_c[sel].sample(10, random_state=config.RANDOM_STATE).itertuples():
            print(f"[{r.canonical_adr} <- {r.surface_form!r}; condition={r.condition!r}] {r.sentence[:200]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
