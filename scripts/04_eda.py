"""Phase 4 - exploratory data analysis (descriptive statistics and figures).

Reads data/interim/reviews_clean.parquet. Review-level statistics and plots use ONE ROW PER
REVIEW TEXT (``is_canonical``, D23/D26) across train + test combined: a review shown under both
its brand and generic name would otherwise be counted twice. The "top drugs" chart is the one
exception - it counts every drug name a review is listed under, and says so.

Writes:
  reports/tables/eda_describe.csv            count/mean/std/quartiles/skewness/kurtosis
  reports/tables/eda_summary.json            every number quoted in the captions
  reports/tables/eda_*.csv                   counts behind the figures
  reports/figures/eda_*.png                  8 figures
  reports/figures/CAPTIONS.md                one factual caption per figure, built from the numbers above

Usage:
    python scripts/04_eda.py
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from adr import config, eda
from adr.io import load_parquet

COLS = ["uniqueID", "split", "drugName", "condition", "rating", "date", "usefulCount",
        "n_words_clean", "is_canonical"]
BASIS = "one row per review text, train + test combined"


def main() -> int:
    config.ensure_dirs()
    path = config.DATA_INTERIM / "reviews_clean.parquet"
    if not path.exists():
        print(f"STOPPED: {path} not found. Run scripts/03_preprocess.py first.")
        return 1
    allrows = pd.read_parquet(path, columns=COLS)
    d = allrows[allrows["is_canonical"]].copy()
    F, T = config.FIGURES, config.TABLES
    k = config.TOP_K_CONDITIONS

    # ---- statistics ---------------------------------------------------------------
    num_cols = ["rating", "usefulCount", "n_words_clean"]
    desc = eda.describe_numeric(d, num_cols)
    desc.to_csv(T / "eda_describe.csv", index_label="column")

    rating_counts = d["rating"].value_counts().reindex(range(1, 11), fill_value=0)
    rating_counts.rename_axis("rating").rename("reviews").to_csv(T / "eda_rating_counts.csv")
    per_year = eda.reviews_per_year(d)
    per_year.rename_axis("year").rename("reviews").to_csv(T / "eda_reviews_per_year.csv")
    top_drugs = allrows["drugName"].value_counts().head(10)
    top_drugs.rename_axis("drugName").rename("reviews").to_csv(T / "eda_top_drugs.csv")
    known = d[d["condition"] != "Unknown"]
    top_cond = known["condition"].value_counts().head(10)
    top_cond.rename_axis("condition").rename("reviews").to_csv(T / "eda_top_conditions.csv")
    conds = eda.top_conditions(d, k)
    by_cond = (d[d["condition"].isin(conds)].groupby("condition")["rating"]
               .agg(n="size", mean="mean", median="median").loc[conds])
    by_cond.to_csv(T / "eda_rating_by_condition.csv")

    # ---- figures ------------------------------------------------------------------
    eda.plot_rating_distribution(d, F / "eda_rating_distribution.png", BASIS)
    eda.plot_useful_count(d, F / "eda_useful_count.png", BASIS)
    eda.plot_review_length(d, F / "eda_review_length.png", BASIS)
    eda.plot_top_categories(
        allrows, "drugName", 10, F / "eda_top_drugs.png", "Most-reviewed drug names",
        f"{len(allrows):,} review rows, train + test. A review listed under both a brand and a generic name is "
        "counted under each name.", "Number of review rows")
    eda.plot_top_categories(
        d, "condition", 10, F / "eda_top_conditions.png", "Most-reviewed conditions",
        f"{len(known):,} reviews with a known condition ({BASIS}); 'Unknown' excluded.",
        "Number of reviews", exclude=("Unknown",))
    eda.plot_reviews_per_year(d, F / "eda_reviews_per_year.png", BASIS)
    eda.plot_rating_by_condition_box(d, k, F / "eda_rating_by_condition_box.png", BASIS)
    corr = eda.plot_correlation_heatmap(d, num_cols, F / "eda_correlation_heatmap.png", BASIS)
    corr.to_csv(T / "eda_correlation.csv", index_label="column")

    # ---- numbers quoted in captions ----------------------------------------------------
    w = d["n_words_clean"]
    u = d["usefulCount"]
    off = corr.where(~(corr.index.to_series().values[:, None] == corr.columns.values[None, :]))
    pair = off.abs().stack().idxmax()
    s = {
        "rows_all": int(len(allrows)), "rows_one_per_text": int(len(d)),
        "rating_mean": float(d["rating"].mean()),
        "rating_mode": int(rating_counts.idxmax()), "rating_mode_n": int(rating_counts.max()),
        "share_rating_9_10": float(d["rating"].isin([9, 10]).mean()),
        "share_rating_1_2": float(d["rating"].isin([1, 2]).mean()),
        "useful_zero_share": float((u == 0).mean()), "useful_median": float(u.median()),
        "useful_max": int(u.max()),
        "words_median": float(w.median()), "words_p99": float(w.quantile(0.99)), "words_max": int(w.max()),
        "top_drug": [top_drugs.index[0], int(top_drugs.iloc[0])],
        "top_drug_2": [top_drugs.index[1], int(top_drugs.iloc[1])],
        "known_condition_rows": int(len(known)), "unknown_condition_rows": int((d["condition"] == "Unknown").sum()),
        "top_condition": [top_cond.index[0], int(top_cond.iloc[0])],
        "top_condition_2": [top_cond.index[1], int(top_cond.iloc[1])],
        "top_condition_share": float(top_cond.iloc[0] / len(known)),
        "busiest_year": [int(per_year.idxmax()), int(per_year.max())],
        "first_date": str(d["date"].min().date()), "last_date": str(d["date"].max().date()),
        "box_highest_mean": [by_cond["mean"].idxmax(), float(by_cond["mean"].max())],
        "box_lowest_mean": [by_cond["mean"].idxmin(), float(by_cond["mean"].min())],
        "box_conditions": conds,
        "corr_strongest_pair": [pair[0], pair[1], float(corr.loc[pair[0], pair[1]])],
        "skew_excess_kurtosis": {c: [float(desc.loc[c, "skewness"]), float(desc.loc[c, "excess_kurtosis_fisher"])]
                                 for c in num_cols},
    }
    (T / "eda_summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")

    sk = s["skew_excess_kurtosis"]
    cap = [
        "# Figure captions", "",
        "Every number below is read from `reports/tables/eda_summary.json` (written by `scripts/04_eda.py`).",
        f"Unless stated, figures use {BASIS}: {s['rows_one_per_text']:,} of {s['rows_all']:,} review rows (D23/D26).", "",
        f"- **eda_rating_distribution.png** - Reviews by rating. The most frequent rating is {s['rating_mode']} "
        f"({s['rating_mode_n']:,} reviews); {s['share_rating_9_10']:.1%} of reviews rate 9 or 10 and "
        f"{s['share_rating_1_2']:.1%} rate 1 or 2. Mean rating {s['rating_mean']:.2f}. Skewness {sk['rating'][0]:.2f}, "
        f"excess kurtosis {sk['rating'][1]:.2f}.",
        f"- **eda_useful_count.png** - Distribution of `usefulCount` on a log axis. {s['useful_zero_share']:.1%} of reviews "
        f"have 0 votes (not drawn); the median is {s['useful_median']:.0f} and the maximum {s['useful_max']:,}. "
        f"Skewness {sk['usefulCount'][0]:.2f}, excess kurtosis {sk['usefulCount'][1]:.2f}: a long right tail.",
        f"- **eda_review_length.png** - Cleaned review length in words, clipped at the 99th percentile "
        f"({s['words_p99']:.0f} words). Median {s['words_median']:.0f} words; longest review {s['words_max']:,} words. "
        f"Skewness {sk['n_words_clean'][0]:.2f}, excess kurtosis {sk['n_words_clean'][1]:.2f}.",
        f"- **eda_top_drugs.png** - Ten most-reviewed drug names across all {s['rows_all']:,} rows (a review listed under a brand "
        f"and a generic name counts under both). Most reviewed: {s['top_drug'][0]} ({s['top_drug'][1]:,}), then "
        f"{s['top_drug_2'][0]} ({s['top_drug_2'][1]:,}).",
        f"- **eda_top_conditions.png** - Ten most-reviewed conditions among {s['known_condition_rows']:,} reviews with a known "
        f"condition ({s['unknown_condition_rows']:,} `Unknown` excluded). Most reviewed: {s['top_condition'][0]} "
        f"({s['top_condition'][1]:,}, {s['top_condition_share']:.1%} of known), then {s['top_condition_2'][0]} "
        f"({s['top_condition_2'][1]:,}).",
        f"- **eda_reviews_per_year.png** - Reviews per year, {s['first_date']} to {s['last_date']} (first and last years are partial). "
        f"The busiest year is {s['busiest_year'][0]} with {s['busiest_year'][1]:,} reviews.",
        f"- **eda_rating_by_condition_box.png** - Rating distribution for the {k} most-reviewed conditions. Highest mean rating: "
        f"{s['box_highest_mean'][0]} ({s['box_highest_mean'][1]:.2f}); lowest: {s['box_lowest_mean'][0]} "
        f"({s['box_lowest_mean'][1]:.2f}). Descriptive only; whether the differences matter is tested in Phase 10 (H1).",
        f"- **eda_correlation_heatmap.png** - Spearman correlations of `rating`, `usefulCount` and `n_words_clean`. The strongest "
        f"pair is {s['corr_strongest_pair'][0]} and {s['corr_strongest_pair'][1]} (rho = {s['corr_strongest_pair'][2]:.2f}). "
        "Polarity and ADR counts are added after Phases 6 and 7. Correlation is association, not cause.",
    ]
    (F / "CAPTIONS.md").write_text("\n".join(cap) + "\n", encoding="utf-8")

    print(desc.round(3).to_string())
    print()
    print(json.dumps({k_: v for k_, v in s.items() if k_ != "skew_excess_kurtosis"}, indent=1))
    print("\nFigures:", *sorted(p.name for p in F.glob("eda_*.png")), sep="\n  ")
    return 0


if __name__ == "__main__":
    sys.exit(main())
