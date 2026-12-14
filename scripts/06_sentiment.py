"""Phase 6 - TextBlob sentiment and its validation against the star rating.

Scores every review (polarity, subjectivity, category) from ``review_light`` and checks how
trustworthy the score is. Statistics use one row per review text (``is_canonical``, D26/D28).

Writes:
  data/interim/sentiment.parquet               uniqueID, polarity, subjectivity, sentiment_cat (all rows)
  reports/tables/sentiment_vs_rating.csv       per rating 1-10: n, mean/median polarity, category shares
  reports/tables/sentiment_summary.json        Spearman correlation, category counts, monotonicity check
  reports/tables/sentiment_disagreements.csv   20 high-rating/negative + 20 low-rating/positive reviews to read
  reports/figures/sentiment_by_rating.png      box plot of polarity per rating

Sentiment is never used as the ADR label (A16).

Usage:
    python scripts/06_sentiment.py
"""

from __future__ import annotations

import json
import sys
import time

import pandas as pd
from scipy import stats

from adr import config, eda, sentiment
from adr.io import save_parquet

COLS = ["uniqueID", "split", "drugName", "rating", "review", "review_light", "is_empty_clean",
        "is_canonical"]
BASIS = "one row per review text, train + test combined"
N_EXAMPLES = 20


def main() -> int:
    config.ensure_dirs()
    path = config.DATA_INTERIM / "reviews_clean.parquet"
    if not path.exists():
        print(f"STOPPED: {path} not found. Run scripts/03_preprocess.py first.")
        return 1
    t0 = time.time()
    df = pd.read_parquet(path, columns=COLS)
    scores = sentiment.score_frame(df)
    save_parquet(scores, config.DATA_INTERIM / "sentiment.parquet")
    print(f"scored {len(scores):,} reviews in {time.time() - t0:.0f}s")

    m = df.merge(scores, on=config.ID_COLUMN, how="left", validate="one_to_one")
    d = m[m["is_canonical"] & m["polarity"].notna()]          # one row per text, scored rows only
    band = config.NEUTRAL_BAND

    # ---- polarity vs rating ------------------------------------------------------------
    g = d.groupby("rating")
    by_rating = pd.DataFrame({
        "n": g.size(),
        "mean_polarity": g["polarity"].mean(),
        "median_polarity": g["polarity"].median(),
        "share_negative": g["sentiment_cat"].apply(lambda s: (s == "negative").mean()),
        "share_neutral": g["sentiment_cat"].apply(lambda s: (s == "neutral").mean()),
        "share_positive": g["sentiment_cat"].apply(lambda s: (s == "positive").mean()),
    })
    by_rating.to_csv(config.TABLES / "sentiment_vs_rating.csv", index_label="rating")
    means = by_rating["mean_polarity"].tolist()
    decreases = [f"{i + 1}->{i + 2}" for i in range(9) if means[i + 1] < means[i]]

    allscored = m[m["polarity"].notna()]
    rho, p = stats.spearmanr(d["rating"], d["polarity"])
    rho_all, p_all = stats.spearmanr(allscored["rating"], allscored["polarity"])

    def counts(frame):
        return {k: int(v) for k, v in frame["sentiment_cat"].value_counts().items()}

    summary = {
        "rows_all": int(len(m)), "rows_one_per_text_scored": int(len(d)),
        "nan_polarity_rows": int(m["polarity"].isna().sum()),
        "nan_polarity_are_exactly_the_empty_reviews": bool((m["polarity"].isna() == m["is_empty_clean"]).all()),
        "neutral_band": band,
        "spearman_polarity_vs_rating_one_per_text": {"rho": float(rho), "p": float(p), "n": int(len(d))},
        "spearman_polarity_vs_rating_all_rows": {"rho": float(rho_all), "p": float(p_all), "n": int(len(allscored))},
        "categories_all_rows": counts(m),
        "categories_one_per_text": counts(d),
        "mean_polarity_by_rating": {int(r): round(float(v), 4) for r, v in by_rating["mean_polarity"].items()},
        "rating_steps_where_mean_polarity_decreases": decreases,
        "share_polarity_exactly_zero_one_per_text": float((d["polarity"] == 0).mean()),
        "subjectivity_mean_one_per_text": float(d["subjectivity"].mean()),
    }

    # ---- reviews to read ------------------------------------------------------------------
    pool_hi = d[(d["rating"] >= 9) & (d["sentiment_cat"] == "negative")]
    pool_lo = d[(d["rating"] <= 2) & (d["sentiment_cat"] == "positive")]
    summary["disagreement_pool_sizes"] = {"rating_9_10_but_negative": int(len(pool_hi)),
                                          "rating_1_2_but_positive": int(len(pool_lo))}
    cols = ["uniqueID", "split", "drugName", "rating", "polarity", "review"]
    ex = pd.concat([
        pool_hi.sample(N_EXAMPLES, random_state=config.RANDOM_STATE).assign(group="rating>=9 but negative")[["group"] + cols],
        pool_lo.sample(N_EXAMPLES, random_state=config.RANDOM_STATE).assign(group="rating<=2 but positive")[["group"] + cols],
    ])
    ex.to_csv(config.TABLES / "sentiment_disagreements.csv", index=False, encoding="utf-8")
    (config.TABLES / "sentiment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    eda.plot_polarity_by_rating(d, config.FIGURES / "sentiment_by_rating.png", BASIS)

    print(json.dumps(summary, indent=2))
    print("\nMean polarity by rating:")
    print(by_rating.round(3).to_string())
    for grp, part in ex.groupby("group", sort=False):
        print(f"\n--- 5 of {N_EXAMPLES} reviews: {grp} ---")
        for _, r in part.head(5).iterrows():
            print(f"[{r['uniqueID']}] rating {r['rating']:.0f}, polarity {r['polarity']:+.2f}: {r['review'][:230]!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
