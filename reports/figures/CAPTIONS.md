# Figure captions

Every number below is read from `reports/tables/eda_summary.json` (written by `scripts/04_eda.py`).
Unless stated, figures use one row per review text, train + test combined: 128,478 of 215,063 review rows (D23/D26).

- **eda_rating_distribution.png** - Reviews by rating. The most frequent rating is 10 (40,683 reviews); 48.7% of reviews rate 9 or 10 and 17.8% rate 1 or 2. Mean rating 7.00. Skewness -0.80, excess kurtosis -0.88.
- **eda_useful_count.png** - Distribution of `usefulCount` on a log axis. 4.2% of reviews have 0 votes (not drawn); the median is 15 and the maximum 1,291. Skewness 4.43, excess kurtosis 55.37: a long right tail.
- **eda_review_length.png** - Cleaned review length in words, clipped at the 99th percentile (154 words). Median 84 words; longest review 1,912 words. Skewness 1.15, excess kurtosis 31.45.
- **eda_top_drugs.png** - Ten most-reviewed drug names across all 215,063 rows (a review listed under a brand and a generic name counts under both). Most reviewed: Levonorgestrel (4,930), then Etonogestrel (4,421).
- **eda_top_conditions.png** - Ten most-reviewed conditions among 127,092 reviews with a known condition (1,386 `Unknown` excluded). Most reviewed: Birth Control (19,522, 15.4% of known), then Depression (7,101).
- **eda_reviews_per_year.png** - Reviews per year, 2008-02-24 to 2017-12-12 (first and last years are partial). The busiest year is 2016 with 28,982 reviews.
- **eda_rating_by_condition_box.png** - Rating distribution for the 8 most-reviewed conditions. Highest mean rating: Weight Loss (8.18); lowest: Birth Control (6.08). Descriptive only; whether the differences matter is tested in Phase 10 (H1).
- **eda_correlation_heatmap.png** - Spearman correlations of `rating`, `usefulCount` and `n_words_clean`. The strongest pair is rating and usefulCount (rho = 0.28). Polarity and ADR counts are added after Phases 6 and 7. Correlation is association, not cause.
