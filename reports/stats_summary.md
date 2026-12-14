# Statistical tests H1-H4

Unit: one row per review text, train + test combined. Hypotheses and thresholds were fixed in `DECISIONS.md` D39 before the tests were run. alpha = 0.05. With this many reviews almost any difference is 'significant', so the effect size is what is interpreted. Ratings are ordinal and skewed, and reviews are not fully independent (one author can write several; a drug has many reviews); results describe associations, not causes.

## H1 - Does mean rating differ across the 8 most-reviewed conditions?
- H0: all 8 condition means are equal. Conditions: Birth Control, Depression, Pain, Anxiety, Acne, Insomnia, Bipolar Disorder, Weight Loss.
- One-way ANOVA: F(7, 51196) = 359.1, p < 1e-300; eta-squared = 0.0468 (small).
- Checks: Levene (equal variances) p < 1e-300; Welch/Alexander-Govern p < 1e-300; Kruskal-Wallis H = 2509.8, p < 1e-300. Tukey HSD: 25 of 28 pairs differ at alpha.
- Means: Birth Control 6.08; Depression 7.13; Pain 7.58; Anxiety 7.65; Acne 7.36; Insomnia 6.78; Bipolar Disorder 7.16; Weight Loss 8.18.
- Conclusion: evidence against H0; the share of rating variance associated with condition is 4.7% (small effect).

## H2 - Is sentiment category associated with condition?
- H0: sentiment category and condition are independent (51,204 reviews).
- Chi-square(14) = 684.8, p = 4.43e-137; Cramer's V = 0.082 (small). Smallest expected count 723; 0% of cells below 5.
- Conclusion: evidence against H0 (an association), effect small. See `stats_chi2_heatmap_sentiment.png`.

## H3 - Is a potential-ADR flag associated with condition?
- H0: the flag and condition are independent (51,204 reviews).
- Chi-square(7) = 7584.8, p < 1e-300; Cramer's V = 0.385 (medium). Smallest expected count 1127.
- Conclusion: evidence against H0 (an association), effect medium. Caution: the flag comes from a word list whose accuracy is measured in Phase 8; conditions that are themselves described with side-effect words (e.g. Birth Control) will differ for that reason. See `stats_chi2_heatmap_adr.png`.

## H4 - Do reviews with a potential-ADR flag have a different mean rating?
- H0: mean rating is equal with and without the flag (all conditions, 128,478 reviews).
- Mean rating 6.48 (flagged, n = 72,124) vs 7.65 (not flagged, n = 56,354); difference -1.17 (95% CI -1.21 to -1.14).
- Welch t = -65.2, p < 1e-300; Cohen's d = -0.363 (small). Mann-Whitney p < 1e-300.
- Conclusion: evidence against H0, effect small. A flagged review is not a 'bad' review: see Phase 10 quadrants (D32).
