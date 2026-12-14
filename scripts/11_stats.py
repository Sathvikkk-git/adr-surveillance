"""Phase 10 - hypothesis tests H1-H4 (pre-written in DECISIONS.md D39).

Unit: one row per distinct review text (is_canonical, D26/D28). Conditions: the 8 most-reviewed ones, without the
catch-alls "Unknown" and "Not Listed / Other". Writes:
  reports/tables/stats_results.json, stats_tukey.csv, stats_chi2_residuals_sentiment.csv, stats_chi2_residuals_adr.csv
  reports/figures/stats_rating_box.png, stats_chi2_heatmap_sentiment.png, stats_chi2_heatmap_adr.png
  reports/stats_summary.md   per hypothesis: H0, test, statistic, p, effect size, assumption checks, conclusion

Usage:
    python scripts/11_stats.py
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from adr import config, eda, io, stats_tests as st

CATCH_ALL = ("Unknown", "Not Listed / Other")
BASIS = "one row per review text, train + test combined"


def fmt_p(p: float) -> str:
    return "p < 1e-300" if p < 1e-300 else (f"p = {p:.2e}" if p < 0.001 else f"p = {p:.3f}")


def main() -> int:
    config.ensure_dirs()
    for f in ("reviews_clean", "sentiment", "adr_flags"):
        if not (config.DATA_INTERIM / f"{f}.parquet").exists():
            print(f"STOPPED: data/interim/{f}.parquet missing (run scripts 03, 06, 07 first).")
            return 1
    m = io.load_merged()
    d = m[m["is_canonical"]].copy()
    known = d[~d["condition"].isin(CATCH_ALL)]
    counts = known["condition"].value_counts()
    conds = [c for c in counts.index if counts[c] >= config.MIN_GROUP_SIZE][:config.TOP_K_CONDITIONS]
    assert len(conds) == config.TOP_K_CONDITIONS, "fewer than 8 conditions pass MIN_GROUP_SIZE"
    top = known[known["condition"].isin(conds)]
    res = {"basis": BASIS, "alpha": config.ALPHA, "conditions": conds, "n_reviews_top_conditions": int(len(top))}

    # H1
    h1 = st.one_way_anova(top, "condition", "rating", conds)
    tk = st.tukey(top, "condition", "rating", conds)
    tk.to_csv(config.TABLES / "stats_tukey.csv", index=False)
    h1["tukey_pairs_total"] = len(tk)
    h1["tukey_pairs_significant_at_alpha"] = int((tk["p"] < config.ALPHA).sum())
    res["H1"] = h1

    # H2 (sentiment) and H3 (flag): chi-square against condition
    ts = top.dropna(subset=["sentiment_cat"])
    h2 = st.chi_square(ts, "condition", "sentiment_cat")
    top = top.assign(potential_adr_label=np.where(top["potential_adr"] == 1, "potential ADR", "no potential ADR"))
    h3 = st.chi_square(top, "condition", "potential_adr_label")
    for key, h, name in (("H2", h2, "sentiment"), ("H3", h3, "adr")):
        h["standardized_residuals"].round(2).to_csv(config.TABLES / f"stats_chi2_residuals_{name}.csv")
        h["observed"].to_csv(config.TABLES / f"stats_chi2_observed_{name}.csv")
        res[key] = {k: v for k, v in h.items() if not isinstance(v, pd.DataFrame)}
        res[key]["n_reviews_used"] = h["n"]

    # H4: all conditions, all one-per-text reviews with a rating
    h4 = st.welch_t(d, "rating", "potential_adr")
    res["H4"] = h4

    (config.TABLES / "stats_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    # ---- figures -------------------------------------------------------------------------
    eda.plot_rating_by_condition_box(top, config.TOP_K_CONDITIONS, config.FIGURES / "stats_rating_box.png", BASIS)
    for name, h, title in (("sentiment", h2, "sentiment category"), ("adr", h3, "potential-ADR flag")):
        eda.plot_residual_heatmap(h["standardized_residuals"], config.FIGURES / f"stats_chi2_heatmap_{name}.png",
                                  f"Condition vs {title}",
                                  f"Where the counts differ from independence. Standardized residuals (observed minus expected, scaled), {len(top):,} reviews of the 8 most-reviewed conditions "
                                  f"({BASIS}). Orange = more than expected, blue = fewer; beyond +/-2 is notable.")

    # ---- plain-English summary ---------------------------------------------------------------
    lines = [
        "# Statistical tests H1-H4", "",
        f"Unit: {BASIS}. Hypotheses and thresholds were fixed in `DECISIONS.md` D39 before the tests were run. "
        f"alpha = {config.ALPHA}. With this many reviews almost any difference is 'significant', so the effect size is what is interpreted. "
        "Ratings are ordinal and skewed, and reviews are not fully independent (one author can write several; a drug has many reviews); "
        "results describe associations, not causes.", "",
        "## H1 - Does mean rating differ across the 8 most-reviewed conditions?",
        f"- H0: all 8 condition means are equal. Conditions: {', '.join(conds)}.",
        f"- One-way ANOVA: F({h1['df_between']}, {h1['df_within']}) = {h1['F']:.1f}, {fmt_p(h1['p'])}; "
        f"eta-squared = {h1['eta_squared']:.4f} ({h1['eta_squared_size']}).",
        f"- Checks: Levene (equal variances) {fmt_p(h1['levene_p'])}; Welch/Alexander-Govern {fmt_p(h1['welch_alexander_govern_p'])}; "
        f"Kruskal-Wallis H = {h1['kruskal_H']:.1f}, {fmt_p(h1['kruskal_p'])}. Tukey HSD: {h1['tukey_pairs_significant_at_alpha']} of {h1['tukey_pairs_total']} pairs differ at alpha.",
        f"- Means: " + "; ".join(f"{c} {mu:.2f}" for c, mu in zip(conds, h1["means"])) + ".",
        f"- Conclusion: {'evidence against H0' if h1['p'] < config.ALPHA else 'no evidence against H0'}; the share of rating variance associated with condition is {100 * h1['eta_squared']:.1f}% ({h1['eta_squared_size']} effect).", "",
        "## H2 - Is sentiment category associated with condition?",
        f"- H0: sentiment category and condition are independent ({h2['n']:,} reviews).",
        f"- Chi-square({h2['dof']}) = {h2['chi2']:.1f}, {fmt_p(h2['p'])}; Cramer's V = {h2['cramers_v']:.3f} ({h2['cramers_v_size']}). Smallest expected count {h2['min_expected']:.0f}; {h2['pct_cells_expected_lt5']:.0f}% of cells below 5.",
        f"- Conclusion: {'evidence against H0 (an association)' if h2['p'] < config.ALPHA else 'no evidence against H0'}, effect {h2['cramers_v_size']}. See `stats_chi2_heatmap_sentiment.png`.", "",
        "## H3 - Is a potential-ADR flag associated with condition?",
        f"- H0: the flag and condition are independent ({h3['n']:,} reviews).",
        f"- Chi-square({h3['dof']}) = {h3['chi2']:.1f}, {fmt_p(h3['p'])}; Cramer's V = {h3['cramers_v']:.3f} ({h3['cramers_v_size']}). Smallest expected count {h3['min_expected']:.0f}.",
        f"- Conclusion: {'evidence against H0 (an association)' if h3['p'] < config.ALPHA else 'no evidence against H0'}, effect {h3['cramers_v_size']}. Caution: the flag comes from a word list whose accuracy is measured in Phase 8; "
        "conditions that are themselves described with side-effect words (e.g. Birth Control) will differ for that reason. See `stats_chi2_heatmap_adr.png`.", "",
        "## H4 - Do reviews with a potential-ADR flag have a different mean rating?",
        f"- H0: mean rating is equal with and without the flag (all conditions, {h4['n_1'] + h4['n_0']:,} reviews).",
        f"- Mean rating {h4['mean_1']:.2f} (flagged, n = {h4['n_1']:,}) vs {h4['mean_0']:.2f} (not flagged, n = {h4['n_0']:,}); difference {h4['mean_diff_1_minus_0']:+.2f} "
        f"(95% CI {h4['mean_diff_ci95'][0]:+.2f} to {h4['mean_diff_ci95'][1]:+.2f}).",
        f"- Welch t = {h4['t']:.1f}, {fmt_p(h4['p'])}; Cohen's d = {h4['cohens_d']:.3f} ({h4['cohens_d_size']}). Mann-Whitney {fmt_p(h4['mannwhitney_p'])}.",
        f"- Conclusion: {'evidence against H0' if h4['p'] < config.ALPHA else 'no evidence against H0'}, effect {h4['cohens_d_size']}. A flagged review is not a 'bad' review: see Phase 10 quadrants (D32).", "",
    ]
    (config.REPORTS / "stats_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
