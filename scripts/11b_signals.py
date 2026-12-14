"""Phase 10 add-ons - D31 signal detection (PRR/ROR), D32 rating x potential-ADR quadrants, D35 yearly trends.

Unit: one distinct review text (D26). These are screening statistics on patient reviews, not safety conclusions.
Writes:
  reports/tables/signals_all.csv          every drug-ADR pair with >= 3 co-mentions (drugs with >= 100 texts), with PRR, ROR, CIs, chi-square, BH q
  reports/tables/signals_top.csv          top 100 strict signals by lower 95% bound of ROR
  reports/tables/signals_summary.json     counts of pairs tested / signals
  reports/tables/quadrants.csv            rating x potential-ADR quadrants, overall and per top-8 condition (Wilson CIs)
  reports/tables/adr_trend_by_year.csv    share flagged per year, overall and for the top-5 conditions (Wilson CIs)
  reports/figures/signals_top.png, quadrants.png, adr_trend.png

Usage:
    python scripts/11b_signals.py
"""

from __future__ import annotations

import json
import sys

import pandas as pd

from adr import config, eda, io, signals

CATCH_ALL = ("Unknown", "Not Listed / Other")
MIN_DRUG_TEXTS = 100


def main() -> int:
    config.ensure_dirs()
    need = ["reviews_clean", "sentiment", "adr_flags", "adr_mentions"]
    if any(not (config.DATA_INTERIM / f"{f}.parquet").exists() for f in need):
        print("STOPPED: need data/interim reviews_clean, sentiment, adr_flags, adr_mentions (scripts 03, 06, 07).")
        return 1
    m = io.load_merged()
    mentions = pd.read_parquet(config.DATA_INTERIM / "adr_mentions.parquet")
    one = m[m["is_canonical"]].copy()
    n_texts = len(one)
    assert n_texts == m["text_group_id"].nunique()

    # ---- D31 -------------------------------------------------------------------------------
    dp = signals.text_drug_pairs(m)
    ap = signals.text_adr_pairs(m, mentions)
    sig = signals.disproportionality(dp, ap, n_texts, min_drug_texts=MIN_DRUG_TEXTS)
    sig.to_csv(config.TABLES / "signals_all.csv", index=False)
    top = sig[sig["strict_signal"]].head(100)
    top.to_csv(config.TABLES / "signals_top.csv", index=False)
    summary = {
        "unit": "distinct review texts", "n_texts": int(n_texts), "min_drug_texts": MIN_DRUG_TEXTS,
        "drugs_tested": int(dp.groupby("drugName").size().ge(MIN_DRUG_TEXTS).sum()),
        "pairs_with_3_or_more_comentions": int(len(sig)),
        "evans_signals": int(sig["evans_signal"].sum()),
        "strict_signals_evans_and_ROR_lower_gt_1_and_BH_q_lt_0.05": int(sig["strict_signal"].sum()),
        "drugs_with_at_least_one_strict_signal": int(sig.loc[sig["strict_signal"], "drugName"].nunique()),
    }
    (config.TABLES / "signals_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    p15 = top.head(15).iloc[::-1]
    eda.plot_signal_forest(p15, config.FIGURES / "signals_top.png",
                           f"The 15 strongest potential signals (drugs with at least {MIN_DRUG_TEXTS} review texts)",
                           f"Each dot is the reporting odds ratio (ROR) of an ADR mention for a drug versus all other drugs, with its 95% interval "
                           f"(log scale); n = reviews mentioning it. {n_texts:,} distinct review texts. A screening statistic, not evidence of cause.")

    # ---- D32 -------------------------------------------------------------------------------
    known = one[~one["condition"].isin(CATCH_ALL)]
    counts = known["condition"].value_counts()
    conds = [c for c in counts.index if counts[c] >= config.MIN_GROUP_SIZE][:config.TOP_K_CONDITIONS]
    q = pd.concat([signals.quadrants(one), signals.quadrants(known[known["condition"].isin(conds)], "condition")
                   .sort_values("n", ascending=False)])
    q.to_csv(config.TABLES / "quadrants.csv", index=False)
    eda.plot_quadrants(q, config.FIGURES / "quadrants.png", signals.SATISFIED_RATING,
                       f"{n_texts:,} distinct review texts; top-8 conditions use {int(q.iloc[1:]['n'].sum()):,} of them.")

    # ---- D35 -------------------------------------------------------------------------------
    top5 = conds[:5]
    tr = pd.concat([signals.yearly_rate(one), signals.yearly_rate(known[known["condition"].isin(top5)], "condition")])
    tr.to_csv(config.TABLES / "adr_trend_by_year.csv", index=False)
    eda.plot_trend(tr, config.FIGURES / "adr_trend.png",
                   f"Share of review texts with a potential-ADR flag, per year (years with at least {signals.MIN_YEAR_TEXTS} texts; "
                   f"shaded band = 95% interval for all conditions). {n_texts:,} distinct texts. The flag comes from a word list (accuracy: Phase 8).")

    # ---- print -----------------------------------------------------------------------------
    print(json.dumps(summary, indent=2))
    show = ["drugName", "canonical_adr", "a", "n_drug", "rate_drug_pct", "rate_others_pct", "PRR", "ROR", "ROR_ci_low"]
    print("\nTop 20 strict signals:")
    print(top[show].head(20).round(2).to_string(index=False))
    print("\nQuadrants (share satisfied, rating >= 7):")
    print(q[["group", "n", "share_flagged_pct", "share_satisfied_among_flagged_pct", "share_satisfied_among_unflagged_pct"]].round(1).to_string(index=False))
    print("\nOverall trend:")
    print(tr[tr["group"] == "All conditions"][["year", "n_texts", "share_pct"]].round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
