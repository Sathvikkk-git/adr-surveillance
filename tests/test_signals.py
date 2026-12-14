"""Tests for src/adr/signals.py (Phase 10)."""

import numpy as np
import pandas as pd
import pytest

from adr import signals


def build():
    # 100 texts. Drug X: texts 0-19 (20 texts), 8 with ADR "y". Other 80 texts: 8 with "y".
    drug_pairs = pd.DataFrame({"text_group_id": range(100), "drugName": ["X"] * 20 + ["Z"] * 80})
    adr_ids = list(range(8)) + list(range(20, 28))
    adr_pairs = pd.DataFrame({"text_group_id": adr_ids, "canonical_adr": ["y"] * len(adr_ids)})
    return drug_pairs, adr_pairs


def test_prr_ror_chi2_hand_computed():
    dp, ap = build()
    r = signals.disproportionality(dp, ap, n_texts=100, min_drug_texts=10).set_index(["drugName", "canonical_adr"])
    x = r.loc[("X", "y")]
    # a=8 b=12 c=8 d=72
    assert (x["a"], x["rate_drug_pct"], x["rate_others_pct"]) == (8, 40.0, 10.0)
    assert x["PRR"] == pytest.approx(4.0)
    assert x["ROR"] == pytest.approx((8 / 12) / (8 / 72))
    chi2 = 100 * (8 * 72 - 12 * 8) ** 2 / (20 * 80 * 16 * 84)
    assert x["chi2"] == pytest.approx(chi2)
    assert x["evans_signal"] and x["PRR_ci_low"] < 4 < x["PRR_ci_high"]


def test_filters_min_drug_and_min_a():
    dp, ap = build()
    assert signals.disproportionality(dp, ap, 100, min_drug_texts=30).query("drugName == 'X'").empty
    assert signals.disproportionality(dp, ap, 100, min_drug_texts=10, min_a=9).query("drugName == 'X'").empty


def test_no_signal_when_rates_equal():
    dp = pd.DataFrame({"text_group_id": range(200), "drugName": ["X"] * 100 + ["Z"] * 100})
    ap = pd.DataFrame({"text_group_id": list(range(10)) + list(range(100, 110)), "canonical_adr": "y"})
    r = signals.disproportionality(dp, ap, 200, min_drug_texts=10)
    assert not r["evans_signal"].any() and (r["PRR"] == 1).all()


def test_benjamini_hochberg():
    q = signals.benjamini_hochberg(np.array([0.01, 0.04, 0.03, 0.20]))
    # sorted p: .01 .03 .04 .20 -> p*n/rank: .04 .06 .0533 .20 -> running minimum from the end: .04 .0533 .0533 .20
    assert q == pytest.approx([0.04, 0.16 / 3, 0.16 / 3, 0.20])
    assert (q >= np.array([0.01, 0.04, 0.03, 0.20])).all()


def test_text_adr_pairs_counts_only_canonical_unnegated_nonconditon():
    clean = pd.DataFrame({"uniqueID": [1, 2, 3], "text_group_id": [10, 10, 11], "is_canonical": [True, False, True]})
    mentions = pd.DataFrame({
        "uniqueID": [1, 1, 1, 2, 3], "canonical_adr": ["a", "b", "c", "a", "a"],
        "negated": [False, True, False, False, False], "matches_condition": [False, False, True, False, False]})
    got = signals.text_adr_pairs(clean, mentions)
    assert set(map(tuple, got.to_numpy())) == {(10, "a"), (11, "a")}


def test_quadrants():
    df = pd.DataFrame({"rating": [9, 8, 3, 10, 2, 1], "potential_adr": [1, 1, 1, 0, 0, 0], "c": ["A"] * 3 + ["B"] * 3})
    q = signals.quadrants(df, "c").set_index("group")
    assert q.loc["A", "satisfied_and_flagged"] == 2 and q.loc["A", "unsatisfied_and_flagged"] == 1
    assert q.loc["B", "satisfied_not_flagged"] == 1 and q.loc["B", "unsatisfied_not_flagged"] == 2
    assert q.loc["A", "share_satisfied_among_flagged_pct"] == pytest.approx(200 / 3)
    assert q.loc["A", "ci_low_flagged"] < q.loc["A", "share_satisfied_among_flagged_pct"] < q.loc["A", "ci_high_flagged"]
    assert len(signals.quadrants(df)) == 1


def test_yearly_rate_min_texts_and_ci():
    df = pd.DataFrame({"date": pd.to_datetime(["2015-03-01"] * 120 + ["2016-03-01"] * 10),
                       "potential_adr": [1] * 60 + [0] * 60 + [1] * 10})
    y = signals.yearly_rate(df, min_texts=100)
    assert list(y["year"]) == [2015] and y["share_pct"].iloc[0] == 50.0
    assert y["ci_low"].iloc[0] < 50 < y["ci_high"].iloc[0]
