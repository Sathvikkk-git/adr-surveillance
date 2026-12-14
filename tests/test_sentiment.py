"""Tests for Phase 6 (sentiment.py): signs, boundaries, NaN handling, no mutation."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from adr import sentiment as sm


def test_polarity_sign_on_clear_texts():
    assert sm.polarity("this is great, i love it") > 0.3
    assert sm.polarity("terrible and awful, i hate it") < -0.3


def test_subjectivity_in_range():
    assert 0.0 <= sm.subjectivity("i love this wonderful drug") <= 1.0


def test_empty_text_is_nan():
    assert math.isnan(sm.polarity("")) and math.isnan(sm.polarity("   ")) and math.isnan(sm.polarity(None))


@pytest.mark.parametrize("p,expected", [(-0.0501, "negative"), (-0.05, "neutral"), (0.0, "neutral"),
                                        (0.05, "neutral"), (0.0501, "positive"), (1.0, "positive")])
def test_categorize_band_edges(p, expected):
    assert sm.categorize(p) == expected


def test_categorize_nan_is_none():
    assert sm.categorize(float("nan")) is None


def test_score_frame_columns_nan_for_empty_and_same_text_same_score():
    df = pd.DataFrame({
        "uniqueID": [1, 2, 3, 4],
        "review_light": ["i love this great drug", "i love this great drug", "-", "terrible awful pain"],
        "is_empty_clean": [False, False, True, False],
    })
    before = df.copy(deep=True)
    out = sm.score_frame(df)
    pd.testing.assert_frame_equal(df, before)                       # input untouched
    assert list(out.columns) == ["uniqueID", "polarity", "subjectivity", "sentiment_cat"]
    assert out["uniqueID"].tolist() == [1, 2, 3, 4]
    assert out.loc[0, "polarity"] == out.loc[1, "polarity"]          # repeated text, identical score
    assert math.isnan(out.loc[2, "polarity"]) and out.loc[2, "sentiment_cat"] is None
    assert out.loc[0, "sentiment_cat"] == "positive" and out.loc[3, "sentiment_cat"] == "negative"
