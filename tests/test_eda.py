"""Tests for Phase 4 (eda.py): statistics with known answers, and that every figure is written."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from adr import eda


@pytest.fixture
def small() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 300
    return pd.DataFrame({
        "rating": rng.integers(1, 11, n),
        "usefulCount": rng.integers(0, 200, n),
        "n_words_clean": rng.integers(1, 400, n),
        "drugName": rng.choice(["A", "B", "C"], n),
        "condition": rng.choice(["Acne", "Anxiety", "Birth Control", "Unknown"], n),
        "date": pd.to_datetime("2012-01-01") + pd.to_timedelta(rng.integers(0, 1500, n), unit="D"),
    })


def test_describe_numeric_known_values():
    d = eda.describe_numeric(pd.DataFrame({"x": [1, 2, 3, 4, 5]}), ["x"])
    assert d.loc["x", "count"] == 5 and d.loc["x", "mean"] == 3 and d.loc["x", "median"] == 3
    assert d.loc["x", "skewness"] == pytest.approx(0.0)                 # symmetric
    assert d.loc["x", "excess_kurtosis_fisher"] == pytest.approx(-1.3)  # discrete uniform on 5 points


def test_describe_numeric_right_skew_is_positive_and_ignores_nan():
    d = eda.describe_numeric(pd.DataFrame({"x": [1, 1, 1, 1, 2, 2, 50, np.nan]}), ["x"])
    assert d.loc["x", "count"] == 7 and d.loc["x", "skewness"] > 1


def test_top_conditions_excludes_unknown(small):
    conds = eda.top_conditions(small, 3)
    assert "Unknown" not in conds and len(conds) == 3


def test_reviews_per_year_sums_to_rows(small):
    assert eda.reviews_per_year(small).sum() == len(small)


def test_all_plots_write_a_png(small, tmp_path):
    eda.plot_rating_distribution(small, tmp_path / "a.png", "test")
    eda.plot_useful_count(small, tmp_path / "b.png", "test")
    eda.plot_review_length(small, tmp_path / "c.png", "test")
    eda.plot_top_categories(small, "drugName", 3, tmp_path / "d.png", "t", "s", "x")
    eda.plot_reviews_per_year(small, tmp_path / "e.png", "test")
    eda.plot_rating_by_condition_box(small, 3, tmp_path / "f.png", "test")
    corr = eda.plot_correlation_heatmap(small, ["rating", "usefulCount", "n_words_clean"], tmp_path / "g.png", "test")
    small_p = small.assign(polarity=np.random.default_rng(1).uniform(-1, 1, len(small)))
    eda.plot_polarity_by_rating(small_p, tmp_path / "h.png", "test")
    eda.plot_confusion([[10, 2], [3, 5]], tmp_path / "i.png", "t", "subtitle text", "rows", "cols")
    eda.plot_pr_curves({"a": (np.array([1, .8, .6]), np.array([0, .5, 1]))}, tmp_path / "k.png", "sub")
    eda.plot_top_coefficients(pd.DataFrame({"term": list("abcdefghij") * 3, "coefficient": list(range(30, 0, -1)), "direction": ["towards potential ADR"] * 15 + ["away from potential ADR"] * 15}), tmp_path / "l.png", 10)
    eda.plot_residual_heatmap(pd.DataFrame([[1.5, -2.0], [-1.5, 2.0]], index=["a", "b"], columns=["x", "y"]), tmp_path / "j.png", "t", "s")
    for name in "abcdefghijkl":
        assert (tmp_path / f"{name}.png").stat().st_size > 1000
    assert corr.shape == (3, 3) and np.allclose(np.diag(corr.values), 1.0)


def test_plots_do_not_mutate_input(small, tmp_path):
    before = small.copy(deep=True)
    eda.plot_rating_by_condition_box(small, 3, tmp_path / "f.png", "test")
    pd.testing.assert_frame_equal(small, before)
