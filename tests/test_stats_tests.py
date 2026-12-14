"""Tests for src/adr/stats_tests.py (Phase 10)."""

import numpy as np
import pandas as pd
import pytest

from adr import stats_tests as st


def groups_frame(means, n=400, sd=1.0, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"g": np.repeat(list("abc")[:len(means)], n),
                         "y": np.concatenate([rng.normal(m, sd, n) for m in means])})


def test_anova_same_distribution_large_p_tiny_eta():
    r = st.one_way_anova(groups_frame([5, 5, 5]), "g", "y", list("abc"))
    assert r["p"] > 0.01 and r["eta_squared"] < 0.01 and r["eta_squared_size"] == "negligible"
    assert r["df_between"] == 2 and r["df_within"] == 1197


def test_anova_different_groups_small_p_positive_eta():
    r = st.one_way_anova(groups_frame([4, 5, 7]), "g", "y", list("abc"))
    assert r["p"] < 1e-10 and r["eta_squared"] > 0.14 and r["kruskal_p"] < 1e-10


def test_eta_squared_matches_definition():
    df = groups_frame([1, 2, 3], n=50, seed=3)
    r = st.one_way_anova(df, "g", "y", list("abc"))
    grand = df["y"].mean()
    ssb = sum(50 * (df.loc[df.g == k, "y"].mean() - grand) ** 2 for k in "abc")
    sst = ((df["y"] - grand) ** 2).sum()
    assert r["eta_squared"] == pytest.approx(ssb / sst)


def test_tukey_pairs():
    t = st.tukey(groups_frame([4, 5, 7]), "g", "y", list("abc"))
    assert len(t) == 3 and (t["p"] < 0.001).all()
    row = t[(t.group_a == "a") & (t.group_b == "c")].iloc[0]
    assert row["mean_diff_a_minus_b"] < -2 and row["ci95_high"] < 0


def test_chi_square_known_2x2():
    # 2x2 table [[30, 10], [10, 30]]: chi2 = 20, V = sqrt(20/80) = 0.5
    df = pd.DataFrame({"a": ["x"] * 40 + ["y"] * 40, "b": ["p"] * 30 + ["q"] * 10 + ["p"] * 10 + ["q"] * 30})
    r = st.chi_square(df, "a", "b")
    assert r["chi2"] == pytest.approx(20.0) and r["cramers_v"] == pytest.approx(0.5) and r["dof"] == 1
    assert r["min_expected"] == pytest.approx(20.0) and r["pct_cells_expected_lt5"] == 0
    assert r["standardized_residuals"].loc["x", "p"] > 0 > r["standardized_residuals"].loc["x", "q"]


def test_chi_square_independent_tables():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"a": rng.choice(list("xyz"), 3000), "b": rng.choice(["p", "q"], 3000)})
    r = st.chi_square(df, "a", "b")
    assert r["p"] > 0.01 and r["cramers_v"] < 0.1


def test_welch_t_known_difference():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"flag": [1] * 500 + [0] * 500,
                       "rating": np.concatenate([rng.normal(6, 2, 500), rng.normal(7, 2, 500)])})
    r = st.welch_t(df, "rating", "flag")
    assert r["mean_diff_1_minus_0"] < 0 and r["p"] < 1e-6 and r["cohens_d"] < -0.3
    assert r["cohens_d_size"] in ("small", "medium")
    assert r["mean_diff_ci95"][1] < 0 and r["mannwhitney_p"] < 1e-6


def test_interpret_effect():
    assert st.interpret_effect("cohens_d", 0.1) == "negligible"
    assert st.interpret_effect("cohens_d", -0.6) == "medium"
    assert st.interpret_effect("eta_squared", 0.2) == "large"
    assert st.interpret_effect("cramers_v", 0.05, 1) == "negligible"
    assert st.interpret_effect("cramers_v", 0.2, 4) == "medium"      # cut-offs 0.05/0.15/0.25 for 4 df
    with pytest.raises(ValueError):
        st.interpret_effect("nonsense", 1)
