"""Hypothesis tests H1-H4 (Phase 10, decisions D16 and D39).

Every function returns a plain dict, so the results can be saved as JSON and unit-tested. A p-value
alone says little with ~128,000 reviews, so every test also returns an effect size, and the checks that
the test's assumptions hold. Ratings are ordinal and skewed, and reviews are not fully independent
(one author can write several; a drug has many reviews), so conclusions say "association", never "cause".
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats


def interpret_effect(name: str, value: float, df_star: int = 1) -> str:
    """Conventional size label (Cohen): eta2 .01/.06/.14, d .2/.5/.8, Cramer's V .1/.3/.5 divided by sqrt(df_star)."""
    v = abs(value)
    if name == "eta_squared":
        cuts = (0.01, 0.06, 0.14)
    elif name == "cohens_d":
        cuts = (0.2, 0.5, 0.8)
    elif name == "cramers_v":
        cuts = tuple(c / math.sqrt(max(df_star, 1)) for c in (0.1, 0.3, 0.5))
    else:
        raise ValueError(name)
    if v < cuts[0]:
        return "negligible"
    return "small" if v < cuts[1] else ("medium" if v < cuts[2] else "large")


def one_way_anova(df: pd.DataFrame, group_col: str, value_col: str, groups: list) -> dict:
    """ANOVA with eta-squared and the usual robustness checks (Levene, Welch/Alexander-Govern, Kruskal-Wallis)."""
    samples = [df.loc[df[group_col] == g, value_col].dropna().to_numpy(float) for g in groups]
    f, p = stats.f_oneway(*samples)
    n_all = sum(len(s) for s in samples)
    grand = np.concatenate(samples).mean()
    ss_between = sum(len(s) * (s.mean() - grand) ** 2 for s in samples)
    ss_total = sum(((s - grand) ** 2).sum() for s in samples)
    lev = stats.levene(*samples, center="median")
    kw = stats.kruskal(*samples)
    ag = stats.alexandergovern(*samples)
    eta2 = ss_between / ss_total
    return {
        "groups": list(groups), "n_per_group": [int(len(s)) for s in samples], "n": int(n_all),
        "means": [float(s.mean()) for s in samples], "sds": [float(s.std(ddof=1)) for s in samples],
        "F": float(f), "p": float(p), "df_between": len(samples) - 1, "df_within": int(n_all - len(samples)),
        "eta_squared": float(eta2), "eta_squared_size": interpret_effect("eta_squared", eta2),
        "levene_stat": float(lev.statistic), "levene_p": float(lev.pvalue),
        "welch_alexander_govern_stat": float(ag.statistic), "welch_alexander_govern_p": float(ag.pvalue),
        "kruskal_H": float(kw.statistic), "kruskal_p": float(kw.pvalue),
    }


def tukey(df: pd.DataFrame, group_col: str, value_col: str, groups: list) -> pd.DataFrame:
    """Tukey HSD for every pair: difference in means (a minus b), p-value, 95% interval."""
    samples = [df.loc[df[group_col] == g, value_col].dropna().to_numpy(float) for g in groups]
    res = stats.tukey_hsd(*samples)
    ci = res.confidence_interval(0.95)
    rows = []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            rows.append({"group_a": groups[i], "group_b": groups[j],
                         "mean_diff_a_minus_b": float(samples[i].mean() - samples[j].mean()),
                         "p": float(res.pvalue[i, j]), "ci95_low": float(ci.low[i, j]), "ci95_high": float(ci.high[i, j])})
    return pd.DataFrame(rows).sort_values("p").reset_index(drop=True)


def chi_square(df: pd.DataFrame, a: str, b: str) -> dict:
    """Chi-square test of independence between two categorical columns, with Cramer's V, the expected-count
    check, and standardized (Pearson) residuals: |residual| > 2 marks a cell far from independence."""
    obs = pd.crosstab(df[a], df[b])
    chi2, p, dof, exp = stats.chi2_contingency(obs, correction=False)
    n = obs.to_numpy().sum()
    df_star = min(obs.shape) - 1
    v = math.sqrt(chi2 / (n * df_star))
    expected = pd.DataFrame(exp, index=obs.index, columns=obs.columns)
    resid = (obs - expected) / np.sqrt(expected)
    return {
        "chi2": float(chi2), "p": float(p), "dof": int(dof), "n": int(n),
        "cramers_v": float(v), "cramers_v_size": interpret_effect("cramers_v", v, df_star),
        "min_expected": float(exp.min()), "pct_cells_expected_lt5": float((exp < 5).mean() * 100),
        "observed": obs, "expected": expected, "standardized_residuals": resid,
    }


def welch_t(df: pd.DataFrame, value_col: str, group_col: str) -> dict:
    """Welch t-test of ``value_col`` between group_col == 1 and == 0, with Cohen's d and Mann-Whitney U."""
    x1 = df.loc[df[group_col] == 1, value_col].dropna().to_numpy(float)
    x0 = df.loc[df[group_col] == 0, value_col].dropna().to_numpy(float)
    t = stats.ttest_ind(x1, x0, equal_var=False)
    sp = math.sqrt(((len(x1) - 1) * x1.var(ddof=1) + (len(x0) - 1) * x0.var(ddof=1)) / (len(x1) + len(x0) - 2))
    d = (x1.mean() - x0.mean()) / sp
    mw = stats.mannwhitneyu(x1, x0, alternative="two-sided")
    se = math.sqrt(x1.var(ddof=1) / len(x1) + x0.var(ddof=1) / len(x0))
    return {
        "n_1": int(len(x1)), "n_0": int(len(x0)), "mean_1": float(x1.mean()), "mean_0": float(x0.mean()),
        "mean_diff_1_minus_0": float(x1.mean() - x0.mean()),
        "mean_diff_ci95": [float(x1.mean() - x0.mean() - 1.96 * se), float(x1.mean() - x0.mean() + 1.96 * se)],
        "t": float(t.statistic), "p": float(t.pvalue), "cohens_d": float(d), "cohens_d_size": interpret_effect("cohens_d", d),
        "mannwhitney_U": float(mw.statistic), "mannwhitney_p": float(mw.pvalue),
    }
