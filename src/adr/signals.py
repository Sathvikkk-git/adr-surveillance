"""Signal detection, sentiment x ADR quadrants and yearly trends (Phase 10, decisions D31, D32, D35).

Disproportionality is the standard first screen in pharmacovigilance: is an event mentioned for this drug
more often than for all the other drugs? For drug X and ADR Y, over distinct review texts:

               with Y   without Y
    drug X        a         b
    other drugs   c         d

PRR = [a/(a+b)] / [c/(c+d)]     ROR = (a/b) / (c/d)     chi-square (1 df) = N (ad - bc)^2 / [(a+b)(c+d)(a+c)(b+d)]

A pair is a *potential ADR signal* if a >= 3, PRR >= 2 and chi-square >= 4 (the widely used Evans criteria).
This is a screening statistic. These are patient reviews, not spontaneous safety reports, there is no count of
how many people took each drug, and a high ratio says nothing about cause. Unit: one distinct review text; a text
listed under a brand and a generic name counts for both drugs (D26).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from adr import config
from adr.labeling import wilson_ci

SATISFIED_RATING = 7          # D32: rating >= 7 counts as satisfied
MIN_YEAR_TEXTS = 100


def text_drug_pairs(clean: pd.DataFrame) -> pd.DataFrame:
    """Distinct (text_group_id, drugName) pairs: a text counts once per drug it is listed under."""
    return clean[["text_group_id", "drugName"]].drop_duplicates()


def text_adr_pairs(clean: pd.DataFrame, mentions: pd.DataFrame) -> pd.DataFrame:
    """Distinct (text_group_id, canonical_adr) for counted mentions (not negated, not the review's condition),
    read from the one canonical row of each text."""
    canon = clean.loc[clean["is_canonical"], [config.ID_COLUMN, "text_group_id"]]
    m = mentions[~mentions["negated"] & ~mentions["matches_condition"]]
    m = m.merge(canon, on=config.ID_COLUMN, how="inner")
    return m[["text_group_id", "canonical_adr"]].drop_duplicates()


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1.0)
    return out


def disproportionality(drug_pairs: pd.DataFrame, adr_pairs: pd.DataFrame, n_texts: int,
                       min_drug_texts: int = 100, min_a: int = 3) -> pd.DataFrame:
    """PRR, ROR (95% CI), chi-square and the Evans signal flag for every drug-ADR pair with at least ``min_a``
    co-mentions, for drugs with at least ``min_drug_texts`` review texts."""
    n_drug = drug_pairs.groupby("drugName").size()
    n_drug = n_drug[n_drug >= min_drug_texts]
    n_adr = adr_pairs.groupby("canonical_adr").size()
    j = drug_pairs[drug_pairs["drugName"].isin(n_drug.index)].merge(adr_pairs, on="text_group_id")
    ab = j.groupby(["drugName", "canonical_adr"]).size().rename("a").reset_index()
    ab = ab[ab["a"] >= min_a].copy()
    ab["n_drug"] = ab["drugName"].map(n_drug).astype(float)
    ab["n_adr"] = ab["canonical_adr"].map(n_adr).astype(float)
    a = ab["a"].astype(float)
    b = ab["n_drug"] - a
    c = ab["n_adr"] - a
    d = n_texts - ab["n_drug"] - ab["n_adr"] + a
    ab["b"], ab["c"], ab["d"] = b, c, d
    with np.errstate(divide="ignore", invalid="ignore"):
        ab["rate_drug_pct"] = 100 * a / ab["n_drug"]
        ab["rate_others_pct"] = 100 * c / (c + d)
        prr = (a / (a + b)) / (c / (c + d))
        se_prr = np.sqrt(1 / a - 1 / (a + b) + 1 / c - 1 / (c + d))
        ror = (a / b) / (c / d)
        se_ror = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
        n = float(n_texts)
        chi2 = n * (a * d - b * c) ** 2 / ((a + b) * (c + d) * (a + c) * (b + d))
    ab["PRR"], ab["PRR_ci_low"], ab["PRR_ci_high"] = prr, np.exp(np.log(prr) - 1.96 * se_prr), np.exp(np.log(prr) + 1.96 * se_prr)
    ab["ROR"], ab["ROR_ci_low"], ab["ROR_ci_high"] = ror, np.exp(np.log(ror) - 1.96 * se_ror), np.exp(np.log(ror) + 1.96 * se_ror)
    ab["chi2"] = chi2
    ab["p"] = stats.chi2.sf(chi2.fillna(0), 1)
    ab["q_bh"] = benjamini_hochberg(ab["p"].to_numpy())
    ab["evans_signal"] = (ab["a"] >= 3) & (ab["PRR"] >= 2) & (ab["chi2"] >= 4)
    ab["strict_signal"] = ab["evans_signal"] & (ab["ROR_ci_low"] > 1) & (ab["q_bh"] < config.ALPHA)
    cols = ["drugName", "canonical_adr", "a", "n_drug", "rate_drug_pct", "rate_others_pct", "PRR", "PRR_ci_low", "PRR_ci_high",
            "ROR", "ROR_ci_low", "ROR_ci_high", "chi2", "p", "q_bh", "evans_signal", "strict_signal"]
    return ab[cols].sort_values(["strict_signal", "ROR_ci_low"], ascending=False).reset_index(drop=True)


def quadrants(df: pd.DataFrame, group_col: str | None = None) -> pd.DataFrame:
    """Rating x potential-ADR quadrants (one row per text). satisfied = rating >= 7.
    Per group: counts of the four cells, the share satisfied among flagged and among unflagged reviews (Wilson 95% CI)."""
    d = df.assign(satisfied=df["rating"] >= SATISFIED_RATING, flagged=df["potential_adr"] == 1)
    d["_all"] = "All conditions"
    key = group_col or "_all"
    rows = []
    for g, part in d.groupby(key):
        fl, nf = part[part["flagged"]], part[~part["flagged"]]
        sat_f, sat_n = int(fl["satisfied"].sum()), int(nf["satisfied"].sum())
        lo_f, hi_f = wilson_ci(sat_f, len(fl))
        lo_n, hi_n = wilson_ci(sat_n, len(nf))
        rows.append({
            "group": g, "n": len(part),
            "satisfied_and_flagged": sat_f, "unsatisfied_and_flagged": len(fl) - sat_f,
            "satisfied_not_flagged": sat_n, "unsatisfied_not_flagged": len(nf) - sat_n,
            "share_flagged_pct": 100 * len(fl) / len(part),
            "share_satisfied_among_flagged_pct": 100 * sat_f / len(fl) if len(fl) else math.nan,
            "ci_low_flagged": 100 * lo_f, "ci_high_flagged": 100 * hi_f,
            "share_satisfied_among_unflagged_pct": 100 * sat_n / len(nf) if len(nf) else math.nan,
            "ci_low_unflagged": 100 * lo_n, "ci_high_unflagged": 100 * hi_n,
        })
    return pd.DataFrame(rows)


def yearly_rate(df: pd.DataFrame, group_col: str | None = None, min_texts: int = MIN_YEAR_TEXTS) -> pd.DataFrame:
    """Share of texts flagged potential_adr per calendar year (Wilson 95% CI), for years with >= min_texts texts."""
    d = df.assign(year=pd.to_datetime(df["date"]).dt.year, flagged=(df["potential_adr"] == 1).astype(int))
    d["_all"] = "All conditions"
    key = group_col or "_all"
    g = d.groupby([key, "year"])["flagged"].agg(["sum", "size"]).reset_index()
    g = g[g["size"] >= min_texts].copy()
    ci = [wilson_ci(int(k), int(n)) for k, n in zip(g["sum"], g["size"])]
    g["share_pct"] = 100 * g["sum"] / g["size"]
    g["ci_low"], g["ci_high"] = [100 * c[0] for c in ci], [100 * c[1] for c in ci]
    return g.rename(columns={key: "group", "sum": "n_flagged", "size": "n_texts"})
