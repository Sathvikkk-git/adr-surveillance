"""Gold set for validating the ADR extractor (Phase 8, decisions D14, D25, D26, D35).

A human labels 300 randomly drawn reviews BLIND (the file shows no extractor output and no rating).
The extractor is then scored against those labels. With 300 reviews the scores are uncertain, so
every proportion carries a 95% Wilson interval and F1 carries a bootstrap interval.

The gold set must never be used to tune the lexicon (a tuned-on set no longer measures new reviews).
"""

from __future__ import annotations

import html
import math

import numpy as np
import pandas as pd

from adr import config

ANNOTATION_COLUMNS = [config.ID_COLUMN, "drugName", "condition", "review", "human_adr", "human_terms", "notes"]


def readable(raw: str) -> str:
    """The review as a person reads it: HTML entities decoded, surrounding quotes removed."""
    return html.unescape(html.unescape(str(raw))).strip().strip('"').strip()


def eligible_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Unseen-text test rows (text not in train, D23/D26), one row per text within the split, non-empty."""
    m = (df["split"] == "test") & (~df["text_in_train"]) & df["is_canonical_in_split"] & (~df["is_empty_clean"])
    return df[m]


def make_annotation_sample(df: pd.DataFrame, n: int = config.GOLD_SAMPLE_SIZE,
                           seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Simple random sample (not stratified: that keeps precision AND recall estimable without
    reweighting) of ``n`` eligible reviews, in random order, with empty label columns."""
    pool = eligible_rows(df)
    if len(pool) < n:
        raise ValueError(f"only {len(pool)} eligible reviews, cannot sample {n}")
    s = pool.sample(n, random_state=seed)
    out = pd.DataFrame({config.ID_COLUMN: s[config.ID_COLUMN].to_numpy(), "drugName": s["drugName"].to_numpy(),
                        "condition": s["condition"].to_numpy(), "review": [readable(r) for r in s["review"]]})
    out["human_adr"] = ""
    out["human_terms"] = ""
    out["notes"] = ""
    return out[ANNOTATION_COLUMNS]


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n (nan, nan when n = 0)."""
    if n <= 0:
        return (math.nan, math.nan)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def read_gold(df: pd.DataFrame) -> pd.DataFrame:
    """Check a filled annotation table: every row needs human_adr of 0 or 1. Returns it with an int column."""
    g = df.copy()
    labels = pd.to_numeric(g["human_adr"], errors="coerce")
    bad = g.loc[~labels.isin([0, 1]), config.ID_COLUMN].tolist()
    if bad:
        raise ValueError(f"{len(bad)} rows have no valid human_adr (must be 0 or 1); first IDs: {bad[:10]}")
    if g[config.ID_COLUMN].duplicated().any():
        raise ValueError("duplicate uniqueID in the gold file")
    g["human_adr"] = labels.astype(int)
    return g


def _prop(k: int, n: int) -> dict:
    lo, hi = wilson_ci(k, n)
    return {"value": (k / n if n else math.nan), "ci95_low": lo, "ci95_high": hi, "k": int(k), "n": int(n)}


def extractor_metrics(gold: pd.DataFrame, flags: pd.DataFrame, n_boot: int = 2000,
                      seed: int = config.RANDOM_STATE) -> dict:
    """Score ``potential_adr`` against ``human_adr``. Precision, recall, accuracy and the human
    positive rate use Wilson intervals; F1 uses a bootstrap over the reviews."""
    g = read_gold(gold)[[config.ID_COLUMN, "human_adr"]].merge(
        flags[[config.ID_COLUMN, "potential_adr"]], on=config.ID_COLUMN, how="left", validate="one_to_one")
    if g["potential_adr"].isna().any():
        raise ValueError("some gold reviews are missing from the extractor flags")
    y, p = g["human_adr"].to_numpy(), g["potential_adr"].astype(int).to_numpy()
    tp, fp = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum())
    fn, tn = int(((p == 0) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
    n = len(g)

    def f1(tp_, fp_, fn_):
        return 2 * tp_ / (2 * tp_ + fp_ + fn_) if (2 * tp_ + fp_ + fn_) else math.nan

    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy, pp = y[idx], p[idx]
        boots.append(f1(int(((pp == 1) & (yy == 1)).sum()), int(((pp == 1) & (yy == 0)).sum()),
                        int(((pp == 0) & (yy == 1)).sum())))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {
        "n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "confusion_rows_human_0_1_cols_extractor_0_1": [[tn, fp], [fn, tp]],
        "precision": _prop(tp, tp + fp), "recall": _prop(tp, tp + fn), "accuracy": _prop(tp + tn, n),
        "f1": {"value": f1(tp, fp, fn), "ci95_low": float(lo), "ci95_high": float(hi), "method": f"bootstrap, {n_boot} resamples"},
        "human_positive_rate": _prop(int(y.sum()), n),
        "extractor_positive_rate": _prop(int(p.sum()), n),
        "baseline_flag_everything": {"precision": int(y.sum()) / n, "recall": 1.0},
    }
