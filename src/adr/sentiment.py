"""TextBlob sentiment (Phase 6, decision D9).

Sentiment is NOT the ADR label (A16): a negative review may complain about a drug that did not work,
and a positive review may still mention a side effect. This module only measures tone, and Phase 6
checks how far that tone agrees with the star rating.

TextBlob's default analyser is a fixed word lexicon (adjective polarity with simple handling of
intensifiers and negation). It was not built for medical text, so it is a sanity-checked baseline,
not ground truth.
"""

from __future__ import annotations

import math

import pandas as pd
from textblob import TextBlob

from adr import config


def _score(text) -> tuple[float, float]:
    """(polarity, subjectivity) of one text; (nan, nan) if there is no text."""
    if not isinstance(text, str) or not text.strip():
        return math.nan, math.nan
    s = TextBlob(text).sentiment
    return float(s.polarity), float(s.subjectivity)


def polarity(text: str) -> float:
    """TextBlob polarity from -1 (very negative) to +1 (very positive); NaN for empty text."""
    return _score(text)[0]


def subjectivity(text: str) -> float:
    """TextBlob subjectivity from 0 (factual) to 1 (opinion); NaN for empty text."""
    return _score(text)[1]


def categorize(p: float, band: float = config.NEUTRAL_BAND):
    """negative (p < -band), neutral (|p| <= band) or positive (p > band); None if p is NaN.

    The +/-0.05 neutral band is a documented choice (D9), not a law of nature.
    """
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return None
    if p < -band:
        return "negative"
    if p > band:
        return "positive"
    return "neutral"


def score_frame(df: pd.DataFrame, text_col: str = "review_light",
                empty_col: str = "is_empty_clean") -> pd.DataFrame:
    """Polarity, subjectivity and category per review, as a separate table keyed by ``uniqueID``.

    Why a separate table: later stages join by ID, so a re-run of sentiment never rewrites the
    cleaned-text table. Each distinct text is scored once (a review listed under two drug names
    has one text), which gives the same numbers in about 60% of the time. Reviews with no words
    after cleaning (``empty_col``), such as "-" or "8. 5", get NaN rather than a fake neutral 0.
    """
    texts = df[text_col].where(~df[empty_col], "")
    cache = {t: _score(t) for t in texts.unique()}
    scores = texts.map(cache)
    out = pd.DataFrame({
        config.ID_COLUMN: df[config.ID_COLUMN].to_numpy(),
        "polarity": scores.map(lambda s: s[0]).to_numpy(),
        "subjectivity": scores.map(lambda s: s[1]).to_numpy(),
    })
    out["sentiment_cat"] = out["polarity"].map(categorize)
    return out
