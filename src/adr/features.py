"""TF-IDF features (Phase 5).

Rules that protect the evaluation:
* The vocabulary and IDF weights are fitted on TRAIN reviews only (A11).
* Within train, each review text is used once (``is_canonical_in_split``, D29). A review listed under
  a brand and a generic name would otherwise count twice in the IDF, and, in cross-validation,
  could sit in both the training and the validation fold, which inflates scores.
* Test reviews are only transformed, never used to fit anything. All of them are kept here;
  later phases select the unseen-text rows (``~text_in_train``) when they evaluate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from adr import config


def build_stop_words() -> list[str]:
    """scikit-learn's English stop list MINUS negation words (D6) and a few domain words (D30).

    The default list contains no/not/never/without/..., and dropping them turns "no side effects"
    into "side effects" (finding F3). It also contains "side", which would make "side effects" and
    "no side" impossible features (finding F21), so ``config.DOMAIN_KEEP`` is kept as well.
    """
    return sorted(ENGLISH_STOP_WORDS - config.NEGATION_KEEP - config.DOMAIN_KEEP)


def split_nlp_frames(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rows used to fit/train (train) and to transform (test).

    train: ``split == "train"``, non-empty ``review_clean`` and ``is_canonical_in_split`` (one row per
    review text, D29). test: every non-empty test row; the unseen-text selection is applied later.
    """
    ok = ~df["is_empty_clean"]
    train = df[(df["split"] == "train") & ok & df["is_canonical_in_split"]]
    test = df[(df["split"] == "test") & ok]
    return train, test


def fit_transform_tfidf(train_texts: pd.Series, **overrides) -> tuple[TfidfVectorizer, sparse.csr_matrix]:
    """Fit a vectorizer on ``train_texts`` and return it with the training matrix.

    Parameters come from ``config.TFIDF_PARAMS`` (decision A12); ``overrides`` exist for tests only.
    """
    params = {**config.TFIDF_PARAMS, **overrides}
    vec = TfidfVectorizer(**params, stop_words=build_stop_words())
    X = vec.fit_transform(train_texts)
    return vec, X


def fit_tfidf(train_texts: pd.Series, **overrides) -> TfidfVectorizer:
    """Fit only (see :func:`fit_transform_tfidf`)."""
    return fit_transform_tfidf(train_texts, **overrides)[0]


def top_terms_by_mean(X: sparse.spmatrix, vectorizer: TfidfVectorizer, n: int = 30) -> pd.DataFrame:
    """Terms with the highest mean TF-IDF over all rows (the metric used in the first Colab run)."""
    mean = np.asarray(X.mean(axis=0)).ravel()
    terms = vectorizer.get_feature_names_out()
    idx = np.argsort(-mean)[:n]
    return pd.DataFrame({"term": terms[idx], "mean_tfidf": mean[idx]})


def top_terms_by_df(X: sparse.spmatrix, vectorizer: TfidfVectorizer, n: int = 30) -> pd.DataFrame:
    """Terms found in the largest share of reviews (document frequency): a second view of the vocabulary."""
    share = np.asarray((X > 0).mean(axis=0)).ravel()
    terms = vectorizer.get_feature_names_out()
    idx = np.argsort(-share)[:n]
    return pd.DataFrame({"term": terms[idx], "share_of_reviews": share[idx]})
