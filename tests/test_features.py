"""Tests for Phase 5 (features.py) on a tiny corpus with hand-checkable answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from adr import config, features


@pytest.fixture
def corpus() -> pd.Series:
    return pd.Series([
        "no side effects but the headache was bad",
        "not helpful at all and no change in mood",
        "the headache and nausea were terrible",
        "no nausea and great mood",
        "side effects were mild and the mood improved",
    ])


def test_stop_words_drop_filler_but_keep_negations_and_domain_words():
    stop = set(features.build_stop_words())
    assert "the" in stop and "and" in stop
    assert not (stop & config.NEGATION_KEEP)            # none of the negation words is removed
    assert not (stop & config.DOMAIN_KEEP) and "side" not in stop   # "side effects" must be possible


def test_vocabulary_keeps_negations_and_bigrams_and_drops_stop_words(corpus):
    vec = features.fit_tfidf(corpus, min_df=1, max_df=1.0)
    vocab = vec.vocabulary_
    assert "no" in vocab and "not" in vocab
    assert "no side" in vocab and "side effects" in vocab
    assert "the" not in vocab and "and" not in vocab


def test_matrix_shape_and_row_normalisation(corpus):
    vec, X = features.fit_transform_tfidf(corpus, min_df=1, max_df=1.0)
    assert X.shape == (len(corpus), len(vec.vocabulary_))
    norms = np.asarray(X.multiply(X).sum(axis=1)).ravel()
    assert np.allclose(norms, 1.0)                       # TfidfVectorizer L2-normalises each row


def test_transform_uses_the_training_vocabulary_only(corpus):
    vec = features.fit_tfidf(corpus, min_df=1, max_df=1.0)
    X_new = vec.transform(pd.Series(["completely unseen words zebra"]))
    assert X_new.shape[1] == len(vec.vocabulary_) and X_new.nnz == 0   # unseen words create no columns


def test_top_terms_functions(corpus):
    vec, X = features.fit_transform_tfidf(corpus, min_df=1, max_df=1.0)
    by_mean = features.top_terms_by_mean(X, vec, 5)
    by_df = features.top_terms_by_df(X, vec, 5)
    assert len(by_mean) == 5 and by_mean["mean_tfidf"].is_monotonic_decreasing
    assert by_df["share_of_reviews"].between(0, 1).all() and by_df["share_of_reviews"].is_monotonic_decreasing


def test_split_nlp_frames_selection_rule():
    df = pd.DataFrame({
        "uniqueID": [1, 2, 3, 4, 5, 6],
        "split": ["train", "train", "train", "test", "test", "test"],
        "is_empty_clean": [False, False, True, False, True, False],
        "is_canonical_in_split": [True, False, True, True, True, False],   # row 2 repeats row 1's text
        "review_clean": ["a", "a", "", "b", "", "b"],
    })
    train, test = features.split_nlp_frames(df)
    assert train["uniqueID"].tolist() == [1]            # one row per text; empty row 3 excluded
    assert test["uniqueID"].tolist() == [4, 6]          # every non-empty test row is kept (incl. repeat 6)
