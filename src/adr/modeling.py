"""Screening classifiers for "potential ADR" (Phase 11, decisions D12, D13, D29, D33).

The label is the lexicon rule's flag (a WEAK label, D12), not a human judgement, so a model scored only against
it measures how well it copies the rule. The honest score is on the human-labelled gold set (Phase 8).
Everything here is fitted on training rows only (one row per distinct text, D29).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from adr import config


def get_labels(ids: np.ndarray, flags: pd.DataFrame) -> np.ndarray:
    """``potential_adr`` aligned to the matrix row order through ``uniqueID`` (never through position)."""
    f = flags.set_index(config.ID_COLUMN)["potential_adr"]
    missing = pd.Index(ids).difference(f.index)
    if len(missing):
        raise ValueError(f"{len(missing)} matrix rows have no flag, e.g. {list(missing[:5])}")
    return f.loc[ids].to_numpy().astype(int)


def train_logreg(X, y, seed: int = config.RANDOM_STATE) -> GridSearchCV:
    """Class-balanced logistic regression; C chosen by 3-fold CV on F1. X has one row per text, so no text sits in
    both a training and a validation fold and plain StratifiedKFold is leakage-safe."""
    grid = GridSearchCV(
        LogisticRegression(class_weight="balanced", max_iter=2000, solver="liblinear", random_state=seed),
        {"C": [0.1, 1, 10]}, cv=StratifiedKFold(3, shuffle=True, random_state=seed), scoring="f1", n_jobs=1)
    return grid.fit(X, y)


def make_random_forest(n_estimators: int = 150, k_features: int = 2000, seed: int = config.RANDOM_STATE) -> Pipeline:
    """chi-square feature selection (2,000 of 10,000 columns) then a class-balanced random forest. The selector is
    inside the pipeline, so it is fitted on training data only. 150 trees, leaf size 5 and half the rows per tree (the
    plan said 200 trees, leaf 2): the full size took over 3 minutes per fit on a 2-CPU laptop (D40)."""
    return Pipeline([
        ("select", SelectKBest(chi2, k=k_features)),
        ("rf", RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=5, max_samples=0.5,
                                      class_weight="balanced", n_jobs=2, random_state=seed)),
    ])


def out_of_fold_scores(estimator, X, y, seed: int = config.RANDOM_STATE) -> np.ndarray:
    """Cross-validated scores for every training row (each row scored by a model that did not see it)."""
    method = "decision_function" if hasattr(estimator, "decision_function") else "predict_proba"
    s = cross_val_predict(estimator, X, y, cv=StratifiedKFold(3, shuffle=True, random_state=seed), method=method, n_jobs=1)
    return s[:, 1] if s.ndim == 2 else s


def top_coefficients(logreg: LogisticRegression, vectorizer, n: int = 25) -> pd.DataFrame:
    """Terms pushing most towards (``potential ADR``) and away from the positive class."""
    names = np.asarray(vectorizer.get_feature_names_out())
    coef = logreg.coef_.ravel()
    order = np.argsort(coef)
    pos = [(names[i], float(coef[i]), "towards potential ADR") for i in order[::-1][:n]]
    neg = [(names[i], float(coef[i]), "away from potential ADR") for i in order[:n]]
    return pd.DataFrame(pos + neg, columns=["term", "coefficient", "direction"])
