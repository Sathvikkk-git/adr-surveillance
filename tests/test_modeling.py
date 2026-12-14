"""Tests for src/adr/modeling.py and src/adr/evaluation.py (Phase 11)."""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from adr import evaluation as ev
from adr import modeling as md


class FakeVec:
    def get_feature_names_out(self):
        return np.array(["nausea", "great", "the", "rash"])


def toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.random((n, 4)) * 0.2
    X[:, 0] += 0.8 * y                      # column 0 ("nausea") is informative
    return sp.csr_matrix(X), y


def test_get_labels_aligned_by_id_and_missing_refused():
    flags = pd.DataFrame({"uniqueID": [3, 1, 2], "potential_adr": [1, 0, 1]})
    assert md.get_labels(np.array([1, 2, 3]), flags).tolist() == [0, 1, 1]
    with pytest.raises(ValueError):
        md.get_labels(np.array([1, 9]), flags)


def test_logreg_learns_and_top_coefficients():
    X, y = toy()
    g = md.train_logreg(X, y)
    assert g.best_estimator_.score(X, y) > 0.9 and g.best_params_["C"] in (0.1, 1, 10)
    top = md.top_coefficients(g.best_estimator_, FakeVec(), n=2)
    assert top.iloc[0]["term"] == "nausea" and top.iloc[0]["direction"] == "towards potential ADR"
    assert len(top) == 4 and (top[top.direction.str.startswith("towards")].coefficient.diff().dropna() <= 0).all()


def test_random_forest_pipeline_fits_and_selects():
    X, y = toy()
    rf = md.make_random_forest(n_estimators=20, k_features=2).fit(X, y)
    assert rf.score(X, y) > 0.9 and rf.named_steps["select"].get_support().sum() == 2


def test_out_of_fold_scores_are_honest():
    X, y = toy()
    s = md.out_of_fold_scores(md.train_logreg(X, y).best_estimator_, X, y)
    assert s.shape == (len(y),) and ev.evaluate(y, (s > 0).astype(int), s)["roc_auc"] > 0.9


def test_evaluate_hand_computed():
    m = ev.evaluate([1, 1, 1, 0, 0, 0, 0, 0], [1, 1, 0, 1, 0, 0, 0, 0], [0.9, 0.8, 0.4, 0.6, 0.1, 0.2, 0.1, 0.3])
    assert m["confusion_rows_true_0_1_cols_pred_0_1"] == [[4, 1], [1, 2]]
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3) and m["f1"] == pytest.approx(2 / 3)
    assert 0.5 < m["roc_auc"] <= 1


def test_bootstrap_interval_contains_point_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    p = np.where(rng.random(400) < 0.85, y, 1 - y)
    m, ci = ev.evaluate(y, p), ev.bootstrap_ci(y, p, n_boot=300)
    assert ci["f1_ci95"][0] <= m["f1"] <= ci["f1_ci95"][1] and ci["precision_ci95"][0] <= m["precision"] <= ci["precision_ci95"][1]


def test_recall_oriented_threshold():
    y = np.array([1] * 10 + [0] * 10)
    s = np.concatenate([np.linspace(0.5, 1.0, 10), np.linspace(0.0, 0.6, 10)])
    t = ev.recall_oriented_threshold(y, s, 0.9)
    assert ((s >= t) & (y == 1)).sum() / 10 >= 0.9
    assert t > s[y == 1].min()                       # not simply "predict everything"
