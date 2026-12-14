"""Tests for src/adr/labeling.py (Phase 8)."""

import math

import pandas as pd
import pytest

from adr import labeling


def frame(n=40):
    return pd.DataFrame({
        "uniqueID": range(n),
        "split": ["test"] * (n - 10) + ["train"] * 10,
        "drugName": ["d"] * n, "condition": ["c"] * n,
        "review": ['"it&#039;s fine &amp; good"'] * n,
        "text_in_train": [False] * (n - 20) + [True] * 20,
        "is_canonical_in_split": [True] * n,
        "is_empty_clean": [False] * (n - 1) + [True],
    })


def test_wilson_known_values():
    lo, hi = labeling.wilson_ci(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert labeling.wilson_ci(0, 10)[0] == 0.0
    assert math.isnan(labeling.wilson_ci(0, 0)[0])


def test_eligible_rows_only_unseen_test_text():
    df = frame()
    got = labeling.eligible_rows(df)
    assert set(got["split"]) == {"test"} and not got["text_in_train"].any() and not got["is_empty_clean"].any()
    assert set(got["uniqueID"]) == set(range(0, 20))


def test_sample_is_blind_random_and_reproducible():
    df = frame()
    a = labeling.make_annotation_sample(df, 10, seed=1)
    b = labeling.make_annotation_sample(df, 10, seed=1)
    assert a.equals(b) and a["uniqueID"].is_unique and len(a) == 10
    assert list(a.columns) == labeling.ANNOTATION_COLUMNS
    assert "rating" not in a.columns and not any("potential" in c for c in a.columns)
    assert (a["human_adr"] == "").all()
    assert a["review"].iloc[0] == "it's fine & good"
    with pytest.raises(ValueError):
        labeling.make_annotation_sample(df, 500)


def gold(labels):
    return pd.DataFrame({"uniqueID": range(len(labels)), "human_adr": [str(x) for x in labels]})


def test_read_gold_rejects_blank_and_bad_labels():
    with pytest.raises(ValueError):
        labeling.read_gold(gold([1, 0, ""]))
    with pytest.raises(ValueError):
        labeling.read_gold(gold([1, 0, 2]))
    assert labeling.read_gold(gold([1, 0]))["human_adr"].tolist() == [1, 0]


def test_metrics_hand_computed():
    # human: 1 1 1 0 0 0 0 0   extractor: 1 1 0 1 0 0 0 0   -> tp 2, fn 1, fp 1, tn 4
    g = gold([1, 1, 1, 0, 0, 0, 0, 0])
    flags = pd.DataFrame({"uniqueID": range(8), "potential_adr": [1, 1, 0, 1, 0, 0, 0, 0]})
    m = labeling.extractor_metrics(g, flags, n_boot=200)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 4)
    assert m["precision"]["value"] == pytest.approx(2 / 3) and m["recall"]["value"] == pytest.approx(2 / 3)
    assert m["f1"]["value"] == pytest.approx(2 / 3) and m["accuracy"]["value"] == pytest.approx(6 / 8)
    assert m["precision"]["ci95_low"] < 2 / 3 < m["precision"]["ci95_high"]
    assert m["f1"]["ci95_low"] <= m["f1"]["value"] <= m["f1"]["ci95_high"]
    assert m["confusion_rows_human_0_1_cols_extractor_0_1"] == [[4, 1], [1, 2]]


def test_metrics_missing_flags_refused():
    with pytest.raises(ValueError):
        labeling.extractor_metrics(gold([1, 0]), pd.DataFrame({"uniqueID": [0], "potential_adr": [1]}), n_boot=10)
