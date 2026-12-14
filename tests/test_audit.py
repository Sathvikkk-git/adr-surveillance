"""Tests for adr.audit (Phase 2)."""

from __future__ import annotations

import pandas as pd

from adr import audit


def test_missing_and_shape(tiny_reviews):
    assert audit.missing_counts(tiny_reviews)["condition"] == 1
    assert audit.shape_and_types(tiny_reviews)["rows"] == 10


def test_duplicate_counts_separate_rows_and_texts(tiny_reviews):
    extra = tiny_reviews.iloc[[0]].assign(uniqueID=999)  # same text, new ID
    df = pd.concat([tiny_reviews, tiny_reviews.iloc[[1]], extra], ignore_index=True)
    d = audit.duplicate_counts(df)
    assert d["exact_duplicate_rows"] == 1               # row 1 copied exactly
    assert d["exact_duplicate_rows_ignoring_id"] == 2   # + the re-ID'd copy
    assert d["rows_with_repeated_review_text"] == 4
    assert d["distinct_repeated_review_texts"] == 2


def test_cross_split_overlap(tiny_reviews):
    train, test = tiny_reviews.iloc[:6], tiny_reviews.iloc[5:]
    o = audit.cross_split_overlap(train, test)
    assert o["ids_in_both_splits"] == 1
    assert o["test_rows_whose_text_is_in_train"] == 1
    assert o["pairs_with_same_drug_name"] == 1 and o["pairs_with_different_drug_name"] == 0
    assert o["distinct_review_texts_both_splits"] == 10


def test_suspicious_conditions_restores_both_ends_and_html():
    reviews = ["my bipolar disorder, cancer, vertigo and fibromyalgia"] * 25
    df = pd.DataFrame({
        "condition": ["Bipolar Disorde", "Breast Cance", "Vertig", "ibromyalgia", "Acne",
                      "3</span> users found this comment helpful.", "mance Anxiety"] + ["Acne"] * 20,
        "review": reviews + [""] * 2,
    })
    s = audit.suspicious_conditions(df)
    got = {(r.value, r.reason): r.suggested_value for r in s.itertuples()}
    assert got[("Bipolar Disorde", "lost_end_chars")] == "Bipolar Disorder"
    assert got[("Breast Cance", "lost_end_chars")] == "Breast Cancer"
    assert got[("Vertig", "lost_end_chars")] == "Vertigo"
    assert got[("ibromyalgia", "lost_start_chars")] == "Fibromyalgia"
    assert got[("mance Anxiety", "lost_start_chars")] == ""   # no evidence -> human decides
    assert got[("3</span> users found this comment helpful.", "html_fragment")] == "Unknown"
    assert not any(v == "Acne" for v, _ in got)


def test_strip_artifact_evidence_counts_edges():
    df = pd.DataFrame({"condition": ["Bipolar Disorde", "ibromyalgia", "Acne", "Fever"]})
    e = audit.strip_artifact_evidence(df)
    assert e["labels_ending_with_r"] == 1 and e["labels_starting_with_F"] == 1
    assert e["labels_starting_lowercase"] == 1


def test_html_fragment_mask_handles_missing():
    m = audit.html_fragment_mask(pd.Series(["Acne", None, "12</span> users found"]))
    assert m.tolist() == [False, False, True]


def test_date_parse_check_detects_both_formats():
    uci = audit.date_parse_check(pd.DataFrame({"date": ["May 20, 2012", "April 27, 2010"]}))
    kaggle = audit.date_parse_check(pd.DataFrame({"date": ["20-May-12", "27-Apr-10"]}))
    assert uci["format"] == "%B %d, %Y" and uci["unparsed"] == 0
    assert kaggle["format"] == "%d-%b-%y" and kaggle["unparsed"] == 0
    assert uci["min_date"] == kaggle["min_date"] == "2010-04-27"


def test_audit_split_counts_dash_review(tiny_reviews):
    r = audit.audit_split(tiny_reviews)
    assert r["reviews_equal_to_dash"] == 1
    assert r["uniqueID_unique"] is True


def test_repeated_text_breakdown_separates_brand_generic_pairs():
    df = pd.DataFrame({
        "uniqueID": [1, 2, 3, 4, 5],
        "drugName": ["Dulcolax", "Bisacodyl", "Ondansetron", "Ondansetron", "Acne drug"],
        "review": ["same A", "same A", "same B", "same B", "unique"],
        "rating": [1, 1, 10, 10, 5], "date": ["d1", "d1", "d2", "d2", "d3"],
    })
    b = audit.repeated_text_breakdown(df)
    assert b["groups"] == 2
    assert b["groups_spanning_multiple_drug_names"] == 1
    assert b["groups_same_drug_name"] == 1


def test_possible_variant_flags_plural_mismatch():
    df = pd.DataFrame({"condition": ["Extrapyramidal Reaction", "Allergic Reactions"],
                       "review": ["x", "y"]})
    s = audit.suspicious_conditions(df)
    assert s.set_index("value").loc["Extrapyramidal Reaction", "reason"] == "possible_variant"


def test_condition_fix_suggestions_merge_both_ends():
    reviews = ["frozen shoulder and fever"] * 25
    df = pd.DataFrame({"condition": ["zen Shoulde", "Typhoid Feve", "Diabetes, Type 2"] + ["Acne"] * 22,
                       "review": reviews})
    f = audit.condition_fix_suggestions(df).set_index("raw_value")
    assert f.loc["zen Shoulde", "suggested_value"] == "Frozen Shoulder"
    assert f.loc["zen Shoulde", "reason"] == "lost_end_chars+lost_start_chars"
    assert f.loc["Typhoid Feve", "suggested_value"] == "Typhoid Fever"
    assert "Diabetes, Type 2" not in f.index
