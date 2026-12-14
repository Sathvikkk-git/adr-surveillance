"""Tests for Phase 3 preprocessing. Expected answers are worked out by hand."""

from __future__ import annotations

import pandas as pd
import pytest

from adr import preprocessing as pp


@pytest.fixture
def fixes() -> pd.DataFrame:
    return pd.DataFrame({
        "raw_value": ["Bipolar Disorde", "moterol)", "3</span> users found this comment helpful."],
        "fixed_value": ["Bipolar Disorder", "Unknown", "Unknown"],
        "status": ["APPROVED"] * 3,
    })


# ---- text ---------------------------------------------------------------
def test_html_entity_and_contraction_give_have_not_ve():
    clean, fired = pp.clean_for_tfidf("I&#039;ve had no nausea")
    assert clean == "i have had no nausea"
    assert fired is False                      # root-cause fix: fallback not needed


def test_double_encoded_entity_is_decoded():
    assert pp.normalize_light("I&amp;#039;ve") == "i have"


def test_dont_and_dose():
    raw = "Don't take 20mg"
    light, clean = pp.normalize_light(raw), pp.clean_for_tfidf(raw)[0]
    assert "do not" in light and "do not" in clean
    assert "20" not in clean and clean == "do not take mg"
    assert pp.extract_doses(raw) == ["20mg"]


def test_dash_review_is_empty_after_cleaning():
    clean, _ = pp.clean_for_tfidf("-")
    assert clean == ""


def test_negation_words_survive_cleaning():
    clean, _ = pp.clean_for_tfidf("No headache, never dizzy, without rash, cannot sleep, can't focus")
    for w in ("no", "never", "without", "cannot"):
        assert w in clean.split()


def test_punctuation_kept_in_light_removed_in_clean():
    assert pp.normalize_light('"No headache, but nausea."') == "no headache, but nausea."
    assert pp.clean_for_tfidf('"No headache, but nausea."')[0] == "no headache but nausea"


def test_url_tags_possessive_and_curly_apostrophe():
    clean, _ = pp.clean_for_tfidf("My son’s doctor <b>said</b> see http://example.com now")
    assert clean == "my son doctor said see now"


@pytest.mark.parametrize("typed", ["i?ve", "i;ve", 'i"ve', "i,ve", "i' ve", "i ve", "I Ve"])
def test_typo_variants_of_ive_are_fixed_without_the_fallback(typed):
    clean, fired = pp.clean_for_tfidf(f"{typed} been on it for years")
    assert clean == "i have been on it for years"
    assert fired is False


def test_ve_fallback_catches_leftovers_and_is_logged():
    # Known side effect (finding F15): a real "ve" such as the brand CeraVe is also turned into "have".
    # It is rare (a handful of reviews), and `fired` makes every such case countable.
    clean, fired = pp.clean_for_tfidf("i use cera ve cleanser")
    assert clean == "i use cera have cleanser" and fired is True


def test_non_string_input_is_safe():
    assert pp.normalize_light(None) == "" and pp.clean_for_tfidf(float("nan")) == ("", False)
    assert pp.extract_doses(None) == []


def test_extract_doses_variants():
    assert pp.extract_doses("took 0.5 mg and 20MG, 5 mcg, 2 good days") == ["0.5 mg", "20mg", "5 mcg"]


# ---- conditions ---------------------------------------------------------
def test_conditions_fixed_missing_and_html_become_expected(fixes):
    s = pd.Series(["Bipolar Disorde", None, "ADHD", "moterol)", "3</span> users found this comment helpful.",
                   "9</span> users found this comment helpful."])
    out = pp.fix_conditions(s, fixes).tolist()
    assert out == ["Bipolar Disorder", "Unknown", "ADHD", "Unknown", "Unknown", "Unknown"]


def test_unapproved_fix_stops_the_run(fixes):
    fixes.loc[0, "status"] = "NEEDS_REVIEW"
    with pytest.raises(pp.ConditionFixesNotApproved):
        pp.fix_conditions(pd.Series(["ADHD"]), fixes)


# ---- pipeline -----------------------------------------------------------
def test_preprocess_columns_counts_and_no_mutation(tiny_reviews, fixes):
    before = tiny_reviews.copy(deep=True)
    out = pp.preprocess(tiny_reviews, "train", fixes)
    pd.testing.assert_frame_equal(tiny_reviews, before)          # input untouched
    assert len(out) == len(tiny_reviews)
    assert {"review_light", "review_clean", "dose_mentions", "is_empty_clean", "condition_raw"} <= set(out.columns)
    assert out["date"].notna().all()                              # all dates parsed
    dash = out[out["uniqueID"] == 138000].iloc[0]                 # the "-" review
    assert dash["is_empty_clean"] and dash["review_clean"] == ""
    assert out["is_empty_clean"].sum() == 1
    assert out.loc[out["uniqueID"] == 102654, "condition"].iloc[0] == "Bipolar Disorder"
    missing = out[out["uniqueID"] == 35696].iloc[0]
    assert missing["condition"] == "Unknown" and pd.isna(missing["condition_raw"])
    assert out.loc[out["uniqueID"] == 92703, "dose_mentions"].iloc[0] == "20mg"
    assert not out["ve_fallback"].any()


# ---- repeated texts (D23 = b) -------------------------------------------
def _stack():
    return pd.DataFrame({
        "uniqueID": [1, 2, 3, 4, 5],
        "split": ["train", "train", "test", "test", "test"],
        "drugName": ["Cialis", "Tadalafil", "Cialis", "Zebra", "Alpha"],
        "review": ["same text", "same text", "same text", "only test", "only test"],
    })


def test_text_groups_and_unseen_test_rows():
    out = pp.add_text_groups(_stack())
    assert out["text_group_id"].nunique() == 2
    assert out.loc[out["uniqueID"] == 3, "text_in_train"].iloc[0]          # leaked into train
    unseen = out[(out["split"] == "test") & ~out["text_in_train"]]
    assert set(unseen["uniqueID"]) == {4, 5}


def test_canonical_is_alphabetical_first_drug_one_per_group():
    out = pp.add_text_groups(_stack())
    canon = out[out["is_canonical"]]
    assert len(canon) == out["text_group_id"].nunique()
    assert set(canon["uniqueID"]) == {1, 5}      # Cialis (train) beats Tadalafil/Cialis(test); Alpha beats Zebra


def test_canonical_in_split_gives_one_per_group_per_split():
    out = pp.add_text_groups(_stack())
    c = out[out["is_canonical_in_split"]]
    assert set(c["uniqueID"]) == {1, 3, 5}       # train: Cialis; test: Cialis(#3), Alpha(#5)
    assert not c.duplicated(["text_group_id", "split"]).any()


def test_add_text_groups_does_not_mutate_input():
    df = _stack()
    before = df.copy(deep=True)
    pp.add_text_groups(df)
    pd.testing.assert_frame_equal(df, before)
