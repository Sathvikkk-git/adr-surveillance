"""Tests for the drug explorer logic on a tiny made-up table (no data files needed)."""
import pandas as pd
import pytest

from adr.explorer import Explorer


@pytest.fixture()
def ex():
    rv = pd.DataFrame({
        "uniqueID": [1, 2, 3, 4], "drugName": ["A", "A", "A", "B"], "condition": ["Pain", "Pain", "Acne", "Pain"],
        "review_light": ["nausea and headache", "no nausea at all", "works well", "dizzy"],
        "rating": [5, 9, 10, 4], "date": pd.to_datetime(["2020-01-01", "2020-02-01", "2020-03-01", "2020-04-01"]),
        "polarity": [-0.1, 0.2, 0.5, -0.3], "potential_adr": [1, 0, 0, 1], "adr_list": ["headache; nausea", "", "", "dizziness"]})
    mm = pd.DataFrame({
        "uniqueID": [1, 1, 2, 3, 4], "drugName": ["A", "A", "A", "A", "B"], "condition": ["Pain", "Pain", "Pain", "Acne", "Pain"],
        "canonical_adr": ["nausea", "headache", "nausea", "acne", "dizziness"], "body_system": ["GI", "Neuro", "GI", "Skin", "Neuro"],
        "surface_form": ["nausea", "headache", "nausea", "acne", "dizzy"], "negated": [False, False, True, False, False],
        "matches_condition": [False, False, False, True, False], "sentence": ["nausea and headache"] * 2 + ["no nausea at all", "acne", "dizzy"]})
    sg = pd.DataFrame({"drugName": ["A"], "canonical_adr": ["nausea"], "rate_others_pct": [10.0], "ROR": [3.0], "ROR_ci_low": [1.5], "strict_signal": [True]})
    return Explorer(rv, mm, sg)


def test_drug_list_sorted_by_size(ex):
    assert [d["name"] for d in ex.drugs()] == ["A", "B"] and ex.drugs()[0]["n"] == 3


def test_profile_counts_only_real_mentions(ex):
    p = ex.profile("A")
    assert p["n_reviews"] == 3 and p["n_flagged"] == 1 and p["pct_flagged"] == 33.3
    adrs = {a["adr"]: a for a in p["top_adrs"]}
    assert set(adrs) == {"nausea", "headache"}            # negated and condition-overlap mentions are not counted
    assert adrs["nausea"]["n_reviews"] == 1 and adrs["nausea"]["ROR"] == 3.0 and adrs["nausea"]["strict_signal"] is True
    assert adrs["headache"]["ROR"] is None                # not in the signal table


def test_reviews_filters_and_paging(ex):
    assert ex.reviews_of("A")["total"] == 3
    assert ex.reviews_of("A", adr="nausea")["total"] == 1
    assert ex.reviews_of("A", flagged="0")["total"] == 2
    assert ex.reviews_of("A", q="WORKS")["total"] == 1
    r = ex.reviews_of("A", page=2, per_page=2)
    assert len(r["rows"]) == 1 and r["rows"][0]["date"] == "2020-01-01"      # newest first, second page
    assert ex.reviews_of("A", per_page=999)["per_page"] == 50


def test_unknown_drug_raises(ex):
    with pytest.raises(KeyError):
        ex.profile("Z")


def test_missing_columns_rejected():
    with pytest.raises(ValueError):
        Explorer(pd.DataFrame({"uniqueID": [1]}), pd.DataFrame())


def test_funnel_counts_each_stage(ex):
    f = ex.funnel("A")
    assert f == {"reviews": 3, "with_word_list_match": 3, "dropped_negated": 1, "dropped_illness": 1, "counted": 1, "flagged": 1}


def test_pick_example_is_deterministic_and_cycles(ex):
    a, b = ex.pick_example("A", 0), ex.pick_example("A", 0)
    assert a == b and a["uniqueID"] in (1, 2, 3) and ex.pick_example("A", 99)["uniqueID"] in (1, 2, 3)


def test_funnel_bars_add_up(ex):
    f = ex.funnel("A")
    assert f["with_word_list_match"] == f["counted"] + f["dropped_negated"] + f["dropped_illness"]
