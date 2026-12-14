"""Tests for src/adr/adr_extraction.py (Phase 7)."""

import pandas as pd
import pytest

from adr import adr_extraction as ax
from adr import config

ROWS = """surface_form,canonical_adr,body_system,condition_terms,status,notes
nausea,nausea,Gastrointestinal,nausea,APPROVED,
headache,headache,Nervous system,headache;migraine,APPROVED,
gained weight,weight gain,Metabolic,weight,APPROVED,
gained <num> pounds,weight gain,Metabolic,weight,APPROVED,
dry mouth,dry mouth,Gastrointestinal,dry mouth,APPROVED,
mouth,mouth thing,Gastrointestinal,mouth,APPROVED,
dizziness,dizziness,Nervous system,dizziness,APPROVED,
rash,rash,Skin,rash,APPROVED,
insomnia,insomnia,Nervous system,insomnia;sleep,APPROVED,
brash,not approved,Skin,brash,DRAFT,
"""


@pytest.fixture(scope="module")
def lex(tmp_path_factory):
    p = tmp_path_factory.mktemp("lex") / "lex.csv"
    p.write_text(ROWS, encoding="utf-8")
    return ax.load_lexicon(p)


@pytest.fixture(scope="module")
def neg():
    return ax.load_negation()


def mentions(text, lex, neg, condition="Birth Control"):
    return ax.extract_mentions(text, condition, lex, neg)


def test_negated_mention(lex, neg):
    m = mentions("i had no nausea at all.", lex, neg)
    assert [(x["canonical_adr"], x["negated"]) for x in m] == [("nausea", True)]


def test_terminator_stops_negation(lex, neg):
    m = {x["canonical_adr"]: x["negated"] for x in mentions("no headache, but terrible nausea.", lex, neg)}
    assert m == {"headache": True, "nausea": False}


def test_variant_maps_to_canonical(lex, neg):
    assert mentions("i gained weight.", lex, neg)[0]["canonical_adr"] == "weight gain"
    assert mentions("i gained 12 pounds.", lex, neg)[0]["canonical_adr"] == "weight gain"
    assert mentions("i gained 2.5 pounds.", lex, neg)[0]["surface_form"] == "gained 2.5 pounds"


def test_longest_match_wins(lex, neg):
    m = mentions("dry mouth was annoying", lex, neg)
    assert [x["canonical_adr"] for x in m] == ["dry mouth"]


def test_word_boundaries(lex, neg):
    assert mentions("a brash headacheless person", lex, neg) == []
    assert mentions("the rashes were bad", lex, neg) == []       # 'rashes' is not in this tiny lexicon


def test_negation_does_not_cross_sentences(lex, neg):
    m = {x["canonical_adr"]: x["negated"] for x in mentions("no dizziness. then i got a rash.", lex, neg)}
    assert m == {"dizziness": True, "rash": False}


def test_negation_window(lex, neg):
    far = "no one told me that after many weeks i would get a rash"
    assert mentions(far, lex, neg)[0]["negated"] is False


def test_multiword_trigger(lex, neg):
    assert mentions("i did not get nausea", lex, neg)[0]["negated"] is True


def test_condition_overlap(lex, neg):
    m = mentions("my insomnia is gone", lex, neg, condition="Insomnia")
    assert m[0]["matches_condition"] is True
    df = pd.DataFrame({"uniqueID": [1], "drugName": ["x"], "condition": ["Insomnia"],
                       "review_light": ["my insomnia is gone"]})
    _, flags = ax.extract_frame(df, lex, neg)
    assert flags.loc[0, "potential_adr"] == 0 and flags.loc[0, "n_condition_overlap"] == 1


def test_unknown_condition_never_overlaps(lex, neg):
    assert mentions("insomnia", lex, neg, condition="Unknown")[0]["matches_condition"] is False


def test_frame_counts_and_flag(lex, neg):
    df = pd.DataFrame({
        "uniqueID": [1, 2, 3, 4],
        "drugName": ["a", "a", "b", "b"],
        "condition": ["Birth Control"] * 4,
        "review_light": ["no nausea but bad headache and rash.", "no nausea.", "fine drug", None],
    })
    mentions_df, flags = ax.extract_frame(df, lex, neg)
    f = flags.set_index("uniqueID")
    assert f.loc[1, "n_adr_mentions"] == 2 and f.loc[1, "n_negated"] == 1 and f.loc[1, "potential_adr"] == 1
    assert f.loc[1, "adr_list"] == "headache; rash"
    assert f.loc[2, "potential_adr"] == 0 and f.loc[2, "n_negated"] == 1
    assert f.loc[3, "potential_adr"] == 0 and f.loc[4, "potential_adr"] == 0
    assert len(flags) == 4 and flags["uniqueID"].is_unique
    assert set(mentions_df["uniqueID"]) == {1, 2}


def test_same_text_different_condition(lex, neg):
    df = pd.DataFrame({"uniqueID": [1, 2], "drugName": ["a", "b"], "condition": ["Headache", "Birth Control"],
                       "review_light": ["my headache is bad"] * 2})
    _, flags = ax.extract_frame(df, lex, neg)
    assert list(flags["potential_adr"]) == [0, 1]


def test_draft_rows_ignored_by_default(lex):
    assert all(e.canonical != "not approved" for e in lex.groups.values())


def test_unapproved_lexicon_refused(tmp_path):
    p = tmp_path / "l.csv"
    p.write_text(ROWS.replace("APPROVED", "DRAFT"), encoding="utf-8")
    with pytest.raises(ax.LexiconNotApproved):
        ax.load_lexicon(p)


def test_duplicate_surface_form_refused(tmp_path):
    p = tmp_path / "l.csv"
    p.write_text(ROWS + "nausea,nausea,Gastrointestinal,nausea,APPROVED,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        ax.load_lexicon(p)


def test_real_draft_lexicon_loads_and_is_consistent():
    lex = ax.load_lexicon(config.ADR_LEXICON, statuses=("DRAFT", "APPROVED"))
    assert lex.n_rows > 300
    neg = ax.load_negation()
    ms = ax.extract_mentions("i had no nausea. my hair is falling out and i gained 10 pounds.", "Birth Control", lex, neg)
    got = {(m["canonical_adr"], m["negated"]) for m in ms}
    assert ("nausea", True) in got and ("weight gain", False) in got


def test_cannot_is_not_a_negation_trigger(lex, neg):
    # "I cannot bear the nausea" is a complaint, not a denial
    assert mentions("i cannot bear the nausea.", lex, neg)[0]["negated"] is False
