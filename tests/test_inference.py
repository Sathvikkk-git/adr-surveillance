"""Tests for src/adr/inference.py (Phase 12). Skipped when the pipeline has not produced its saved objects."""

import pytest

from adr import config, inference

pytestmark = pytest.mark.skipif(
    not ((config.MODELS / "logreg.joblib").exists() and (config.MODELS / "tfidf_vectorizer.joblib").exists() and config.ADR_LEXICON.exists()),
    reason="saved models not available")


@pytest.fixture(scope="module")
def art():
    return inference.load_artifacts()


def test_nausea_counted_headache_negated(art):
    r = inference.analyze("Helped my mood but I had terrible nausea and no headaches.", "Sertraline", "Depression", art)
    by = {m["canonical_adr"]: m["negated"] for m in r["mentions"]}
    assert by == {"nausea": False, "headache": True}
    assert r["potential_adr_rule"] == 1 and r["adr_list"] == ["nausea"]
    assert 0 <= r["model_probability_potential_adr"] <= 1 and r["top_terms"]


def test_no_side_effects_review(art):
    r = inference.analyze("Works great, no side effects at all.", "X", "Acne", art)
    assert r["potential_adr_rule"] == 0 and r["model_probability_potential_adr"] < 0.5


def test_condition_rule_and_report_text(art):
    r = inference.analyze("My insomnia is gone.", "Zolpidem", "Insomnia", art)
    assert r["potential_adr_rule"] == 0
    rep = inference.format_report(r)
    assert inference.DISCLAIMER in rep and "illness being treated" in rep


def test_empty_text(art):
    r = inference.analyze("", "X", "Acne", art)
    assert r["model_probability_potential_adr"] is None and r["mentions"] == []
