"""Analyse ONE new review with exactly the same steps and saved objects as the pipeline (Phase 12, D33).

normalize_light -> clean_for_tfidf -> saved TF-IDF vectorizer -> TextBlob sentiment -> lexicon extraction with
negation -> saved logistic-regression model. Nothing is re-fitted here.

The output is a screening aid for a human reader: a potential signal, not a diagnosis and not proof of cause.
"""

from __future__ import annotations

import joblib
import numpy as np

from adr import adr_extraction as ax
from adr import config, preprocessing, sentiment

DISCLAIMER = "Screening output only - a potential signal for human review, not a diagnosis or proof of causation."


def load_artifacts() -> dict:
    """Load the saved vectorizer, model, lexicon and negation rules (all produced by earlier phases)."""
    return {
        "vectorizer": joblib.load(config.MODELS / "tfidf_vectorizer.joblib"),
        "logreg": joblib.load(config.MODELS / "logreg.joblib"),
        "lexicon": ax.load_lexicon(),
        "negation": ax.load_negation(),
    }


def analyze(text: str, drug: str = "", condition: str = "Unknown", art: dict | None = None, n_terms: int = 5) -> dict:
    """Everything the pipeline would say about one review."""
    art = art or load_artifacts()
    light = preprocessing.normalize_light(text)
    clean, _ = preprocessing.clean_for_tfidf(text)
    pol = sentiment.polarity(light)
    mentions = ax.extract_mentions(light, condition, art["lexicon"], art["negation"])
    counted = sorted({m["canonical_adr"] for m in mentions if not m["negated"] and not m["matches_condition"]})
    out = {
        "drug": drug, "condition": condition, "review_light": light,
        "polarity": pol, "sentiment": sentiment.categorize(pol),
        "mentions": mentions, "potential_adr_rule": int(bool(counted)), "adr_list": counted,
        "disclaimer": DISCLAIMER,
    }
    lr = art["logreg"]
    if clean:
        x = art["vectorizer"].transform([clean])
        out["model_probability_potential_adr"] = float(lr.predict_proba(x)[0, 1])
        contrib = np.asarray(x.multiply(lr.coef_).todense()).ravel()
        names = np.asarray(art["vectorizer"].get_feature_names_out())
        order = np.argsort(-np.abs(contrib))[:n_terms]
        out["top_terms"] = [(str(names[i]), float(contrib[i])) for i in order if contrib[i] != 0]
    else:
        out["model_probability_potential_adr"] = None
        out["top_terms"] = []
    return out


def format_report(r: dict) -> str:
    """Plain-text report of an :func:`analyze` result."""
    L = [f"Drug: {r['drug'] or '(not given)'}   Condition: {r['condition']}", "",
         f"Sentiment (TextBlob): {r['sentiment']} (polarity {r['polarity']:+.2f})" if r["sentiment"] else "Sentiment: no text", "",
         "Side-effect mentions found by the word list:"]
    if not r["mentions"]:
        L.append("  none")
    for m in r["mentions"]:
        tag = "NEGATED" if m["negated"] else ("the illness being treated" if m["matches_condition"] else "counted")
        L.append(f"  - {m['canonical_adr']} (\"{m['surface_form']}\") [{tag}]: {m['sentence']}")
    L += ["", f"Rule flag: potential ADR = {r['potential_adr_rule']}" + (f"  ({'; '.join(r['adr_list'])})" if r["adr_list"] else "")]
    p = r["model_probability_potential_adr"]
    if p is not None:
        L.append(f"Classifier: probability of 'potential ADR' = {p:.2f} (trained to copy the rule; a class-balanced model, so not a real-world frequency)")
        if r["top_terms"]:
            L.append("  words that moved it most: " + ", ".join(f"{t} ({c:+.2f})" for t, c in r["top_terms"]))
    L += ["", r["disclaimer"]]
    return "\n".join(L)
