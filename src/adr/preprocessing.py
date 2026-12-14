"""Text cleaning, condition fixing, dose extraction and duplicate-text tagging (Phase 3).

Design in one paragraph: every review gets two cleaned versions (D8).
``review_light`` keeps punctuation, so sentence splitting, negation detection and
TextBlob still work; ``review_clean`` is letters-only for TF-IDF. Both start from the
same ``normalize_light`` step, which decodes HTML *before* anything else (D7) - the
original ``ve`` bug came from stripping punctuation before decoding ``I&#039;ve``.
Functions here are pure: they take data and return new data, never mutate inputs and
never touch the disk (file reading/writing lives in ``scripts/03_preprocess.py``).
"""

from __future__ import annotations

import html
import re

import pandas as pd

from adr import config
from adr.audit import html_fragment_mask

UNKNOWN = "Unknown"

# --------------------------------------------------------------------------- text
# Applied to lower-cased text, specific forms before the general "n't" rule.
CONTRACTIONS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bcan't\b"), "cannot"),
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bshan't\b"), "shall not"),
    (re.compile(r"\b(\w+)n't\b"), r"\1 not"),          # don't -> do not, isn't -> is not
    (re.compile(r"\b(it|that|there|what|he|she|here|who)'s\b"), r"\1 is"),
    # "i've" typed with the wrong mark or a space: i?ve, i;ve, i"ve, i,ve, i' ve, i ve (finding F15)
    (re.compile(r"\b(i|you|we|they|who|would|could|should|might|must)\s*['\"?;,.`]?\s*ve\b"), r"\1 have"),
    (re.compile(r"'ve\b"), " have"),
    (re.compile(r"'re\b"), " are"),
    (re.compile(r"'ll\b"), " will"),
    (re.compile(r"'d\b"), " would"),
    (re.compile(r"\bi'm\b"), "i am"),
    (re.compile(r"'m\b"), " am"),
]
_APOSTROPHES = re.compile(r"[’‘´`]")
_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_TAG = re.compile(r"<[^>]+>")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_POSSESSIVE = re.compile(r"'s\b")
_NON_LETTER = re.compile(r"[^a-z\s]")
_VE = re.compile(r"\bve\b")
_SPACES = re.compile(r"\s+")
_DOSE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:mcg|mg|ml|iu|units?|g)\b", re.IGNORECASE)


def _as_text(text) -> str:
    return text if isinstance(text, str) else ""


def normalize_light(text: str) -> str:
    """Decode, lower-case and expand contractions but KEEP punctuation (-> ``review_light``).

    Why this order: HTML entities are decoded first (twice, because some are
    double-encoded), apostrophes are made uniform, and only then are contractions
    expanded - so ``I&#039;ve`` becomes ``i have`` and never ``i ve`` (D7).
    """
    t = html.unescape(html.unescape(_as_text(text))).strip().strip('"').strip()
    t = _APOSTROPHES.sub("'", t).lower()
    for pattern, repl in CONTRACTIONS:
        t = pattern.sub(repl, t)
    return _SPACES.sub(" ", t).strip()


def clean_for_tfidf(text: str) -> tuple[str, bool]:
    """Letters-only text for TF-IDF (-> ``review_clean``) and whether the ``ve`` fallback fired.

    Starts from :func:`normalize_light`, then removes URLs, HTML tags, numbers (so
    ``20mg`` becomes ``mg``; doses are kept separately by :func:`extract_doses`) and
    everything that is not a letter. Negation words survive: stop-word removal
    happens later in TF-IDF with a list that keeps them (D6).

    The ``\\bve\\b -> have`` rule is only a safety net. It returns True when it had to
    act, so the pipeline can report how often the root-cause fix was not enough.
    """
    return _clean_from_light(normalize_light(text))


def _clean_from_light(light: str) -> tuple[str, bool]:
    """Second half of :func:`clean_for_tfidf`, reusable when ``review_light`` already exists."""
    t = _URL.sub(" ", light)
    t = _TAG.sub(" ", t)
    t = _NUMBER.sub(" ", t)
    t = _POSSESSIVE.sub("", t)      # "son's" -> "son" (not "son s")
    t = t.replace("'", "")          # "o'clock" -> "oclock"
    t = _NON_LETTER.sub(" ", t)
    fired = bool(_VE.search(t))
    t = _VE.sub("have", t)
    return _SPACES.sub(" ", t).strip(), fired


def extract_doses(raw_text: str) -> list[str]:
    """Dose mentions such as ``20mg`` or ``0.5 mg`` from the raw text (D5).

    Numbers are removed from ``review_clean``; this keeps the dosage information in a
    separate column instead of throwing it away. Matches are lower-cased.
    """
    t = html.unescape(_as_text(raw_text))
    return [_SPACES.sub(" ", m.group(0).lower()) for m in _DOSE.finditer(t)]


# ---------------------------------------------------------------------- conditions
class ConditionFixesNotApproved(ValueError):
    """Raised when ``condition_fixes.csv`` still has rows that are not APPROVED (D24)."""


def fix_conditions(s: pd.Series, fixes: pd.DataFrame) -> pd.Series:
    """Apply the hand-approved label fixes, map HTML fragments and missing values to Unknown.

    Only ``status == "APPROVED"`` rows are used, and the function STOPS if any row is
    not approved, listing them (D24) - an unreviewed guess must never reach the data.
    Order: mapping file -> HTML fragments the file missed -> missing -> ``Unknown``.
    """
    status = fixes["status"].astype(str).str.strip()
    bad = fixes.loc[status != "APPROVED", "raw_value"].tolist()
    if bad:
        raise ConditionFixesNotApproved(
            f"{len(bad)} condition fix(es) are not APPROVED (D24), e.g. {bad[:5]}")
    mapping = dict(zip(fixes["raw_value"], fixes["fixed_value"]))
    out = s.map(lambda v: mapping.get(v, v) if isinstance(v, str) else v)
    out = out.mask(html_fragment_mask(out), UNKNOWN)
    return out.fillna(UNKNOWN)


# --------------------------------------------------------------------------- dates
def parse_dates(s: pd.Series) -> pd.Series:
    """Parse ``date`` with whichever known format (UCI or Kaggle copy, D20) fits best."""
    best = None
    for fmt in config.DATE_FORMATS:
        parsed = pd.to_datetime(s, format=fmt, errors="coerce")
        failures = int(parsed.isna().sum())
        if best is None or failures < best[0]:
            best = (failures, parsed)
    return best[1]


# ------------------------------------------------------------------------ pipeline
def preprocess(df: pd.DataFrame, split: str, fixes: pd.DataFrame) -> pd.DataFrame:
    """Return a NEW table with cleaned text, fixed conditions and parsed dates.

    The input is never modified (the raw frame stays available for auditing, A9).
    ``condition_raw`` keeps the original label; ``ve_fallback`` records whether the
    safety-net rule had to act on that review.
    """
    review = df["review"]
    light = review.map(normalize_light)
    cleaned = light.map(_clean_from_light)      # reuse `light`: avoids decoding every review twice
    clean = cleaned.map(lambda x: x[0])
    out = pd.DataFrame({
        config.ID_COLUMN: df[config.ID_COLUMN].to_numpy(),
        "split": split,
        "drugName": df["drugName"].to_numpy(),
        "condition": fix_conditions(df["condition"], fixes).to_numpy(),
        "condition_raw": df["condition"].to_numpy(),
        "review": review.to_numpy(),
        "review_light": light.to_numpy(),
        "review_clean": clean.to_numpy(),
        "dose_mentions": review.map(lambda t: "; ".join(extract_doses(t))).to_numpy(),
        "rating": df["rating"].to_numpy(),
        "date": parse_dates(df["date"]).to_numpy(),
        "usefulCount": df["usefulCount"].to_numpy(),
        "n_words_clean": clean.map(lambda t: len(t.split())).to_numpy(),
        "is_empty_clean": (clean == "").to_numpy(),
        "ve_fallback": cleaned.map(lambda x: x[1]).to_numpy(),
    })
    return out


# ------------------------------------------------------------- repeated texts (D23)
def add_text_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Tag reviews that share the same text so later phases can count each review once (D23 = b).

    Needs the train and test frames stacked (``split`` column). Adds:

    * ``text_group_id`` - same raw review text = same id.
    * ``text_in_train`` - the group contains at least one train row. A test row with
      ``text_in_train == False`` belongs to the **unseen-text test set**.
    * ``is_canonical`` - exactly one row per group across all data (statistics, graphs):
      alphabetically first ``drugName``, ties -> train before test, then lowest ``uniqueID``.
    * ``is_canonical_in_split`` - exactly one row per group *within each split*
      (classifier training and evaluation, where train and test must stay separate).
    """
    out = df.copy()
    out["text_group_id"] = pd.factorize(out["review"])[0]
    train_groups = set(out.loc[out["split"] == "train", "text_group_id"])
    out["text_in_train"] = out["text_group_id"].isin(train_groups)
    order = out.assign(_drug=out["drugName"].str.casefold(),
                       _split=(out["split"] != "train").astype(int))
    first_all = order.sort_values(
        ["text_group_id", "_drug", "_split", config.ID_COLUMN]).drop_duplicates("text_group_id").index
    first_split = order.sort_values(
        ["text_group_id", "split", "_drug", config.ID_COLUMN]).drop_duplicates(
        ["text_group_id", "split"]).index
    out["is_canonical"] = out.index.isin(first_all)
    out["is_canonical_in_split"] = out.index.isin(first_split)
    return out
