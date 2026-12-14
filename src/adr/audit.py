"""Phase 2 — data-quality audit.

Every function is pure: it takes a DataFrame and returns numbers or a small
table. Nothing here changes the data. The audit exists so that every later
cleaning decision (Phase 3) points back to a measured problem.
"""

from __future__ import annotations

import re

import pandas as pd

from adr import config

# A condition value that is really a scraped page fragment, e.g.
# "3</span> users found this comment helpful."
_HTML_FRAGMENT = re.compile(r"</?\w+[^>]*>|users found this comment helpful", re.IGNORECASE)


def shape_and_types(df: pd.DataFrame) -> dict:
    """Rows, columns and the pandas dtype of each column."""
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
    }


def missing_counts(df: pd.DataFrame) -> dict[str, int]:
    """Number of missing (NaN/None) values per column."""
    return {c: int(n) for c, n in df.isna().sum().items()}


def duplicate_counts(df: pd.DataFrame, text_col: str = "review") -> dict[str, int]:
    """Exact duplicate rows, and repeated review *texts*.

    Exact-row duplicates only catch rows identical in every column. The same
    text posted twice (different ID or date) is a near-duplicate that can
    inflate test scores if it appears on both sides of a split.
    """
    text = df[text_col]
    dup_text_mask = text.duplicated(keep=False)
    return {
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "exact_duplicate_rows_ignoring_id": int(
            df.drop(columns=[config.ID_COLUMN], errors="ignore").duplicated().sum()
        ),
        "rows_with_repeated_review_text": int(dup_text_mask.sum()),
        "distinct_repeated_review_texts": int(text[dup_text_mask].nunique()),
        "extra_copies_of_review_text": int(text.duplicated().sum()),
    }


def repeated_text_breakdown(df: pd.DataFrame, text_col: str = "review") -> dict[str, int]:
    """Explain WHY review texts repeat.

    Drugs.com shows one review on both the brand page and the generic page
    (e.g. "Dulcolax" and "Bisacodyl"), so the dataset contains the same text
    under two drug names. That double-counts reviews in per-drug statistics.
    """
    dup = df[df[text_col].duplicated(keep=False)]
    if dup.empty:
        return {"groups": 0, "groups_spanning_multiple_drug_names": 0,
                "groups_same_drug_name": 0, "groups_rating_differs": 0,
                "groups_date_differs": 0, "largest_group": 0}
    g = dup.groupby(text_col).agg(n=(config.ID_COLUMN, "size"), drugs=("drugName", "nunique"),
                                  ratings=("rating", "nunique"), dates=("date", "nunique"))
    return {
        "groups": int(len(g)),
        "groups_spanning_multiple_drug_names": int((g.drugs > 1).sum()),
        "groups_same_drug_name": int((g.drugs == 1).sum()),
        "groups_rating_differs": int((g.ratings > 1).sum()),
        "groups_date_differs": int((g.dates > 1).sum()),
        "largest_group": int(g.n.max()),
    }


def repeated_text_examples(df: pd.DataFrame, n: int = 5, text_col: str = "review") -> pd.DataFrame:
    """A few repeated-text groups that span different drug names, for the report."""
    dup = df[df[text_col].duplicated(keep=False)]
    multi = dup.groupby(text_col)["drugName"].transform("nunique") > 1
    keep = dup[multi].drop_duplicates(subset=[text_col]).head(n)[text_col]
    cols = [config.ID_COLUMN, "drugName", "condition", "rating", "date", "usefulCount"]
    out = dup[dup[text_col].isin(keep)].sort_values([text_col, "drugName"])[cols + [text_col]]
    out[text_col] = out[text_col].str.slice(0, 80)
    return out


def id_is_unique(df: pd.DataFrame) -> bool:
    """True if ``uniqueID`` has no repeats within this split."""
    return bool(df[config.ID_COLUMN].is_unique)


def cross_split_overlap(train: pd.DataFrame, test: pd.DataFrame,
                        text_col: str = "review") -> dict[str, int]:
    """IDs and review texts that appear in BOTH splits (possible leakage)."""
    ids = set(train[config.ID_COLUMN]) & set(test[config.ID_COLUMN])
    texts = set(train[text_col]) & set(test[text_col])
    pairs = test[[text_col, "drugName"]].merge(
        train[[text_col, "drugName"]], on=text_col, suffixes=("_test", "_train"))
    both = pd.concat([train[text_col], test[text_col]])
    return {
        "ids_in_both_splits": len(ids),
        "review_texts_in_both_splits": len(texts),
        "test_rows_whose_text_is_in_train": int(test[text_col].isin(set(train[text_col])).sum()),
        "matching_train_test_pairs": int(len(pairs)),
        "pairs_with_different_drug_name": int((pairs.drugName_test != pairs.drugName_train).sum()),
        "pairs_with_same_drug_name": int((pairs.drugName_test == pairs.drugName_train).sum()),
        "total_rows_both_splits": int(len(both)),
        "distinct_review_texts_both_splits": int(both.nunique()),
    }


def numeric_ranges(df: pd.DataFrame, cols=("rating", "usefulCount")) -> dict[str, dict]:
    """Min, max, mean and median of numeric columns."""
    out = {}
    for c in cols:
        s = df[c]
        out[c] = {"min": float(s.min()), "max": float(s.max()),
                  "mean": round(float(s.mean()), 4), "median": float(s.median())}
    return out


def text_length_stats(df: pd.DataFrame, col: str = "review") -> dict[str, dict]:
    """Length of raw text in characters and in whitespace-separated words."""
    chars = df[col].str.len()
    words = df[col].str.split().str.len()
    def summary(s: pd.Series) -> dict:
        return {"mean": round(float(s.mean()), 2), "median": float(s.median()),
                "min": int(s.min()), "max": int(s.max())}
    return {"characters": summary(chars), "words": summary(words)}


def top_values(df: pd.DataFrame, col: str, n: int = 10) -> pd.DataFrame:
    """The ``n`` most frequent values of ``col`` with counts (missing values excluded)."""
    vc = df[col].value_counts().head(n)
    return pd.DataFrame({col: vc.index, "reviews": vc.to_numpy()})


# Characters the original scraper appears to have stripped from BOTH ends of
# condition labels (no label starts with F/o/r or ends with o/r). Consistent with
# calling str.strip("For ") on text like "For Bipolar Disorder" (cause unverified).
STRIPPED_CHARS = "For "
_TAIL_CANDIDATES = ("r", "o", "or", "ro", "rr", "oo")
_HEAD_CANDIDATES = ("F", "Fo", "Fr", "For", "Fro", "Foo", "Forr")


def strip_artifact_evidence(df: pd.DataFrame, col: str = "condition") -> dict[str, int]:
    """Count distinct labels that start/end with each stripped character.

    If the labels were scraped correctly, many conditions would start with "F"
    (Fibromyalgia, Fatigue) or end with "r" (Disorder, Cancer). Zero is evidence
    that these characters were stripped.
    """
    values = {v for v in df[col].dropna() if not _HTML_FRAGMENT.search(v)}
    out = {"distinct_labels": len(values)}
    for ch in sorted(set(STRIPPED_CHARS.strip()) | {" "}):
        name = "space" if ch == " " else ch
        out[f"labels_starting_with_{name}"] = sum(v.startswith(ch) for v in values)
        out[f"labels_ending_with_{name}"] = sum(v.endswith(ch) for v in values)
    out["labels_starting_lowercase"] = sum(v[:1].islower() for v in values)
    return out


def _best_completion(word: str, ref: dict[str, int], candidates, at_end: bool,
                     min_ref_count: int, ratio: float) -> str | None:
    """Most frequent completion of ``word`` in the reference vocabulary, if convincing."""
    w = word.lower()
    best, best_n = None, 0
    for c in candidates:
        full = (w + c.lower()) if at_end else (c.lower() + w)
        n = ref.get(full, 0)
        if n > best_n:
            best, best_n = c, n
    if best is not None and best_n >= min_ref_count and best_n > ratio * ref.get(w, 0):
        return best
    return None


def word_counts(texts: pd.Series) -> dict[str, int]:
    """Lower-case word frequencies over a text column (used as a spelling reference)."""
    counts: dict[str, int] = {}
    for t in texts.dropna():
        for w in re.findall(r"[a-z]+", t.lower()):
            counts[w] = counts.get(w, 0) + 1
    return counts


def suspicious_conditions(df: pd.DataFrame, col: str = "condition",
                          text_col: str = "review", min_ref_count: int = 20,
                          ratio: float = 5.0, max_missing_chars: int = 2) -> pd.DataFrame:
    """Condition values that look wrong, with the reason, a suggestion and row count.

    The review texts serve as a spelling reference: if reviews often say
    "disorder" but almost never "disorde", the label "Bipolar Disorde" has lost
    its final "r". Suggestions are only proposals for a human to approve.

    Reasons:
      * ``html_fragment`` — HTML tag or "users found this comment helpful" (suggest Unknown).
      * ``lost_end_chars`` — last word is missing trailing r/o ("Disorde", "Vertig").
      * ``lost_start_chars`` — label starts lower-case: leading F/o/r stripped
        ("ibromyalgia"). Suggested only when the reviews clearly support one completion.
      * ``possible_variant`` — last word used nowhere else but a slightly longer word
        is ("Reaction" vs "Reactions"): may be a legitimate plural; needs a human.
      * ``contains_digit`` — flag only ("Diabetes, Type 2" is fine).
    """
    counts = df[col].value_counts()
    ref = word_counts(df[text_col]) if text_col in df.columns else {}
    clean_values = [v for v in counts.index if not _HTML_FRAGMENT.search(v)]
    words_by_value = {v: re.findall(r"[A-Za-z]+", v) for v in clean_values}
    cond_word_freq: dict[str, int] = {}
    for ws in words_by_value.values():
        for w in set(ws):
            cond_word_freq[w.lower()] = cond_word_freq.get(w.lower(), 0) + 1

    rows = []
    for v in counts.index:
        n = int(counts[v])
        if _HTML_FRAGMENT.search(v):
            rows.append((v, "html_fragment", "Unknown", n))
            continue
        ws = words_by_value[v]
        if re.search(r"\d", v):
            rows.append((v, "contains_digit", "", n))
        if not ws:
            continue
        fixed, reasons = v, []
        # --- end of label -------------------------------------------------
        last = ws[-1]
        tail = (_best_completion(last, ref, _TAIL_CANDIDATES, True, min_ref_count, ratio)
                if v.endswith(last) else None)
        if tail:
            fixed, reasons = fixed + tail, reasons + ["lost_end_chars"]
        # --- start of label -----------------------------------------------
        if v[:1].islower():
            head = _best_completion(ws[0], ref, _HEAD_CANDIDATES, False, min_ref_count, ratio)
            reasons.append("lost_start_chars")
            fixed = (head + fixed) if head else fixed
            if not head:
                fixed = ""  # no convincing completion: a human must decide
        for r in reasons:
            rows.append((v, r, fixed, n))
        if not reasons and len(last) >= 4 and cond_word_freq.get(last.lower(), 0) == 1:
            lw = last.lower()
            cands = sorted(w for w in cond_word_freq
                           if w != lw and w.startswith(lw) and len(w) - len(lw) <= max_missing_chars)
            if cands:
                rows.append((v, "possible_variant", "; ".join(v + c[len(lw):] for c in cands), n))
    out = pd.DataFrame(rows, columns=["value", "reason", "suggested_value", "reviews"])
    return out.sort_values(["reason", "reviews"], ascending=[True, False], ignore_index=True)


def condition_fix_suggestions(df: pd.DataFrame, col: str = "condition") -> pd.DataFrame:
    """One row per label that needs a decision, with the audit's suggestion.

    Merges the reasons for a label (a label can lose characters at both ends)
    and keeps the most complete suggestion. ``contains_digit`` is left out: it
    is a flag, not an error. Output feeds the human-reviewed
    ``resources/condition_fixes.csv``; nothing here changes the data.
    """
    s = suspicious_conditions(df, col=col)
    s = s[s.reason != "contains_digit"]
    rows = []
    for value, g in s.groupby("value", sort=False):
        reasons = "+".join(sorted(g.reason.unique()))
        sugg = g.suggested_value.fillna("")
        start = g.loc[g.reason == "lost_start_chars", "suggested_value"]
        if (g.reason == "lost_start_chars").any():
            best = start.iloc[0] if start.iloc[0] else ""
        else:
            best = next((x for x in sugg if x), "")
        rows.append((value, best, reasons, int(g.reviews.iloc[0])))
    out = pd.DataFrame(rows, columns=["raw_value", "suggested_value", "reason", "reviews"])
    return out.sort_values("reviews", ascending=False, ignore_index=True)


def html_fragment_mask(s: pd.Series) -> pd.Series:
    """Boolean mask: which values of ``s`` are scraped HTML fragments."""
    return s.fillna("").str.contains(_HTML_FRAGMENT)


def date_parse_check(df: pd.DataFrame, col: str = "date") -> dict:
    """Which known date format parses the column, failures, and the date range.

    The UCI copy writes "May 20, 2012"; the Kaggle copy writes "20-May-12" (D20).
    """
    best = None
    for fmt in config.DATE_FORMATS:
        parsed = pd.to_datetime(df[col], format=fmt, errors="coerce")
        failures = int(parsed.isna().sum())
        if best is None or failures < best[1]:
            best = (fmt, failures, parsed)
    fmt, failures, parsed = best
    return {
        "format": fmt,
        "unparsed": failures,
        "min_date": None if parsed.isna().all() else str(parsed.min().date()),
        "max_date": None if parsed.isna().all() else str(parsed.max().date()),
    }


def audit_split(df: pd.DataFrame) -> dict:
    """All scalar checks for one split, in one JSON-friendly dict."""
    cond = df["condition"]
    return {
        **shape_and_types(df),
        "missing": missing_counts(df),
        "duplicates": duplicate_counts(df),
        "repeated_text": repeated_text_breakdown(df),
        "uniqueID_unique": id_is_unique(df),
        "unique_drugs": int(df["drugName"].nunique()),
        "unique_conditions": int(cond.nunique()),
        # Colab counted missing as its own category (nunique(dropna=False)).
        "unique_conditions_incl_missing": int(cond.nunique(dropna=False)),
        "condition_html_fragment_rows": int(html_fragment_mask(cond).sum()),
        "condition_html_fragment_values": int(cond[html_fragment_mask(cond)].nunique()),
        "condition_strip_evidence": strip_artifact_evidence(df),
        "numeric_ranges": numeric_ranges(df),
        "rating_counts": {int(k): int(v) for k, v in df["rating"].value_counts().sort_index().items()},
        "review_length": text_length_stats(df),
        "reviews_equal_to_dash": int((df["review"].str.strip().str.strip('"').str.strip() == "-").sum()),
        "date": date_parse_check(df),
    }
