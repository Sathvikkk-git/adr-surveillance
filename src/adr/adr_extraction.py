"""Lexicon-based extraction of potential ADR mentions (Phase 7, decisions D10, D12, D36).

For every review: find side-effect terms from a hand-reviewed lexicon, keep the sentence as
evidence, mark mentions that are negated ("no nausea"), and mark mentions that are probably the
illness being treated (a sleeping-pill review that says "my insomnia is gone").

Only a non-negated mention that is not the review's own condition counts towards ``potential_adr``.
This is a screening rule, not a diagnosis, and it says nothing about cause. Its accuracy is measured
against human labels in Phase 8.

Known limits (all go into the error analysis): negation is looked for only BEFORE the term, inside
one sentence; "I used to get headaches" is still counted; sarcasm and "it helped my nausea" (a
benefit, not a side effect) are not understood; a mention of the condition under another name is
not caught.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from adr import config

NUM = r"\d+(?:\.\d+)?"          # the token <num> in a surface form
SENTENCE_SPLIT = re.compile(r"(?<=[.!?;])\s+|\n+")
WORD = re.compile(r"[a-z']+")


class LexiconNotApproved(RuntimeError):
    """Raised when no lexicon row has an accepted status (the human review has not happened)."""


@dataclass(frozen=True)
class Entry:
    canonical: str
    body_system: str
    condition_terms: tuple[str, ...]


@dataclass(frozen=True)
class Lexicon:
    regex: re.Pattern
    groups: dict            # normalised surface form (numbers as "<num>") -> Entry
    n_rows: int
    statuses: tuple

    def lookup(self, matched: str) -> "Entry":
        return self.groups[NUM_RE.sub("<num>", " ".join(matched.lower().split()))]


@dataclass(frozen=True)
class Negation:
    triggers: tuple         # each a tuple of words, e.g. ("did", "not")
    terminators: frozenset


NUM_RE = re.compile(NUM)
_NUM_SYMBOL = "\x00"           # stands for <num> inside the character trie


def _trie_regex(surfaces: list[str]) -> str:
    """One regex for many phrases, built as a character trie. A plain 'a|b|c|...' alternation of
    ~350 phrases is tried at every position of every review and is about 20x slower. At each node
    the longer continuation is tried first, so the longest phrase wins ("dry mouth" over "dry")."""
    root: dict = {}
    for surface in surfaces:
        node = root
        for ch in " ".join(surface.lower().split()).replace("<num>", _NUM_SYMBOL):
            node = node.setdefault(ch, {})
        node[""] = {}                                   # "" marks the end of a phrase

    def char(ch):
        return r"\s+" if ch == " " else NUM if ch == _NUM_SYMBOL else re.escape(ch)

    def build(node):
        alts = [char(ch) + build_tail(child) for ch, child in sorted(node.items()) if ch != ""]
        return "(?:" + "|".join(alts) + ")"

    def build_tail(node):
        if set(node) == {""}:
            return ""
        inner = build(node)
        return inner + "?" if "" in node else inner

    return build(root)


def load_lexicon(path: Path = config.ADR_LEXICON, statuses=("APPROVED",)) -> Lexicon:
    """Compile the lexicon into ONE regex (a character trie: longest phrase wins, word boundaries).

    Only rows whose ``status`` is in ``statuses`` are used. The default is APPROVED, so an
    unreviewed (DRAFT) lexicon cannot silently drive results.
    """
    with open(path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["status"].strip().upper() in statuses]
    if not rows:
        raise LexiconNotApproved(
            f"{path} has no rows with status in {statuses}. Review the lexicon and set status to APPROVED.")
    seen = set()
    for r in rows:
        key = r["surface_form"].strip().lower()
        if key in seen:
            raise ValueError(f"duplicate surface form in lexicon: {key!r}")
        seen.add(key)
    groups = {}
    for r in rows:
        terms = tuple(t.strip().lower() for t in (r.get("condition_terms") or "").split(";") if t.strip())
        canon = r["canonical_adr"].strip().lower()
        groups[" ".join(r["surface_form"].lower().split())] = Entry(canon, r["body_system"].strip(), terms or (canon,))
    regex = re.compile(r"(?<![a-z0-9])" + _trie_regex(list(groups)) + r"(?![a-z0-9])", re.IGNORECASE)
    return Lexicon(regex, groups, len(rows), tuple(statuses))


def load_negation(path: Path = config.NEGATION_FILE) -> Negation:
    """Read ``[triggers]`` and ``[terminators]`` from the negation file."""
    section, triggers, terminators = None, [], set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip().lower()
        if not line or line.startswith("#"):
            continue
        if line in ("[triggers]", "[terminators]"):
            section = line.strip("[]")
        elif section == "triggers":
            triggers.append(tuple(line.split()))
        elif section == "terminators":
            terminators.add(line)
    if not triggers:
        raise ValueError(f"no [triggers] found in {path}")
    return Negation(tuple(triggers), frozenset(terminators))


def split_sentences(text: str) -> list[str]:
    """Split on . ! ? ; (followed by a space) and newlines. A simple rule, not a language model:
    abbreviations such as "approx. 5 mg" split too early, which can only cut a negation short."""
    return [s.strip() for s in SENTENCE_SPLIT.split(text) if s and s.strip()]


def is_negated(sentence: str, match_start: int, neg: Negation, window: int = config.NEGATION_WINDOW) -> bool:
    """NegEx-style: is there a trigger within ``window`` words before the term, with no terminator
    (but, however, ...) between the trigger and the term? Looks only inside this sentence."""
    words = WORD.findall(sentence[:match_start].lower())[-window:]
    for i in range(len(words) - 1, -1, -1):          # walk back from the term
        if words[i] in neg.terminators:
            return False
        for trig in neg.triggers:
            k = len(trig)
            if tuple(words[i:i + k]) == trig:
                return True
    return False


def matches_condition(entry: Entry, condition: str) -> bool:
    """True if the review's condition text contains one of the entry's condition terms
    (so the mention is probably the illness being treated, not a side effect)."""
    cond = (condition or "").lower()
    if not cond or cond == "unknown":
        return False
    return any(t in cond for t in entry.condition_terms)


def _scan(text: str, lex: Lexicon, neg: Negation, window: int) -> list[tuple]:
    """Condition-free part of the extraction: (canonical, system, surface, negated, sentence)."""
    out = []
    for sent in split_sentences(text):
        for m in lex.regex.finditer(sent):
            entry = lex.lookup(m.group(0))
            out.append((entry, m.group(0).lower(), is_negated(sent, m.start(), neg, window), sent))
    return out


def extract_mentions(review_light: str, condition: str, lex: Lexicon, neg: Negation,
                     window: int = config.NEGATION_WINDOW) -> list[dict]:
    """One dict per match: canonical_adr, body_system, surface_form, sentence, negated, matches_condition."""
    if not isinstance(review_light, str) or not review_light.strip():
        return []
    return [{"canonical_adr": e.canonical, "body_system": e.body_system, "surface_form": surf,
             "sentence": sent, "negated": neg_, "matches_condition": matches_condition(e, condition)}
            for e, surf, neg_, sent in _scan(review_light, lex, neg, window)]


def extract_frame(df: pd.DataFrame, lex: Lexicon, neg: Negation, window: int = config.NEGATION_WINDOW,
                  text_col: str = "review_light"):
    """Run the extractor over a table with uniqueID, drugName, condition and ``text_col``.

    Returns (mentions_df, flags_df). Each distinct text is scanned once (brand/generic repeats share
    the scan); the condition rule is then applied per row, because the condition can differ.
    """
    cache, mention_rows, flag_rows = {}, [], []
    for uid, drug, cond, text in zip(df[config.ID_COLUMN], df["drugName"], df["condition"], df[text_col]):
        if not isinstance(text, str) or not text.strip():
            hits = []
        else:
            hits = cache.get(text)
            if hits is None:
                hits = cache[text] = _scan(text, lex, neg, window)
        n_neg = n_cond = n_adr = 0
        adrs = set()
        for entry, surf, negated, sent in hits:
            cond_hit = matches_condition(entry, cond)
            mention_rows.append((uid, drug, cond, entry.canonical, entry.body_system, surf, negated, cond_hit, sent))
            if negated:
                n_neg += 1
            elif cond_hit:
                n_cond += 1
            else:
                n_adr += 1
                adrs.add(entry.canonical)
        flag_rows.append((uid, n_adr, n_neg, n_cond, int(n_adr >= 1), "; ".join(sorted(adrs))))
    mentions = pd.DataFrame(mention_rows, columns=[
        config.ID_COLUMN, "drugName", "condition", "canonical_adr", "body_system", "surface_form",
        "negated", "matches_condition", "sentence"])
    flags = pd.DataFrame(flag_rows, columns=[
        config.ID_COLUMN, "n_adr_mentions", "n_negated", "n_condition_overlap", "potential_adr", "adr_list"])
    return mentions, flags
