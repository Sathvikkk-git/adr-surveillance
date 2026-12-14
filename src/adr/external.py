"""External check (D45): score the word list on CADEC, patient forum posts annotated by people (CSIRO, AskaPatient).

CADEC files are in brat format: a text file per post and an .ann file with lines like `T1<TAB>ADR 9 19<TAB>bad stomach`.
A post counts as a positive when it has at least one span of type ADR. Nothing here changes the word list or the pipeline.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from adr import adr_extraction as ax, labeling, preprocessing


def parse_ann(path: Path) -> list[dict]:
    """ADR spans (and other types) of one .ann file. Discontinuous spans ("12 20;25 31") keep their first start and last end."""
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("T"):
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        head = parts[1].split()
        nums = re.findall(r"\d+", " ".join(head[1:]))
        if not head or len(nums) < 2:
            continue
        out.append({"type": head[0], "start": int(nums[0]), "end": int(nums[-1]), "text": parts[2].strip()})
    return out


def find_posts(root: Path) -> list[tuple[Path, Path]]:
    """Pairs (text file, ann file). Prefers the author annotations in a folder called `original`; any folder tree is accepted."""
    anns = sorted(root.rglob("*.ann"))
    orig = [a for a in anns if a.parent.name.lower() == "original"]
    anns = orig or anns
    pairs = []
    for a in anns:
        for cand in (a.parent.parent / "text" / (a.stem + ".txt"), a.with_suffix(".txt")):
            if cand.exists():
                pairs.append((cand, a))
                break
    return pairs


def load_posts(root: Path) -> pd.DataFrame:
    rows = []
    for i, (t, a) in enumerate(find_posts(root)):
        spans = parse_ann(a)
        adr = [s for s in spans if s["type"].upper() == "ADR"]
        rows.append({"uniqueID": i + 1, "post": t.stem, "text": t.read_text(encoding="utf-8", errors="replace"),
                     "n_adr_spans": len(adr), "adr_texts": "; ".join(s["text"] for s in adr), "human_adr": int(len(adr) > 0)})
    return pd.DataFrame(rows)


def vocabulary_coverage(adr_texts: list[str], lex: ax.Lexicon) -> float:
    """Share of human-marked ADR phrases in which the word list finds at least one of its terms (whole words, any negation ignored)."""
    if not adr_texts:
        return float("nan")
    return sum(bool(lex.regex.search(" ".join(t.lower().split()))) for t in adr_texts) / len(adr_texts)


def score(posts: pd.DataFrame, lex: ax.Lexicon, neg: ax.Negation) -> dict:
    df = posts.copy()
    df["review_light"] = df["text"].map(preprocessing.normalize_light)
    df["drugName"], df["condition"] = "Unknown", "Unknown"
    for c, v in (("split", "external"), ("is_canonical", True), ("is_canonical_in_split", True)):
        df[c] = v
    _, flags = ax.extract_frame(df, lex, neg)
    gold = df[["uniqueID", "human_adr"]].copy()
    res = labeling.extractor_metrics(gold, flags)
    res["n_posts"] = int(len(df))
    res["share_posts_with_adr"] = float(df["human_adr"].mean())
    phrases = [t for x in df["adr_texts"] for t in x.split("; ") if t]
    res["n_adr_phrases"] = len(phrases)
    res["phrase_coverage"] = vocabulary_coverage(phrases, lex)
    return res
