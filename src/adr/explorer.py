"""Drug explorer (Phase 13): pick a medicine, see all its reviews and what the pipeline says about them.

Pure functions over the tables the earlier phases already wrote; no model is trained here. Every number returned is
computed from those tables at request time. Brand and generic copies of one text stay as separate rows under their own
drug name (D28), so a drug's counts are its own reviews.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from adr import config

MAX_TEXT = 3000          # characters of a review sent to the page
SNIPPETS_PER_ADR = 3


def _clean(v):
    """JSON-safe scalar."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    return v


class Explorer:
    """Holds the merged review table, the counted ADR mentions and the signal table in memory."""

    def __init__(self, reviews: pd.DataFrame, mentions: pd.DataFrame, signals: Optional[pd.DataFrame] = None):
        need = {"uniqueID", "drugName", "condition", "review_light", "rating", "date", "polarity", "potential_adr", "adr_list"}
        missing = need - set(reviews.columns)
        if missing:
            raise ValueError(f"reviews table lacks columns: {sorted(missing)}")
        self.reviews = reviews.reset_index(drop=True)
        self.by_drug = {d: ix.to_numpy() for d, ix in self.reviews.groupby("drugName").groups.items()}
        counted = mentions[~mentions["negated"] & ~mentions["matches_condition"]]
        self.counted = counted.drop_duplicates(["uniqueID", "canonical_adr"])
        self.counted_all = counted
        self.mentions = mentions
        self.signals = signals if signals is not None else pd.DataFrame()

    # ---- loading ------------------------------------------------------------------------------
    @classmethod
    def from_disk(cls) -> "Explorer":
        cols = ["uniqueID", "drugName", "condition", "review", "review_light", "review_clean", "rating", "date"]
        rv = pd.read_parquet(config.DATA_INTERIM / "reviews_clean.parquet", columns=cols)
        se = pd.read_parquet(config.DATA_INTERIM / "sentiment.parquet", columns=["uniqueID", "polarity"])
        fl = pd.read_parquet(config.DATA_INTERIM / "adr_flags.parquet", columns=["uniqueID", "potential_adr", "adr_list"])
        m = rv.merge(se, on="uniqueID", validate="one_to_one").merge(fl, on="uniqueID", validate="one_to_one")
        mm = pd.read_parquet(config.DATA_INTERIM / "adr_mentions.parquet")
        sp = config.TABLES / "signals_all.csv"
        return cls(m, mm, pd.read_csv(sp) if sp.exists() else None)

    # ---- queries ------------------------------------------------------------------------------
    def drugs(self) -> list[dict]:
        out = [{"name": d, "n": int(len(ix))} for d, ix in self.by_drug.items()]
        return sorted(out, key=lambda r: (-r["n"], r["name"]))

    def _drug_frame(self, name: str) -> pd.DataFrame:
        if name not in self.by_drug:
            raise KeyError(name)
        return self.reviews.iloc[self.by_drug[name]]

    def profile(self, name: str) -> dict:
        d = self._drug_frame(name)
        n = len(d)
        ids = set(d["uniqueID"])
        flagged = int(d["potential_adr"].sum())
        rating_counts = d["rating"].value_counts().to_dict()
        cond = d["condition"].value_counts().head(6)
        c = self.counted[self.counted["uniqueID"].isin(ids)]
        per_adr = c.groupby(["canonical_adr", "body_system"]).size().rename("n_reviews").reset_index().sort_values("n_reviews", ascending=False)
        sig = self.signals[self.signals["drugName"] == name] if len(self.signals) else self.signals
        sigmap = {r.canonical_adr: r for r in sig.itertuples()} if len(sig) else {}
        call = self.counted_all[self.counted_all["uniqueID"].isin(ids)]
        top = []
        for r in per_adr.head(12).itertuples():
            s = sigmap.get(r.canonical_adr)
            sn = call[call["canonical_adr"] == r.canonical_adr].drop_duplicates("uniqueID").head(SNIPPETS_PER_ADR)
            top.append({
                "adr": r.canonical_adr, "body_system": r.body_system, "n_reviews": int(r.n_reviews),
                "pct_of_drug": round(100 * r.n_reviews / n, 1),
                "pct_other_drugs": _clean(round(float(s.rate_others_pct), 2)) if s is not None else None,
                "ROR": _clean(round(float(s.ROR), 1)) if s is not None else None,
                "ROR_ci_low": _clean(round(float(s.ROR_ci_low), 1)) if s is not None else None,
                "strict_signal": bool(s.strict_signal) if s is not None else None,
                "snippets": [{"uniqueID": int(x.uniqueID), "sentence": str(x.sentence)[:300]} for x in sn.itertuples()],
            })
        return {
            "drug": name, "n_reviews": n, "mean_rating": _clean(round(float(d["rating"].mean()), 2)),
            "mean_polarity": _clean(round(float(d["polarity"].mean()), 3)),
            "n_flagged": flagged, "pct_flagged": round(100 * flagged / n, 1),
            "rating_counts": {int(k): int(v) for k, v in sorted(rating_counts.items())},
            "conditions": [{"condition": k, "n": int(v)} for k, v in cond.items()],
            "top_adrs": top,
            "date_min": _clean(d["date"].min()), "date_max": _clean(d["date"].max()),
            "has_signal_table": bool(len(sig)),
        }

    def reviews_of(self, name: str, adr: str = "", flagged: str = "", q: str = "", page: int = 1, per_page: int = 15) -> dict:
        d = self._drug_frame(name)
        if adr:
            ids = set(self.counted.loc[self.counted["canonical_adr"] == adr, "uniqueID"])
            d = d[d["uniqueID"].isin(ids)]
        if flagged in ("0", "1"):
            d = d[d["potential_adr"] == int(flagged)]
        if q:
            d = d[d["review_light"].str.contains(q, case=False, regex=False, na=False)]
        d = d.sort_values("date", ascending=False)
        total = len(d)
        per_page = max(1, min(int(per_page), 50))
        page = max(1, int(page))
        part = d.iloc[(page - 1) * per_page: page * per_page]
        rows = [{"uniqueID": int(r.uniqueID), "condition": r.condition, "rating": _clean(r.rating), "date": _clean(r.date),
                 "polarity": _clean(round(float(r.polarity), 3)), "flagged": int(r.potential_adr),
                 "adr_list": [x for x in str(r.adr_list).split(";") if x.strip()] if r.adr_list else [],
                 "text": str(r.review_light)[:MAX_TEXT]} for r in part.itertuples()]
        return {"total": int(total), "page": page, "per_page": per_page, "rows": rows}

    # ---- walkthrough ----------------------------------------------------------------------------
    def funnel(self, name: str) -> dict:
        """How many of this drug's reviews survive each stage of the extractor."""
        d = self._drug_frame(name)
        ids = set(d["uniqueID"])
        m = self.mentions[self.mentions["uniqueID"].isin(ids)]
        any_match = set(m["uniqueID"])
        counted = set(m.loc[~m["negated"] & ~m["matches_condition"], "uniqueID"])
        only_neg = set(m.loc[m["negated"], "uniqueID"]) - counted          # no counted mention, at least one negated
        only_ill = any_match - counted - only_neg                          # no counted mention, no negated one: the illness filter removed them
        flagged = int(d["potential_adr"].sum())
        return {"reviews": len(ids), "with_word_list_match": len(any_match), "dropped_negated": len(only_neg),
                "dropped_illness": len(only_ill), "counted": len(counted), "flagged": flagged}

    def pick_example(self, name: str, i: int = 0) -> Optional[dict]:
        """A readable example review of this drug, preferring flagged ones that show negation or the illness filter at work."""
        d = self._drug_frame(name)
        d = d[d["review_light"].str.len().between(150, 700)]
        if d.empty:
            d = self._drug_frame(name)
        mm = self.mentions[self.mentions["uniqueID"].isin(d["uniqueID"])]
        score = (mm.groupby("uniqueID").agg(n=("canonical_adr", "nunique"), neg=("negated", "max"), ill=("matches_condition", "max")))
        score["s"] = score["n"].clip(upper=3) + 2 * score["neg"].astype(int) + score["ill"].astype(int)
        order = list(score.sort_values(["s", "n"], ascending=False).index[:50])
        if not order:
            order = list(d["uniqueID"].head(10))
        uid = order[int(i) % len(order)]
        r = self.reviews[self.reviews["uniqueID"] == uid].iloc[0]
        raw = r["review"] if "review" in r.index else r["review_light"]
        clean = r["review_clean"] if "review_clean" in r.index else r["review_light"]
        return {"uniqueID": int(uid), "condition": r["condition"], "rating": _clean(r["rating"]), "date": _clean(r["date"]),
                "raw": str(raw)[:MAX_TEXT], "light": str(r["review_light"])[:MAX_TEXT], "clean": str(clean)[:MAX_TEXT],
                "n_examples": len(order)}
