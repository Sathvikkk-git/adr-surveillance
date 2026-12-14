"""D48 experiment: does a word list extended with terms from the gold-set misses (v3) beat v1 on a NEW sample?

Pre-registered design (see DECISIONS.md D48):
  prepare : build resources/adr_lexicon_approved_v3_goldmined.csv (v1 + terms mined from the 44 gold misses),
            then draw a fresh 300-review sample (unseen test texts, excluding the gold set) as a BLIND file
            (no extractor output, no rating) into experiments/lexicon_v3/new_sample_blind.csv. Writes SHA-256 hashes.
  score   : after the labels are filled and frozen, run v1, v2 (D43 list) and v3 on the new sample and write
            experiments/lexicon_v3/results.json. The pipeline, the reports and annotation/gold_sample.csv are NOT touched.

Usage: python scripts/19_lexicon_v3_experiment.py prepare | score
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys

import numpy as np
import pandas as pd

from adr import adr_extraction as ax, config, labeling

EXP = config.ROOT / "experiments" / "lexicon_v3"
V1 = config.RESOURCES / "adr_lexicon_approved_v1.csv"
V2 = config.RESOURCES / "adr_lexicon_approved_v2_experiment.csv"
V3 = config.RESOURCES / "adr_lexicon_approved_v3_goldmined.csv"
SAMPLE = EXP / "new_sample_blind.csv"
SEED = 2026
NOTE = "v3: mined from gold-set misses; approved by Claude on the user's delegation (D48)"

# (canonical, body_system or None to copy from an existing canonical, condition_terms or None, [surface forms])
NEW = [
    ("constipation", None, None, ["constipate", "constipated", "constipating"]),
    ("sore throat", "Respiratory", "throat;strep;pharyng;tonsil;cold;flu;sinus;bronchitis;infection", ["sore throat"]),
    ("neck pain", "Musculoskeletal", "neck", ["neck ache", "neck pain", "stiff neck"]),
    ("ear pain", "Nervous system", "ear;otitis", ["ear ache", "earache", "ear pain"]),
    ("dry lips", "Skin", "dry lips;chapped lips", ["dry lips", "chapped lips"]),
    ("dry scalp", "Skin", "scalp;dandruff;seborrh", ["dry scalp", "itchy scalp"]),
    ("wheezing", "Respiratory", "asthma;copd;bronchitis;wheez", ["wheezing", "wheeze"]),
    ("muscle tightness", "Musculoskeletal", "muscle;fibromyalgia;spasm;spastic", ["muscle tightness", "tight muscles", "muscle tension"]),
    ("stiffness", "Musculoskeletal", "stiff;arthritis;fibromyalgia;parkinson", ["stiffness", "stiff muscles", "stiff joints"]),
    ("low white blood cell count", "Blood", "leuk;white blood;neutropenia", ["low white blood cell count", "low white blood cells"]),
    ("drowsiness", None, None, ["grogginess", "groggy", "sleepiness", "sleepy"]),
    ("memory or concentration problems", None, None, ["mental fog", "brain fog", "foggy", "memory distortion", "memory loss"]),
    ("loss of motivation", "Psychiatric", "depress;adhd;motivation", ["loss of motivation", "lack of motivation", "no motivation"]),
    ("increased bowel movements", "Gastrointestinal", "ibs;bowel;constipation;colitis;crohn", ["increased bowel movements", "more bowel movements", "frequent bowel movements"]),
    ("unsteadiness", "Nervous system", "vertigo;balance;parkinson;ataxia", ["unsteady", "unsteadiness"]),
    ("dizziness", None, None, ["lightheaded", "light headed", "light-headed", "lightheadedness", "light headedness"]),
    ("oral thrush", "General", "thrush;candid;yeast", ["oral thrush", "thrush"]),
    ("skin irritation", "Skin", "irritat;eczema;dermatitis;rash;psoria;acne;skin", ["skin irritation", "irritated skin", "skin redness", "scabbing"]),
    ("poor circulation", "Cardiovascular", "raynaud;circulation", ["poor circulation", "reduced circulation", "cold hands", "cold feet"]),
    ("low libido", None, None, ["low sex drive", "decreased sex drive", "loss of sex drive", "lower sex drive", "reduced sex drive"]),
    ("difficulty losing weight", "Metabolic", "weight;obes", ["difficulty losing weight", "hard to lose weight", "cannot lose weight"]),
    ("burning sensation", "General", "yeast;vagin;uti;urinary;bladder;herpes;zoster;neuralgia;neuropathy;fibromyalgia;burn;cold sore;shingles;heartburn;gerd;hemorrhoid", ["burning skin", "burning feeling", "burning pain"]),
    ("taste changes", None, None, ["bad taste", "metallic taste", "bitter taste", "funny taste"]),
    ("breakthrough bleeding", None, None, ["irregular bleeding", "unpredictable bleeding"]),
    ("gagging", "Gastrointestinal", "gag", ["gagging", "gag reflex"]),
    ("prolonged bleeding", None, None, ["continuous bleeding", "constant bleeding", "nonstop bleeding"]),
    ("seizure", None, None, ["convulsions", "convulsion"]),
    ("kidney cysts", "Renal", "kidney;cyst;polycystic", ["kidney cysts", "kidney cyst"]),
    ("ejaculation problems", "Reproductive and hormonal", "ejaculat;sexual;erectile", ["retrograde ejaculation", "delayed ejaculation", "ejaculation problems"]),
    ("withdrawal symptoms", None, None, ["discontinuation syndrome"]),
    ("aortic aneurysm", "Cardiovascular", "aneurysm;aortic;marfan", ["aortic aneurysm"]),
]


def sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_v3() -> pd.DataFrame:
    v1 = pd.read_csv(V1, dtype=str).fillna("")
    have = set(v1["surface_form"].str.lower().str.strip())          # includes REJECTED rows: D37 decisions are respected
    first = v1[v1.status == "APPROVED"].groupby("canonical_adr").first()
    rows, skipped = [], []
    for canon, bs, cond, surfaces in NEW:
        if bs is None:
            bs, cond = first.loc[canon, "body_system"], first.loc[canon, "condition_terms"]
        for s in surfaces:
            if s in have:
                skipped.append(s)
                continue
            have.add(s)
            rows.append({"surface_form": s, "canonical_adr": canon, "body_system": bs, "condition_terms": cond,
                         "status": "APPROVED", "notes": NOTE})
    out = pd.concat([v1, pd.DataFrame(rows)], ignore_index=True)
    out.to_csv(V3, index=False, quoting=csv.QUOTE_MINIMAL, encoding="utf-8")
    print(f"v3 lexicon: {len(v1)} v1 rows + {len(rows)} new = {len(out)}; skipped (already in v1, incl. rejected): {skipped}")
    return out


def prepare() -> int:
    EXP.mkdir(parents=True, exist_ok=True)
    build_v3()
    ax.load_lexicon(V3)                                              # must compile, no duplicates
    df = pd.read_parquet(config.DATA_INTERIM / "reviews_clean.parquet")
    gold = pd.read_csv(config.ANNOTATION / "gold_sample.csv", encoding="utf-8-sig")
    pool = labeling.eligible_rows(df)
    pool = pool[~pool[config.ID_COLUMN].isin(gold[config.ID_COLUMN])]
    s = pool.sample(config.GOLD_SAMPLE_SIZE, random_state=SEED)
    out = pd.DataFrame({config.ID_COLUMN: s[config.ID_COLUMN].to_numpy(), "drugName": s["drugName"].to_numpy(),
                        "condition": s["condition"].to_numpy(), "review": [labeling.readable(r) for r in s["review"]]})
    for c in ("human_adr", "human_terms", "notes"):
        out[c] = ""
    out.to_csv(SAMPLE, index=False, encoding="utf-8-sig")
    hashes = {"v3_lexicon_sha256": sha(V3), "blind_sample_sha256": sha(SAMPLE), "seed": SEED, "pool_after_excluding_gold": int(len(pool))}
    (EXP / "frozen_hashes.json").write_text(json.dumps(hashes, indent=2))
    print(hashes)
    return 0


def paired_f1_diff(y, a, b, n_boot=2000, seed=config.RANDOM_STATE):
    def f1(yy, pp):
        tp = ((pp == 1) & (yy == 1)).sum(); fp = ((pp == 1) & (yy == 0)).sum(); fn = ((pp == 0) & (yy == 1)).sum()
        return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
    rng, n, d = np.random.default_rng(seed), len(y), []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        d.append(f1(y[i], b[i]) - f1(y[i], a[i]))
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return {"observed": float(f1(y, b) - f1(y, a)), "ci95_low": float(lo), "ci95_high": float(hi)}


def score() -> int:
    hashes = json.loads((EXP / "frozen_hashes.json").read_text())
    assert sha(V3) == hashes["v3_lexicon_sha256"], "v3 lexicon changed after it was frozen"
    labelled = EXP / "new_sample_labelled.csv"
    assert "labels_sha256" in hashes and sha(labelled) == hashes["labels_sha256"], "labels not frozen or changed"
    gold = labeling.read_gold(pd.read_csv(labelled, dtype={"human_adr": str}, encoding="utf-8-sig").fillna(""))
    cols = ["uniqueID", "drugName", "condition", "review_light"]
    df = pd.read_parquet(config.DATA_INTERIM / "reviews_clean.parquet", columns=cols)
    df = df[df[config.ID_COLUMN].isin(gold[config.ID_COLUMN])]
    neg, res, flags = ax.load_negation(), {}, {}
    for name, path in {"v1": V1, "v2_D43": V2, "v3_goldmined": V3}.items():
        lex = ax.load_lexicon(path)
        m, f = ax.extract_frame(df, lex, neg)
        flags[name] = f
        res[name] = labeling.extractor_metrics(gold, f)
        res[name]["rows_in_list"] = int(len(pd.read_csv(path)))
        r = res[name]
        print(f"{name}: P {r['precision']['value']:.3f} R {r['recall']['value']:.3f} F1 {r['f1']['value']:.3f} "
              f"({r['f1']['ci95_low']:.3f}-{r['f1']['ci95_high']:.3f}) confusion {r['confusion_rows_human_0_1_cols_extractor_0_1']}")
        m.to_csv(EXP / f"mentions_{name}.csv", index=False)
    g = gold[[config.ID_COLUMN, "human_adr"]]
    y = g["human_adr"].to_numpy()
    a = g.merge(flags["v1"], on=config.ID_COLUMN)["potential_adr"].to_numpy()
    b = g.merge(flags["v3_goldmined"], on=config.ID_COLUMN)["potential_adr"].to_numpy()
    res["paired_f1_difference_v3_minus_v1"] = paired_f1_diff(y, a, b)
    print("paired F1 difference v3 - v1:", res["paired_f1_difference_v3_minus_v1"])
    errs = gold.merge(flags["v3_goldmined"], on=config.ID_COLUMN)
    errs = errs.assign(v1_flag=a, v3_flag=b)
    errs[errs["human_adr"] != errs["v3_flag"]].to_csv(EXP / "errors_v3.csv", index=False, encoding="utf-8-sig")
    errs[errs["v1_flag"] != errs["v3_flag"]].to_csv(EXP / "reviews_where_v1_and_v3_differ.csv", index=False, encoding="utf-8-sig")
    (EXP / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit({"prepare": prepare, "score": score}[sys.argv[1]]())
