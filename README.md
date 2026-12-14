# ADR Surveillance & Pharmacovigilance Sentiment Intelligence

A data science project that analyses patient drug reviews from the UCI
Drugs.com Drug Review Dataset to find **potential adverse drug reaction (ADR) signals** for human
investigation. It is a screening and research prototype: it does not diagnose and does not prove
that a drug caused anything.

## Status

| Phase | Status |
|---|---|
| 1 — Skeleton, config, data download | Done: train 161,297 × 7, test 53,766 × 7 (match Colab) |
| 2 — Data audit | Done: all Colab numbers reproduced; see `reports/audit_summary.md`. D23 decided (option b); all 186 condition fixes APPROVED |
| 3 — Preprocessing | Done: 215,063 rows → `data/interim/reviews_clean.parquet`; two cleaned text versions, fixed conditions, doses, repeated-text tags |
| 4 — EDA | Done: 8 figures (`reports/figures/eda_*.png`), tables (`reports/tables/eda_*`), generated captions (`reports/figures/CAPTIONS.md`) |
| 5 — TF-IDF | Done: vectorizer fitted on 112,328 train texts (one per review text), saved with matrices and ID arrays; 13 built-in checks pass. 57 tests pass |
| 6–12 | Not started |

## Setup

Everything runs locally (Windows/macOS/Linux). From the project root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m pytest -q
python scripts/01_get_data.py
```

If the download fails (some networks block the UCI site), download
`https://archive.ics.uci.edu/ml/machine-learning-databases/00462/drugsCom_raw.zip` in a browser,
put it in `data/raw/`, and run `python scripts/01_get_data.py` again. The Kaggle CSV copies
(`drugsComTrain_raw.csv`, `drugsComTest_raw.csv`) also work.

## Running the pipeline

| Step | Command | Output |
|---|---|---|
| 1 | `python scripts/01_get_data.py` | `data/raw/*.tsv`, `data/raw/MANIFEST.txt` |
| 2 | `python scripts/02_audit.py` | `reports/audit_summary.md`, `reports/tables/audit_*.json/csv`, `reports/tables/condition_fix_suggestions.csv` |

| 3 | `python scripts/03_preprocess.py` (about 2.5 min) | `data/interim/reviews_clean.parquet`, `reports/tables/preprocess_summary.json` |
| 4 | `python scripts/04_eda.py` (about 6 s) | `reports/figures/eda_*.png`, `reports/figures/CAPTIONS.md`, `reports/tables/eda_*.csv/json` |
| 5 | `python scripts/05_tfidf.py` (about 70 s) | `models/tfidf_vectorizer.joblib`, `data/processed/X_*_tfidf.npz`, `ids_*.npy`, `reports/tables/tfidf_*` |
| 6 | `python scripts/06_sentiment.py` (about 60 s) | `data/interim/sentiment.parquet`, `reports/tables/sentiment_*`, `reports/figures/sentiment_by_rating.png` |
| 7 | `python scripts/07_extract_adr.py` (about 25 s; uses `resources/adr_lexicon_approved.csv`; `--draft` previews unreviewed rows) | `data/interim/adr_mentions.parquet`, `adr_flags.parquet`, `reports/tables/adr_*` |
| 8 | `python scripts/08_make_annotation_sample.py` (once), label the CSV by hand, then `python scripts/09_validate_extractor.py` | `annotation/gold_sample.csv`; `reports/tables/extractor_*`, `reports/figures/extractor_confusion.png` |
| 9 | `python scripts/10_graph.py` (about 4 s) | `reports/tables/graph_*`, `reports/figures/graph_drug_condition.png`, `data/processed/drug_condition.graphml` |
| 10 | `python scripts/11_stats.py` (8 s), `python scripts/11b_signals.py` (9 s) | `reports/stats_summary.md`, `reports/tables/stats_*`, `signals_*`, `quadrants.csv`, `adr_trend_by_year.csv`, 6 figures |
| 11 | `python scripts/12_train.py` (about 1.5 min), `python scripts/13_evaluate.py` (8 s) | `models/logreg.joblib`, `rf.joblib`, `reports/tables/model_*`, `eval_*`, `reports/evaluation_summary.md`, figures |

Later steps are added here as each phase is built. Planned extras (D31-D35): PRR/ROR potential-signal table, sentiment × ADR quadrants, model explanations, yearly trends, and an offline `reports/dashboard.html`.

## Results

Numbers are only added here from files in `reports/tables/`.

**Phase 3 (`preprocess_summary.json`):** 215,063 rows; `Unknown` condition 2,715 (2,063 train, 652 test); 128,478 distinct review texts; 21,550 test rows have a text that is not in train (16,149 distinct texts); empty cleaned reviews 4 (2 train, 2 test); `ve` fallback used on 42 reviews.

**Phase 4 (`eda_summary.json`, one row per review text, 128,478 reviews):** mean rating 7.00 (48.7% rate 9-10); median `usefulCount` 15 (4.2% have 0); median review length 84 words; most-reviewed condition Birth Control (19,522); strongest Spearman correlation rating-`usefulCount` 0.28.

**Phase 5 (`tfidf_summary.json`):** 10,000 features; train matrix 112,328 × 10,000 (one row per review text), test matrix 53,764 × 10,000; sparsity 99.60%; the bigram `side effects` is in 22.1% of train reviews; `num` and `ve` are no longer in the vocabulary.

**Phase 6 (`sentiment_summary.json`, one row per review text, 128,476 scored):** Spearman rho polarity vs rating 0.337; mean polarity rises at every rating step (-0.085 at rating 1, +0.132 at rating 10); positive 65,410, neutral 31,872, negative 31,194; 4 reviews unscored (empty after cleaning).

**Phase 9 (`graph_metrics.json`):** 3,638 drugs, 816 conditions, 8,304 drug-condition pairs; 55.9% of drugs are reviewed for one condition only; Birth Control has 38,436 reviews (the top 10 conditions hold 46.6%).

**Phase 7 (`adr_summary.json`, approved lexicon of 77 ADRs):** 389,677 mentions; 56.1% of distinct review texts carry at least one non-negated, non-condition mention (a screening flag; accuracy is measured in Phase 8); most frequent: nausea, depression, headache, anxiety, cramps.

**Phase 10 (`stats_results.json`, `signals_summary.json`):** rating differs across the 8 most-reviewed conditions (eta² 0.047, small); condition and the potential-ADR flag are associated (Cramér's V 0.385, medium); flagged reviews have a lower mean rating (6.48 vs 7.65, d = −0.36); 59.4% of flagged reviews are still rated 7+; 3,110 strict drug–ADR signal pairs out of 8,944 tested (ranked by ROR lower bound).

**Phase 11 (`eval_weak.json`; labels = the rule's own flag):** logistic regression F1 0.890 on 16,148 unseen-text test reviews (precision 0.913, recall 0.868, AUC 0.953); random forest F1 0.881. This measures how well a model copies the rule; the comparison on human labels waits for the gold set.

**Phase 12 (everything except labelling is built):**
- `python scripts/run_all.py` rebuilds every output in order (`--from 07` or `--only 13` to run part of it).
- `python scripts/analyze_review.py --text "..." --drug X --condition Y` screens one review (potential ADR terms, negation, sentiment, classifier score).
- `reports/dashboard.html` is one offline page (double-click): headline numbers, charts, searchable potential-signal table. The validation box says "pending" until the gold set is labelled.
- `reports/RESULTS_INDEX.md` lists every output file by phase and unit.
- **Drug explorer (D44):** `python scripts/app.py` opens a local page (http://127.0.0.1:8765): choose a medicine to see its reviews, ratings, flagged share, top potential side effects with example sentences, and a box to analyse any pasted review, and a guided step-by-step flow (D47): pick a drug, press Next through collect, clean, sentiment, side-effect words, classifier, whole-drug funnel and result, one screen per step. Needs the earlier steps run once; works only on your computer.
- **External check (D45/F42):** on CADEC (1,250 forum posts annotated by people) the unchanged word list scores precision 0.979, recall 0.802, F1 0.882. Precision is high partly because 88.6% of the posts are positive (baseline 0.886); recall is the informative number. Re-run: `python scripts/18_external_cadec.py`.
- **Gold set done (D42):** 300 labels, 13 by the author and 287 AI-drafted then accepted; always describe it that way. Word list vs those labels: precision 0.788, recall 0.753, F1 0.770 (95% CI 0.722-0.819); logistic regression F1 0.741 and random forest 0.718, intervals overlap. Error types are in `reports/tables/extractor_error_types.csv`.
- **Bigger word list tried (D43/F40):** +23 terms mined from training reviews raised F1 only from 0.770 to 0.774, so the pipeline stays on the original list; remaining errors need context, not vocabulary.
- **Optional remaining step:** a second person (or you) re-labelling a sample would turn this into an independent check.

Later phases: not yet computed.

## Data and credits

Patient reviews come from the *Drug Review Dataset (Drugs.com)* in the UCI Machine Learning
Repository (Gräßer, Kallumadi, Malberg and Zaunseder, 2018), licensed CC BY 4.0. The dataset is
not included in this repository; `scripts/01_get_data.py` downloads it. This is a research and
education project. Nothing here is medical advice, and an ADR signal is a pattern to investigate,
not proof that a drug caused anything.
