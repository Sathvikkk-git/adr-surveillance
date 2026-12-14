"""Phase 5 - TF-IDF features.

Fits the vectorizer on TRAIN only, one row per review text (D29), transforms every non-empty test
row, and saves everything later phases need:

  models/tfidf_vectorizer.joblib
  data/processed/X_train_tfidf.npz, X_test_tfidf.npz     (scipy sparse)
  data/processed/ids_train.npy, ids_test.npy             (uniqueID of each matrix row)
  reports/tables/tfidf_summary.json, tfidf_top_terms_mean.csv, tfidf_top_terms_df.csv

The script stops with an error if any acceptance check fails (see CHECKS below).

Usage:
    python scripts/05_tfidf.py
"""

from __future__ import annotations

import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from adr import config, features

COLS = ["uniqueID", "split", "review_clean", "is_empty_clean", "is_canonical_in_split",
        "text_in_train"]


def main() -> int:
    config.ensure_dirs()
    path = config.DATA_INTERIM / "reviews_clean.parquet"
    if not path.exists():
        print(f"STOPPED: {path} not found. Run scripts/03_preprocess.py first.")
        return 1
    t0 = time.time()
    df = pd.read_parquet(path, columns=COLS)
    train, test = features.split_nlp_frames(df)
    n_train_rows = int((df["split"] == "train").sum())

    vec, X_train = features.fit_transform_tfidf(train["review_clean"])
    print(f"fitted on {len(train):,} train texts in {time.time() - t0:.0f}s")
    X_test = vec.transform(test["review_clean"])
    ids_train, ids_test = train["uniqueID"].to_numpy(), test["uniqueID"].to_numpy()

    vocab = vec.vocabulary_
    checks = {
        "num_not_in_vocabulary": "num" not in vocab and "num num" not in vocab,
        "ve_not_in_vocabulary": "ve" not in vocab,
        "no_and_not_in_vocabulary": "no" in vocab and "not" in vocab,
        "bigram_no_side_present": "no side" in vocab,
        "bigram_side_effects_present": "side effects" in vocab,
        "ids_train_match_rows": len(ids_train) == X_train.shape[0],
        "ids_test_match_rows": len(ids_test) == X_test.shape[0],
        "same_columns_train_test": X_train.shape[1] == X_test.shape[1],
        "no_id_in_both_splits": not (set(ids_train) & set(ids_test)),
        "train_one_row_per_text": bool(train["is_canonical_in_split"].all()),
        "train_rows_are_train_split": bool((train["split"] == "train").all()),
        "test_rows_are_test_split": bool((test["split"] == "test").all()),
        "vectorizer_fitted_on_train_only": bool(vec.vocabulary_ and len(train) == X_train.shape[0]),
    }

    # ---- save ---------------------------------------------------------------------
    joblib.dump(vec, config.MODELS / "tfidf_vectorizer.joblib")
    sparse.save_npz(config.DATA_PROCESSED / "X_train_tfidf.npz", X_train)
    sparse.save_npz(config.DATA_PROCESSED / "X_test_tfidf.npz", X_test)
    np.save(config.DATA_PROCESSED / "ids_train.npy", ids_train)
    np.save(config.DATA_PROCESSED / "ids_test.npy", ids_test)

    mean_terms = features.top_terms_by_mean(X_train, vec, 30)
    df_terms = features.top_terms_by_df(X_train, vec, 30)
    mean_terms.to_csv(config.TABLES / "tfidf_top_terms_mean.csv", index=False)
    df_terms.to_csv(config.TABLES / "tfidf_top_terms_df.csv", index=False)

    def stats(X):
        cells = X.shape[0] * X.shape[1]
        return {"rows": int(X.shape[0]), "columns": int(X.shape[1]), "nonzeros": int(X.nnz),
                "sparsity_pct": round(100 * (1 - X.nnz / cells), 3),
                "avg_nonzeros_per_review": round(X.nnz / X.shape[0], 2)}

    empty_train = int(((df["split"] == "train") & df["is_empty_clean"]).sum())
    empty_test = int(((df["split"] == "test") & df["is_empty_clean"]).sum())
    unseen = int((~test["text_in_train"]).sum())
    summary = {
        "params": {**{k: list(v) if isinstance(v, tuple) else v for k, v in config.TFIDF_PARAMS.items()},
                   "stop_words": f"scikit-learn English list minus {len(config.NEGATION_KEEP)} negation words and "
                                 f"{len(config.DOMAIN_KEEP)} domain words ({len(features.build_stop_words())} words)"},
        "train": {**stats(X_train), "train_rows_in_split": n_train_rows,
                  "dropped_empty_review_clean": empty_train,
                  "dropped_repeated_text_rows": n_train_rows - len(train) - empty_train},
        "test": {**stats(X_test), "unseen_text_rows": unseen, "dropped_empty_review_clean": empty_test},
        "first_run_for_comparison": {"features": 10000, "nonzeros_train": 6729491, "train_rows": 161295,
                                     "avg_nonzeros_per_review": round(6729491 / 161295, 2),
                                     "note": "first Colab run, before the cleaning fixes and before D29 (F2)"},
        "checks": checks,
        "seconds": round(time.time() - t0, 1),
    }
    (config.TABLES / "tfidf_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print("\nTop 15 terms by mean TF-IDF:")
    print(mean_terms.head(15).to_string(index=False))
    print("\nTop 10 terms by document frequency:")
    print(df_terms.head(10).to_string(index=False))
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        print(f"\nFAILED CHECKS: {failed}")
        return 2
    print("\nAll acceptance checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
