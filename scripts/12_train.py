"""Phase 11, part 1 - train the ADR screening classifiers on TRAIN ONLY (D12, D13, D29).

Label = the lexicon rule's `potential_adr` flag (weak label). Rows = one per distinct training text (X_train_tfidf).
Writes models/logreg.joblib, models/rf.joblib, models/thresholds.json, reports/tables/model_cv_results.csv,
logreg_top_coefficients.csv, train_summary.json and reports/figures/logreg_top_coefficients.png.

Usage:
    python scripts/12_train.py                 # both models
    python scripts/12_train.py --only rf       # (re)train one model
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

from adr import config, eda, evaluation, modeling

N_TREES = 150


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["lr", "rf"], default=None)
    args = ap.parse_args()
    config.ensure_dirs()
    xp, ip = config.DATA_PROCESSED / "X_train_tfidf.npz", config.DATA_PROCESSED / "ids_train.npy"
    fp = config.DATA_INTERIM / "adr_flags.parquet"
    if not (xp.exists() and ip.exists() and fp.exists()):
        print("STOPPED: need X_train_tfidf.npz, ids_train.npy (script 05) and adr_flags.parquet (script 07).")
        return 1
    X, ids = sp.load_npz(xp).tocsr(), np.load(ip)
    y = modeling.get_labels(ids, pd.read_parquet(fp))
    assert X.shape[0] == len(y) == len(set(ids.tolist())), "rows must be one per distinct training text"
    summ_path = config.TABLES / "train_summary.json"
    summ = json.loads(summ_path.read_text()) if summ_path.exists() else {}
    summ.update({"train_rows": int(len(y)), "weak_positive_rate": float(y.mean()), "positives": int(y.sum())})
    print(f"train rows {len(y):,}; weak positive rate {y.mean():.3f}")

    if args.only in (None, "lr"):
        t = time.time()
        grid = modeling.train_logreg(X, y)
        lr = grid.best_estimator_
        pd.DataFrame(grid.cv_results_)[["param_C", "mean_test_score", "std_test_score", "rank_test_score"]].rename(
            columns={"mean_test_score": "cv_f1_mean", "std_test_score": "cv_f1_std"}).to_csv(
            config.TABLES / "model_cv_results.csv", index=False)
        oof = modeling.out_of_fold_scores(lr, X, y)
        thr = evaluation.recall_oriented_threshold(y, oof, 0.9)
        oof_m = evaluation.evaluate(y, (oof >= thr).astype(int), oof)
        joblib.dump(lr, config.MODELS / "logreg.joblib")
        (config.MODELS / "thresholds.json").write_text(json.dumps({"logreg_recall90_threshold": thr}), encoding="utf-8")
        vec = joblib.load(config.MODELS / "tfidf_vectorizer.joblib")
        top = modeling.top_coefficients(lr, vec, 25)
        top.to_csv(config.TABLES / "logreg_top_coefficients.csv", index=False)
        eda.plot_top_coefficients(top, config.FIGURES / "logreg_top_coefficients.png", len(y))
        summ["logreg"] = {"best_C": float(grid.best_params_["C"]), "cv_f1": float(grid.best_score_),
                          "oof_at_recall90_threshold": oof_m, "threshold": thr, "seconds": round(time.time() - t, 1)}
        print(f"LR: best C {grid.best_params_['C']}, CV F1 {grid.best_score_:.3f}, {time.time() - t:.0f}s")
        print(top.head(15).to_string(index=False)); print(top.tail(15).to_string(index=False))

    if args.only in (None, "rf"):
        t = time.time()
        rf = modeling.make_random_forest(N_TREES).fit(X, y)
        joblib.dump(rf, config.MODELS / "rf.joblib", compress=3)
        summ["rf"] = {"n_trees": N_TREES, "k_features": 2000, "train_accuracy": float(rf.score(X, y)),
                      "seconds": round(time.time() - t, 1)}
        print(f"RF: {N_TREES} trees, train accuracy {summ['rf']['train_accuracy']:.3f}, {time.time() - t:.0f}s")

    summ_path.write_text(json.dumps(summ, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
