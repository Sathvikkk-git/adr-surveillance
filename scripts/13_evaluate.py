"""Phase 11, part 2 - evaluate the classifiers (D14, D35).

Three evaluations, kept apart:
 1. weak labels: test rows vs the lexicon rule's flag. Main set = unseen-text test rows, one per text (D23/D26);
    also all test rows, to show how much brand/generic copies of training texts inflate the score.
    This only measures how well a model COPIES the rule.
 2. gold set: the 300 reviews YOU labelled (annotation/gold_sample.csv), for the rule and both models. The real score.
 3. comparison table: rule vs logistic regression vs random forest on the gold set.
If the gold file is not filled in yet, 2 and 3 are skipped and the summary says so.

Writes reports/tables/eval_weak.json, model_comparison_weak.csv, (with gold) eval_gold.json, model_comparison.csv,
reports/evaluation_summary.md, figures eval_weak_confusion_logreg.png, eval_pr_curves.png, (with gold) eval_gold_confusion_*.png.

Usage:
    python scripts/13_evaluate.py
    python scripts/13_evaluate.py --gold OTHER.csv --out-dir SOMEWHERE   (dry run; used only to test the script)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import precision_recall_curve

from adr import config, eda, evaluation, labeling, modeling

GOLD = config.ROOT / "annotation" / "gold_sample.csv"
MODELS = ("logreg", "logreg_recall90", "rf")
LABEL = {"rule": "Lexicon rule", "logreg": "Logistic regression", "logreg_recall90": "Logistic regression (recall >= 0.90 threshold)",
         "rf": "Random forest"}


def predict_all(X, lr, rf, thr90):
    s_lr = lr.decision_function(X)
    s_rf = rf.predict_proba(X)[:, 1]
    return {"logreg": ((s_lr >= 0).astype(int), s_lr), "logreg_recall90": ((s_lr >= thr90).astype(int), s_lr),
            "rf": ((s_rf >= 0.5).astype(int), s_rf)}


def row(name, y, pred, score=None, n_boot=1000):
    m = evaluation.evaluate(y, pred, score)
    m.update(evaluation.bootstrap_ci(y, pred, n_boot))
    m["model"] = name
    return m


def table(results: dict, set_name: str) -> pd.DataFrame:
    rows = []
    for k, m in results.items():
        rows.append({"evaluation_set": set_name, "model": LABEL[k], "n": m["n"],
                     "precision": m["precision"], "precision_ci_low": m["precision_ci95"][0], "precision_ci_high": m["precision_ci95"][1],
                     "recall": m["recall"], "recall_ci_low": m["recall_ci95"][0], "recall_ci_high": m["recall_ci95"][1],
                     "f1": m["f1"], "f1_ci_low": m["f1_ci95"][0], "f1_ci_high": m["f1_ci95"][1], "roc_auc": m.get("roc_auc")})
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, default=GOLD)
    ap.add_argument("--out-dir", type=Path, default=None, help="write outputs here instead of reports/")
    args = ap.parse_args()
    config.ensure_dirs()
    reports = args.out_dir or config.REPORTS
    tables, figures = reports / "tables", reports / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    need = [config.MODELS / "logreg.joblib", config.MODELS / "rf.joblib", config.MODELS / "thresholds.json",
            config.DATA_PROCESSED / "X_test_tfidf.npz", config.DATA_PROCESSED / "ids_test.npy"]
    if any(not p.exists() for p in need):
        print("STOPPED: run scripts/12_train.py and scripts/05_tfidf.py first.")
        return 1
    lr, rf = joblib.load(config.MODELS / "logreg.joblib"), joblib.load(config.MODELS / "rf.joblib")
    thr90 = json.loads((config.MODELS / "thresholds.json").read_text())["logreg_recall90_threshold"]
    X, ids = sp.load_npz(config.DATA_PROCESSED / "X_test_tfidf.npz").tocsr(), np.load(config.DATA_PROCESSED / "ids_test.npy")
    flags = pd.read_parquet(config.DATA_INTERIM / "adr_flags.parquet")
    clean = pd.read_parquet(config.DATA_INTERIM / "reviews_clean.parquet",
                            columns=[config.ID_COLUMN, "split", "text_in_train", "is_canonical_in_split"]).set_index(config.ID_COLUMN)
    c = clean.loc[ids]
    train_ids = set(np.load(config.DATA_PROCESSED / "ids_train.npy").tolist())
    assert not train_ids & set(ids.tolist()), "a test ID is in the training IDs"
    y_all = modeling.get_labels(ids, flags)
    pred = predict_all(X, lr, rf, thr90)

    # ---- 1. weak labels ------------------------------------------------------------------------
    main_mask = ((c["split"] == "test") & (~c["text_in_train"]) & c["is_canonical_in_split"]).to_numpy()
    sets = {"unseen-text test rows, one per text (main)": main_mask, "all test rows (includes copies of training texts)": np.ones(len(ids), bool)}
    weak, tabs = {}, []
    for sname, mask in sets.items():
        res = {k: row(k, y_all[mask], p[mask], s[mask]) for k, (p, s) in pred.items()}
        weak[sname] = res
        tabs.append(table(res, sname))
    (tables / "eval_weak.json").write_text(json.dumps(weak, indent=2), encoding="utf-8")
    pd.concat(tabs).to_csv(tables / "model_comparison_weak.csv", index=False)
    mm = weak["unseen-text test rows, one per text (main)"]
    cm = mm["logreg"]["confusion_rows_true_0_1_cols_pred_0_1"]
    eda.plot_confusion(cm, figures / "eval_weak_confusion_logreg.png", "Logistic regression vs the word-list flag",
                       f"{mm['logreg']['n']:,} unseen-text test reviews (one per text). Rows: the rule's flag. Columns: the model's prediction. "
                       "This shows how well the model copies the rule, not how accurate the rule is.",
                       "Rule flag (potential ADR)", "Model prediction (potential ADR)")
    curves = {}
    for k in ("logreg", "rf"):
        p, r, _ = precision_recall_curve(y_all[main_mask], pred[k][1][main_mask])
        curves[LABEL[k]] = (p, r)
    eda.plot_pr_curves(curves, figures / "eval_pr_curves.png",
                       f"{int(main_mask.sum()):,} unseen-text test reviews, scored against the word-list flag (weak labels).")

    # ---- 2. gold set -----------------------------------------------------------------------------
    gold_msg, gold_tab = "PENDING: `annotation/gold_sample.csv` has not been labelled yet, so no model or rule has been scored against human labels.", None
    if args.gold.exists():
        g = pd.read_csv(args.gold, dtype={"human_adr": str}, encoding="utf-8-sig").fillna("")
        try:
            g = labeling.read_gold(g)
        except ValueError as e:
            gold_msg = f"PENDING: gold file not complete ({e})"
        else:
            assert not set(g[config.ID_COLUMN]) & train_ids, "gold IDs overlap the training IDs"
            pos = pd.Series(np.arange(len(ids)), index=ids)
            idx = pos.loc[g[config.ID_COLUMN]].to_numpy()
            yh = g["human_adr"].to_numpy()
            rule = flags.set_index(config.ID_COLUMN).loc[g[config.ID_COLUMN], "potential_adr"].to_numpy()
            gres = {"rule": row("rule", yh, rule)}
            gres.update({k: row(k, yh, p[idx], s[idx]) for k, (p, s) in pred.items()})
            (tables / "eval_gold.json").write_text(json.dumps(gres, indent=2), encoding="utf-8")
            gold_tab = table(gres, f"gold set, human labels (n = {len(g)})")
            gold_tab.to_csv(tables / "model_comparison.csv", index=False)
            for k in ("rule", "logreg", "rf"):
                eda.plot_confusion(gres[k]["confusion_rows_true_0_1_cols_pred_0_1"], figures / f"eval_gold_confusion_{k}.png",
                                   f"{LABEL[k]} vs your labels", f"{len(g)} unseen-text test reviews labelled by hand. Rows: your label. Columns: the prediction.",
                                   "Human label (potential ADR)", "Prediction (potential ADR)")
            gold_msg = "DONE"

    # ---- summary ---------------------------------------------------------------------------------
    def fmt(m):
        return f"precision {m['precision']:.3f} ({m['precision_ci95'][0]:.3f}-{m['precision_ci95'][1]:.3f}), recall {m['recall']:.3f} ({m['recall_ci95'][0]:.3f}-{m['recall_ci95'][1]:.3f}), F1 {m['f1']:.3f} ({m['f1_ci95'][0]:.3f}-{m['f1_ci95'][1]:.3f})"
    L = ["# Evaluation summary", "",
         "All models are fitted on training rows only (one row per distinct text). Intervals are 95% bootstrap intervals.", "",
         "## 1. Against the word-list flag (weak labels): how well does a model copy the rule?", ""]
    for sname, res in weak.items():
        L.append(f"**{sname}** (n = {res['logreg']['n']:,}, {100 * res['logreg']['positives'] / res['logreg']['n']:.1f}% flagged)")
        for k in MODELS:
            L.append(f"- {LABEL[k]}: {fmt(res[k])}, ROC-AUC {res[k]['roc_auc']:.3f}")
        L.append("")
    a, b = weak["unseen-text test rows, one per text (main)"]["logreg"]["f1"], weak["all test rows (includes copies of training texts)"]["logreg"]["f1"]
    L += [f"The logistic regression's F1 is {a:.3f} on unseen texts and {b:.3f} when copies of training texts are included: the difference is the inflation "
          "caused by brand/generic copies (D23). Even the unseen-text score is optimistic, because the labels come from the same rule the model is copying.", "",
          "## 2. Against human labels (gold set): the real performance", ""]
    if gold_msg == "DONE":
        for k in ("rule", "logreg", "logreg_recall90", "rf"):
            L.append(f"- {LABEL[k]}: {fmt(gres[k])}")
        L += ["", "Does the classifier beat the rule on human labels? Read the intervals: if they overlap, the sample (n = 300) cannot separate them. Either answer is a finding; write it down in DECISIONS.md."]
    else:
        L.append(gold_msg)
    (reports / "evaluation_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print("\nweak-label comparison table (main set):")
    print(tabs[0][["model", "n", "precision", "recall", "f1", "roc_auc"]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
