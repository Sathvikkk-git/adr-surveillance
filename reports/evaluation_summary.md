# Evaluation summary

All models are fitted on training rows only (one row per distinct text). Intervals are 95% bootstrap intervals.

## 1. Against the word-list flag (weak labels): how well does a model copy the rule?

**unseen-text test rows, one per text (main)** (n = 16,148, 55.1% flagged)
- Logistic regression: precision 0.913 (0.907-0.919), recall 0.868 (0.862-0.875), F1 0.890 (0.885-0.895), ROC-AUC 0.953
- Logistic regression (recall >= 0.90 threshold): precision 0.894 (0.887-0.900), recall 0.897 (0.890-0.903), F1 0.895 (0.890-0.900), ROC-AUC 0.953
- Random forest: precision 0.872 (0.864-0.879), recall 0.890 (0.884-0.896), F1 0.881 (0.876-0.886), ROC-AUC 0.937

**all test rows (includes copies of training texts)** (n = 53,764, 56.5% flagged)
- Logistic regression: precision 0.936 (0.933-0.939), recall 0.901 (0.898-0.905), F1 0.918 (0.916-0.920), ROC-AUC 0.970
- Logistic regression (recall >= 0.90 threshold): precision 0.920 (0.917-0.923), recall 0.926 (0.923-0.929), F1 0.923 (0.921-0.925), ROC-AUC 0.970
- Random forest: precision 0.893 (0.890-0.896), recall 0.914 (0.911-0.917), F1 0.903 (0.901-0.906), ROC-AUC 0.956

The logistic regression's F1 is 0.890 on unseen texts and 0.918 when copies of training texts are included: the difference is the inflation caused by brand/generic copies (D23). Even the unseen-text score is optimistic, because the labels come from the same rule the model is copying.

## 2. Against human labels (gold set): the real performance

- Lexicon rule: precision 0.788 (0.724-0.848), recall 0.753 (0.691-0.815), F1 0.770 (0.722-0.819)
- Logistic regression: precision 0.751 (0.685-0.808), recall 0.730 (0.663-0.797), F1 0.741 (0.688-0.791)
- Logistic regression (recall >= 0.90 threshold): precision 0.747 (0.685-0.804), recall 0.764 (0.701-0.829), F1 0.756 (0.708-0.803)
- Random forest: precision 0.722 (0.655-0.784), recall 0.713 (0.647-0.782), F1 0.718 (0.663-0.773)

Does the classifier beat the rule on human labels? Read the intervals: if they overlap, the sample (n = 300) cannot separate them. Either answer is a finding; write it down in DECISIONS.md.
