"""Single source of truth for paths, seeds and tunable parameters.

Why this file exists: if a value such as ``max_features=10000`` is typed in
three scripts and later changed in one, results silently stop matching the
documentation. Every script imports its settings from here instead.
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Repo root = two levels above this file (src/adr/config.py -> repo root).
# ADR_ROOT can override it, e.g. if the package is installed non-editably.
ROOT: Path = Path(os.environ.get("ADR_ROOT", Path(__file__).resolve().parents[2]))

DATA_RAW: Path = ROOT / "data" / "raw"              # downloaded files, never modified
DATA_INTERIM: Path = ROOT / "data" / "interim"      # cleaned / per-stage tables
DATA_PROCESSED: Path = ROOT / "data" / "processed"  # model-ready matrices, graphs
MODELS: Path = ROOT / "models"                      # fitted vectorizer and classifiers
REPORTS: Path = ROOT / "reports"
FIGURES: Path = REPORTS / "figures"
TABLES: Path = REPORTS / "tables"
RESOURCES: Path = ROOT / "resources"                # hand-made lexicons and mapping files
ANNOTATION: Path = ROOT / "annotation"              # human gold-set labels

ALL_DIRS = (DATA_RAW, DATA_INTERIM, DATA_PROCESSED, MODELS, FIGURES, TABLES,
            RESOURCES, ANNOTATION)


def ensure_dirs() -> None:
    """Create every project directory if missing (safe to call repeatedly)."""
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Data source (UCI Drug Review Dataset (Drugs.com), dataset id 462)
# ---------------------------------------------------------------------------
DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00462/drugsCom_raw.zip"
)
DATASET_ZIP = "drugsCom_raw.zip"
TRAIN_FILE = "drugsComTrain_raw.tsv"
TEST_FILE = "drugsComTest_raw.tsv"
SPLIT_FILES = {"train": TRAIN_FILE, "test": TEST_FILE}

# Two published copies of the same dataset exist (D20):
#   UCI archive : tab-separated .tsv, unnamed ID column, dates like "May 20, 2012"
#   Kaggle copy : comma-separated .csv, ID column "uniqueID", dates like "20-May-12"
# For each split the loader uses the first file that exists, in this order.
SPLIT_CANDIDATES = {
    split: [name, name.replace(".tsv", ".csv")] for split, name in SPLIT_FILES.items()
}
SEPARATORS = {".tsv": "\t", ".csv": ","}
DATE_FORMATS = ("%B %d, %Y", "%d-%b-%y")  # UCI format, Kaggle format

# Raw first column has an empty header, which pandas names "Unnamed: 0".
# We rename it to the documented name and keep it as an identifier only (D2).
RAW_ID_COLUMN = "Unnamed: 0"
ID_COLUMN = "uniqueID"
EXPECTED_COLUMNS = [ID_COLUMN, "drugName", "condition", "review", "rating",
                    "date", "usefulCount"]

# Observed in the original Colab audit; used as a check, not as an assumption.
EXPECTED_SHAPES = {"train": (161_297, 7), "test": (53_766, 7)}

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# TF-IDF (Phase 5) — same parameters as the first Colab run so results compare
# ---------------------------------------------------------------------------
TFIDF_PARAMS = dict(max_features=10_000, ngram_range=(1, 2), min_df=5, max_df=0.95)

# Removed from scikit-learn's English stop list, because removing them turns
# "no side effects" into "side effects" (D6).
NEGATION_KEEP = frozenset({
    "no", "not", "nor", "never", "none", "nothing", "without", "neither", "cannot",
})

# Content words that scikit-learn's generic English stop list also removes, but that carry meaning in
# drug reviews (D30). "side" alone is in ~27% of reviews ("side effects"); the list also removes
# "back" (back pain), "cry", "full", "empty", "interest" (loss of interest), "thin", "thick",
# "system" and "move". Function words (the, and, ...) stay removed.
DOMAIN_KEEP = frozenset({
    "side", "back", "cry", "full", "empty", "interest", "thin", "thick", "system", "move",
})

# ---------------------------------------------------------------------------
# Sentiment (Phase 6)
# ---------------------------------------------------------------------------
NEUTRAL_BAND = 0.05  # |polarity| <= 0.05 -> "neutral" (D9)

# ADR extraction (Phase 7, D10)
ADR_LEXICON: Path = RESOURCES / "adr_lexicon_approved.csv"   # the draft adr_lexicon.csv is kept as history (F30)
NEGATION_FILE: Path = RESOURCES / "negation_triggers.txt"
NEGATION_WINDOW = 5  # a negation trigger counts if it is within this many words before the term

# ---------------------------------------------------------------------------
# ADR extraction (Phase 7)
# ---------------------------------------------------------------------------
NEGATION_WINDOW = 5  # tokens before an ADR term searched for a negation trigger

# ---------------------------------------------------------------------------
# Statistics (Phase 10)
# ---------------------------------------------------------------------------
TOP_K_CONDITIONS = 8
MIN_GROUP_SIZE = 1_000
ALPHA = 0.05

# ---------------------------------------------------------------------------
# Gold-set annotation (Phase 8)
# ---------------------------------------------------------------------------
GOLD_SAMPLE_SIZE = 300
