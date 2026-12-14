"""Run the whole pipeline in order (Phase 12). It has no logic of its own: it only calls the numbered scripts.

Two steps need a human and are handled gracefully:
  * 08 makes the annotation file once and will not overwrite your labels (exit 1 = file already exists = fine);
  * 09 needs your 300 labels (exit 2 = not labelled yet = skipped, the rest still runs).

Usage:
    python scripts/run_all.py                 # everything from 01
    python scripts/run_all.py --from 07       # start at step 07
    python scripts/run_all.py --only 11b      # one step
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
STEPS = [
    ("01", "01_get_data.py", "download / unpack the raw data"),
    ("02", "02_audit.py", "data audit"),
    ("03", "03_preprocess.py", "preprocessing"),
    ("04", "04_eda.py", "exploratory data analysis"),
    ("05", "05_tfidf.py", "TF-IDF features"),
    ("06", "06_sentiment.py", "TextBlob sentiment"),
    ("07", "07_extract_adr.py", "potential-ADR extraction"),
    ("08", "08_make_annotation_sample.py", "annotation sample (once)"),
    ("09", "09_validate_extractor.py", "extractor vs your labels (needs the labels)"),
    ("09b", "16_categorise_errors.py", "error categories for the gold set (needs step 09)"),
    ("10", "10_graph.py", "Drug-Condition graph"),
    ("11", "11_stats.py", "hypothesis tests H1-H4"),
    ("11b", "11b_signals.py", "signal detection, quadrants, trends"),
    ("12", "12_train.py", "train classifiers"),
    ("13", "13_evaluate.py", "evaluate classifiers"),
    ("14", "14_results_index.py", "results index"),
    ("15", "15_dashboard.py", "offline dashboard"),
]
TOLERATED = {"08": {1}, "09": {2, 1}, "09b": {1}}      # exit codes that mean "waiting for the human", not "broken"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="01")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    ids = [s[0] for s in STEPS]
    steps = [s for s in STEPS if s[0] == args.only] if args.only else STEPS[ids.index(args.start):]
    if not steps:
        print(f"unknown step; choose from {ids}")
        return 2
    t0 = time.time()
    for sid, script, what in steps:
        print(f"\n{'=' * 78}\n[{sid}] {script}: {what}\n{'=' * 78}", flush=True)
        t = time.time()
        rc = subprocess.run([sys.executable, str(SCRIPTS / script)]).returncode
        if rc == 0:
            print(f"-- [{sid}] done in {time.time() - t:.0f}s")
        elif rc in TOLERATED.get(sid, set()):
            print(f"-- [{sid}] waiting for the human step (exit {rc}); continuing")
        else:
            print(f"-- [{sid}] FAILED (exit {rc}); stopping")
            return rc
    print(f"\nall steps finished in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
