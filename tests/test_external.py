"""CADEC parsing and scoring on a made-up mini corpus in brat format."""
from pathlib import Path

from adr import adr_extraction as ax, external


def make(root: Path):
    (root / "text").mkdir(parents=True)
    (root / "original").mkdir()
    posts = {
        "P1": ("Took it for a month. I get bad nausea and my head hurts.", "T1\tADR 25 36\tbad nausea\nT2\tDrug 0 4\tTook\n#1\tAnnotatorNotes T1\tnote\n"),
        "P2": ("Works great, no side effects at all.", "T1\tDisease 0 5\tWorks\n"),
        "P3": ("Terrible dizziness after each dose.", "T1\tADR 9 18\tdizziness\n"),
    }
    for k, (txt, ann) in posts.items():
        (root / "text" / f"{k}.txt").write_text(txt, encoding="utf-8")
        (root / "original" / f"{k}.ann").write_text(ann, encoding="utf-8")


def test_parse_and_load(tmp_path):
    make(tmp_path)
    assert [s["type"] for s in external.parse_ann(tmp_path / "original" / "P1.ann")] == ["ADR", "Drug"]
    p = external.load_posts(tmp_path)
    assert list(p["human_adr"]) == [1, 0, 1] and p.loc[0, "adr_texts"] == "bad nausea"


def test_discontinuous_span(tmp_path):
    f = tmp_path / "x.ann"
    f.write_text("T1\tADR 5 10;15 20\tpain in knee\n", encoding="utf-8")
    s = external.parse_ann(f)[0]
    assert (s["start"], s["end"]) == (5, 20)


def test_score_runs_on_pipeline_lexicon(tmp_path):
    make(tmp_path)
    r = external.score(external.load_posts(tmp_path), ax.load_lexicon(), ax.load_negation())
    assert r["n_posts"] == 3 and r["confusion_rows_human_0_1_cols_extractor_0_1"] == [[1, 0], [0, 2]]
    assert r["phrase_coverage"] == 1.0
