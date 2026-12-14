"""Tests for adr.io (Phase 1)."""

from __future__ import annotations

import zipfile

import pytest

from adr import config
from adr.io import DataNotFoundError, extract_tsvs, load_raw, sha256


def test_load_raw_renames_id_column(tiny_raw_tsv, tiny_reviews):
    df = load_raw("train", path=tiny_raw_tsv)
    assert list(df.columns) == config.EXPECTED_COLUMNS
    assert df.columns[0] == "uniqueID"
    assert "Unnamed: 0" not in df.columns
    assert df["uniqueID"].tolist() == tiny_reviews["uniqueID"].tolist()
    assert df.shape == (10, 7)


def test_load_raw_reads_kaggle_csv_copy(tmp_path, tiny_reviews):
    # Kaggle copy: comma-separated, ID column already named uniqueID (D20).
    path = tmp_path / "drugsComTrain_raw.csv"
    tiny_reviews.to_csv(path, index=False)
    df = load_raw("train", path=path)
    assert list(df.columns) == config.EXPECTED_COLUMNS
    assert df.shape == (10, 7)
    assert df["review"].iloc[2] == tiny_reviews["review"].iloc[2]


def test_raw_path_prefers_tsv_then_csv(tmp_path):
    from adr import io as adr_io
    old = config.DATA_RAW
    try:
        config.DATA_RAW = tmp_path
        assert adr_io.raw_path("test").name == "drugsComTest_raw.tsv"  # neither exists
        (tmp_path / "drugsComTest_raw.csv").write_text("x")
        assert adr_io.raw_path("test").name == "drugsComTest_raw.csv"
        (tmp_path / "drugsComTest_raw.tsv").write_text("x")
        assert adr_io.raw_path("test").name == "drugsComTest_raw.tsv"
    finally:
        config.DATA_RAW = old


def test_load_raw_keeps_missing_condition_as_missing(tiny_raw_tsv):
    # Filling missing values is a preprocessing decision (Phase 3), not a loading one.
    df = load_raw("train", path=tiny_raw_tsv)
    assert df["condition"].isna().sum() == 1


def test_load_raw_missing_file_gives_helpful_error(tmp_path):
    with pytest.raises(DataNotFoundError, match="01_get_data.py"):
        load_raw("train", path=tmp_path / "nope.tsv")


def test_load_raw_rejects_unknown_split():
    with pytest.raises(ValueError):
        load_raw("validation")


def test_extract_tsvs_only_extracts_named_files_flat(tmp_path):
    zpath = tmp_path / "drugsCom_raw.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("nested/drugsComTrain_raw.tsv", "a\tb\n1\t2\n")
        zf.writestr("drugsComTest_raw.tsv", "a\tb\n3\t4\n")
        zf.writestr("../evil.txt", "should not be extracted")
    out = tmp_path / "raw"
    written = extract_tsvs(zpath, out)
    assert sorted(p.name for p in written) == ["drugsComTest_raw.tsv", "drugsComTrain_raw.tsv"]
    assert sorted(p.name for p in out.iterdir()) == ["drugsComTest_raw.tsv", "drugsComTrain_raw.tsv"]
    assert not (tmp_path / "evil.txt").exists()


def test_extract_tsvs_reports_missing_member(tmp_path):
    zpath = tmp_path / "bad.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("other.tsv", "x")
    with pytest.raises(ValueError, match="does not contain"):
        extract_tsvs(zpath, tmp_path / "raw")


def test_sha256_is_stable(tmp_path):
    p = tmp_path / "f.txt"
    p.write_bytes(b"abc")
    assert sha256(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_config_paths_live_under_root():
    for d in config.ALL_DIRS:
        assert config.ROOT in d.parents
