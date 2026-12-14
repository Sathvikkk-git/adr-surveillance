"""Shared test fixtures.

``tiny_reviews`` is a 10-row dataset with the real column names and the tricky
cases met in the Colab work, so later phases can test cleaning, negation and
dose extraction on inputs whose correct answers we know by hand.
"""

from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def tiny_reviews() -> pd.DataFrame:
    """Ten reviews in the format returned by ``adr.io.load_raw`` (ID = uniqueID)."""
    rows = [
        # uniqueID, drugName, condition, review, rating, date, usefulCount
        (206461, "Valsartan", "Left Ventricular Dysfunction",
         '"It has no side effect, I take it in combination of Bystolic 5 Mg and Fish Oil"',
         9.0, "May 20, 2012", 27),
        (95260, "Guanfacine", "ADHD",
         '"I&#039;ve had no nausea at all, my son is doing great"', 8.0, "April 27, 2010", 192),
        (92703, "Lybrel", "Birth Control",
         '"Don&#039;t take 20mg. I had terrible headaches and gained weight."', 2.0,
         "December 14, 2009", 17),
        (138000, "Ifosfamide", "Testicular Cance", '"-"', 10.0, "September 1, 2014", 0),
        (35696, "Buprenorphine / naloxone", None,
         '"Suboxone has completely turned my life around."', 9.0, "November 27, 2016", 37),
        (155963, "Cialis", "Benign Prostatic Hyperplasia",
         '"No headache, but terrible nausea."', 3.0, "November 28, 2015", 43),
        (165907, "Levonorgestrel", "Emergency Contraception",
         '"No dizziness. Then I got a rash."', 4.0, "March 7, 2017", 5),
        (102654, "Aripiprazole", "Bipolar Disorde",
         '"Dry mouth was annoying but my mood is stable"', 7.0, "March 14, 2015", 32),
        (74811, "Keppra", "Epilepsy",
         '"I can&#039;t sleep and I&#039;m always tired. See http://example.com"', 4.0,
         "August 9, 2016", 11),
        (48928, "Ethinyl estradiol / levonorgestrel", "Birth Control",
         '"Works great! Lost 5 lbs in 2 weeks &amp; no spotting."', 10.0, "December 8, 2016", 1),
    ]
    return pd.DataFrame(rows, columns=["uniqueID", "drugName", "condition", "review",
                                       "rating", "date", "usefulCount"])


@pytest.fixture
def tiny_raw_tsv(tmp_path, tiny_reviews):
    """Write ``tiny_reviews`` as a TSV in the *raw* UCI layout (unnamed first column)."""
    raw = tiny_reviews.set_index("uniqueID")
    raw.index.name = None  # raw files have an empty header for the ID column
    path = tmp_path / "drugsComTrain_raw.tsv"
    raw.to_csv(path, sep="\t")
    return path
