import numpy as np
import pandas as pd
import pytest

from modules import data_loader as dl


def test_loads_csv_and_dedupes_columns():
    df, notes = dl.load_file("a.csv", b"x,x,\n1,2,3\n4,5,6\n")
    assert df.columns.is_unique and df.columns[2] == "column_3"
    assert notes


def test_semicolon_csv_detected():
    df, _ = dl.load_file("a.csv", b"a;b\n1;2\n3;4\n")
    assert df.shape == (2, 2)


def test_empty_and_unsupported():
    with pytest.raises(dl.DataLoadError):
        dl.load_file("a.csv", b"")
    with pytest.raises(dl.DataLoadError):
        dl.load_file("a.txt", b"x")
    with pytest.raises(dl.DataLoadError):
        dl.load_file("a.csv", b"a,b\n")


def test_corrupt_excel():
    with pytest.raises(dl.DataLoadError):
        dl.load_file("a.xlsx", b"not an excel file")


def test_infinite_values_become_nan():
    df, notes = dl.prepare_frame(pd.DataFrame({"a": [1.0, np.inf, 3.0]}))
    assert df["a"].isna().sum() == 1 and any("infinite" in n for n in notes)


def test_size_limit():
    with pytest.raises(dl.DataLoadError):
        dl.load_file("a.csv", b"a\n" + b"1\n" * 10 + b" " * (dl.MAX_FILE_MB * 1024 * 1024))


@pytest.mark.parametrize("name", dl.SAMPLE_DATASETS)
def test_samples_load(name):
    assert len(dl.load_sample(name)) > 100
