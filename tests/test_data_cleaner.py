import numpy as np
import pandas as pd
import pytest

from modules import data_cleaner as dc


@pytest.fixture
def df():
    return pd.DataFrame({"n": [1.0, 2.0, np.nan, 4.0, 100.0], "c": ["a", " A", None, "b", "b"]})


def test_original_not_mutated(df):
    before = df.copy()
    dc.fill_missing(df, "median", ["n"])
    dc.drop_missing(df, ["n"])
    dc.cap_outliers(df, ["n"])
    pd.testing.assert_frame_equal(df, before)


def test_fill_strategies(df):
    out, _ = dc.fill_missing(df, "mean", ["n"])
    assert out["n"].isna().sum() == 0 and out.loc[2, "n"] == pytest.approx(26.75)
    out, _ = dc.fill_missing(df, "mode", ["c"])
    assert out["c"].isna().sum() == 0
    with pytest.raises(ValueError):
        dc.fill_missing(df, "mean", ["c"])
    with pytest.raises(ValueError):
        dc.fill_missing(df, "constant", ["n"], "abc")


def test_drop_and_duplicates(df):
    assert len(dc.drop_missing(df, ["n", "c"])[0]) == 4
    assert len(dc.remove_duplicates(pd.concat([df, df]))[0]) == len(df)


def test_outliers(df):
    capped, _ = dc.cap_outliers(df, ["n"])
    assert capped["n"].max() < 100
    filtered, _ = dc.filter_outliers(df, ["n"])
    assert 100.0 not in filtered["n"].values


def test_convert_and_text(df):
    out, desc = dc.convert_dtype(df, ["c"], "numeric")
    assert out["c"].isna().all() and "could not be converted" in desc
    out, _ = dc.convert_dtype(pd.DataFrame({"d": ["2024-01-05", "bad"]}), ["d"], "datetime")
    assert pd.api.types.is_datetime64_any_dtype(out["d"])
    out, _ = dc.standardise_text(df, ["c"], True, "lower")
    assert out["c"].iloc[1] == "a"
    assert len(dc.category_variants(df, "c")) == 1
