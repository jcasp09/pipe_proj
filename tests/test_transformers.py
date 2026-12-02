import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from preppipe.transformers import MissingValueMarker, PercentileClipper


@pytest.fixture
def train():
    # 0..100 -> the 5th percentile is 5 and the 95th is 95
    return pd.DataFrame({"x": np.arange(101, dtype=float), "y": np.arange(101, dtype=float) * 10})


def test_learns_percentiles_per_column(train):
    clipper = PercentileClipper(lower_percentile=5, upper_percentile=95).fit(train)
    np.testing.assert_allclose(clipper.lower_, [5, 50])
    np.testing.assert_allclose(clipper.upper_, [95, 950])


def test_caps_outliers_and_keeps_every_row(train):
    clipper = PercentileClipper(upper_percentile=95).fit(train)
    new = pd.DataFrame({"x": [-1000.0, 50.0, 1000.0], "y": [0.0, 0.0, 1e9]})
    out = clipper.transform(new)
    assert out.shape == (3, 2)  # rule 6: cap, never drop
    np.testing.assert_allclose(out[:, 0], [-1000, 50, 95])  # no lower cap was asked for
    np.testing.assert_allclose(out[:, 1], [0, 0, 950])


def test_caps_come_from_fit_data_not_transform_data(train):
    """Leakage check: transforming different data must not change the learned caps."""
    clipper = PercentileClipper(upper_percentile=95).fit(train)
    clipper.transform(train * 1000)
    np.testing.assert_allclose(clipper.upper_, [95, 950])


def test_missing_values_are_ignored_and_kept():
    df = pd.DataFrame({"x": [1.0, np.nan, 3.0, np.nan, 5.0]})
    clipper = PercentileClipper(upper_percentile=50).fit(df)
    assert clipper.upper_[0] == 3  # median of 1, 3, 5 - the NaNs don't count
    out = clipper.transform(df)
    assert np.isnan(out[1, 0]) and np.isnan(out[3, 0])


def test_all_missing_column_means_no_cap():
    df = pd.DataFrame({"x": [np.nan, np.nan]})
    clipper = PercentileClipper(lower_percentile=1, upper_percentile=99).fit(df)
    assert clipper.lower_[0] == -np.inf and clipper.upper_[0] == np.inf


def test_transform_before_fit_raises(train):
    with pytest.raises(NotFittedError):
        PercentileClipper(upper_percentile=99).transform(train)


def test_works_with_sklearn_tools(train):
    """clone() (used by cross-validation) and pandas output need the sklearn conventions."""
    clipper = PercentileClipper(lower_percentile=1, upper_percentile=99)
    assert clone(clipper).get_params() == {"lower_percentile": 1, "upper_percentile": 99}

    out = clipper.set_output(transform="pandas").fit_transform(train)
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == ["x", "y"]


# ---------- MissingValueMarker (stateless: nothing is learned) ----------


def test_marks_codes_and_out_of_range_values_and_keeps_every_row():
    df = pd.DataFrame({"age": [0.0, 25.0, 98.0, 130.0, np.nan]})
    out = MissingValueMarker(missing_codes=[98], valid_min=1, valid_max=120).fit_transform(df)
    assert out.shape == (5, 1)  # rule 6: values become missing, rows are never dropped
    assert out["age"].tolist()[1] == 25
    assert out["age"].isna().tolist() == [True, False, True, True, True]


def test_text_codes_in_a_numeric_column_stored_as_text():
    """CSV columns with a "?" in them load as text: "12" must still become 12.0."""
    df = pd.DataFrame({"x": ["12", "?", " ? ", "98"]})
    out = MissingValueMarker(missing_codes=["?", 98]).fit_transform(df)
    assert out["x"].dtype == float
    assert out["x"].isna().tolist() == [False, True, True, True]


def test_leftover_text_in_a_numeric_column_raises_with_its_name():
    df = pd.DataFrame({"x": ["12", "n/a"]})
    with pytest.raises(ValueError, match="column 'x': 'n/a' is not a number"):
        MissingValueMarker(missing_codes=["?"]).fit_transform(df)


def test_categorical_codes_become_nan_that_the_imputer_recognizes():
    df = pd.DataFrame({"region": ["north", "?", "south", None], "code": [1, 96, 2, 96]})
    out = MissingValueMarker(missing_codes=["?", "96"], numeric=False).fit_transform(df)
    assert out["region"].tolist()[0] == "north"
    assert out["region"].isna().tolist() == [False, True, False, True]
    assert out["code"].isna().tolist() == [False, True, False, True]  # "96" matches 96
    # SimpleImputer only treats real NaN (not None or "?") as missing in text columns
    assert all(v != v for v in out["region"][out["region"].isna()])


def test_marker_learns_nothing_from_the_data():
    """Fit on one dataset or another: the same input gives the same output."""
    marker = MissingValueMarker(missing_codes=[-999], valid_min=0)
    new = pd.DataFrame({"x": [-999.0, -1.0, 5.0]})
    a = clone(marker).fit(pd.DataFrame({"x": [1.0, 2.0]})).transform(new)
    b = clone(marker).fit(pd.DataFrame({"x": [-999.0] * 50})).transform(new)
    pd.testing.assert_frame_equal(a, b)


def test_marker_works_with_sklearn_tools():
    marker = MissingValueMarker(missing_codes=[98], valid_min=0)
    assert clone(marker).get_params()["missing_codes"] == [98]
    with pytest.raises(NotFittedError):
        marker.transform(pd.DataFrame({"x": [1.0]}))
    out = marker.set_output(transform="pandas").fit_transform(pd.DataFrame({"x": [1.0, 98.0]}))
    assert list(out.columns) == ["x"]
