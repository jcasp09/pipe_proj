import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from preppipe.transformers import PercentileClipper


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
