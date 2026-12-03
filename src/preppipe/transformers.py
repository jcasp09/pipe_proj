"""Custom scikit-learn transformers (MissingValueMarker, DateFeatures, PercentileClipper).

These follow the scikit-learn estimator rules so they work inside Pipeline,
ColumnTransformer, clone() and cross-validation:
- __init__ only stores the settings it's given (the *strategy*).
- fit() learns values from the data and stores them in attributes ending in "_".
- transform() only uses those learned values; it never looks at the new data's stats.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from preppipe.schema import parse_dates

DATE_PARTS = ("year", "month", "day", "dayofweek", "hour")
_PANDAS_NAME = {"dayofweek": "day_of_week"}  # pandas deprecated .dt.dayofweek


class MissingValueMarker(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Turn missing-value codes (-999, 98, "?") and impossible values (age 0) into NaN.

    This is a *stateless* fix (CLAUDE.md rule 9): the rules are given up front, and
    fit() learns nothing from the data, so it's the same no matter which rows it sees.
    It runs first in a column's pipeline, so the clipper and imputer never learn from
    codes, and the imputer then fills the new gaps like any other missing value.

    Parameters
    ----------
    missing_codes : sequence of numbers / strings, or None
        Values that mean "missing". Text is matched after stripping spaces, so " ? " is "?".
    valid_min, valid_max : float or None
        Inclusive bounds for numeric columns; anything outside becomes missing.
    numeric : bool
        Numeric columns are returned as floats. Text left over after marking the codes
        raises an error naming it, instead of being silently turned into NaN.
    """

    def __init__(self, missing_codes=None, valid_min=None, valid_max=None, numeric=True):
        self.missing_codes = missing_codes
        self.valid_min = valid_min
        self.valid_max = valid_max
        self.numeric = numeric

    def fit(self, X, y=None):
        # Records n_features_in_ / feature_names_in_ only; there is nothing to learn.
        validate_data(self, X, skip_check_array=True)
        return self

    def transform(self, X):
        check_is_fitted(self)
        validate_data(self, X, skip_check_array=True, reset=False)
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        return X.apply(self._mark_column)

    def _mark_column(self, s: pd.Series) -> pd.Series:
        codes = list(self.missing_codes or [])
        text_codes = {c for c in codes if isinstance(c, str)}
        number_codes = [c for c in codes if not isinstance(c, str)]

        if not self.numeric:
            # Compare as text: categories may be numbers stored as text ("96") or the
            # other way round, so "96" and 96 both match either.
            is_code = s.notna() & s.astype(str).str.strip().isin({str(c) for c in codes})
            return s.mask(is_code)  # mask() fills with NaN, which SimpleImputer recognizes

        is_code = s.isin(codes)
        if text_codes and not pd.api.types.is_numeric_dtype(s):
            is_code |= s.notna() & s.astype(str).str.strip().isin(text_codes)
        s = _to_float(s.mask(is_code))
        s = s.mask(s.isin(number_codes))  # catches "98" stored as text
        if self.valid_min is not None:
            s = s.mask(s < self.valid_min)
        if self.valid_max is not None:
            s = s.mask(s > self.valid_max)
        return s


class DateFeatures(TransformerMixin, BaseEstimator):
    """Turn each date column into numeric calendar parts: signup -> signup_year, signup_month...

    Stateless like MissingValueMarker: a date's year or month doesn't depend on any
    other row, so fit() learns nothing. Missing dates give missing parts, which the
    imputer after this step fills. Text that isn't a date raises an error naming it.

    Parameters
    ----------
    parts : sequence of str
        Any of DATE_PARTS. dayofweek is 0 = Monday ... 6 = Sunday.
    dayfirst : bool
        Read "10/03/2004" as 10 March. Fixed in the recipe (decided from the training
        data), never re-detected per batch, so every batch is read the same way.
    """

    def __init__(self, parts=("year", "month", "dayofweek"), dayfirst=False):
        self.parts = parts
        self.dayfirst = dayfirst

    def fit(self, X, y=None):
        unknown = set(self.parts) - set(DATE_PARTS)
        if not self.parts or unknown:
            raise ValueError(f"parts must be a non-empty subset of {DATE_PARTS}, got {self.parts}")
        validate_data(self, X, skip_check_array=True)
        return self

    def transform(self, X):
        check_is_fitted(self)
        validate_data(self, X, skip_check_array=True, reset=False)
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.feature_names_in_)
        out = {}
        for name in X.columns:
            dates = _to_dates(X[name], self.dayfirst)
            for part in self.parts:
                out[f"{name}_{part}"] = getattr(dates.dt, _PANDAS_NAME.get(part, part)).astype(
                    float
                )
        return pd.DataFrame(out, index=X.index)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self)
        if input_features is not None:
            names = input_features
        elif hasattr(self, "feature_names_in_"):
            names = self.feature_names_in_
        else:  # fitted on a plain array: sklearn's default names
            names = [f"x{i}" for i in range(self.n_features_in_)]
        return np.array([f"{name}_{part}" for name in names for part in self.parts], dtype=object)


def _to_dates(s: pd.Series, dayfirst: bool) -> pd.Series:
    dates = parse_dates(s, dayfirst)
    bad = s[s.notna() & dates.isna()]
    if len(bad):
        raise ValueError(
            f"column {s.name!r}: {bad.iloc[0]!r} is not a date. If it means missing, "
            "add it to the column's missing codes."
        )
    return dates


def _to_float(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    numbers = pd.to_numeric(s, errors="coerce")
    bad = s[s.notna() & numbers.isna()]
    if len(bad):
        raise ValueError(
            f"column {s.name!r}: {bad.iloc[0]!r} is not a number. If it means missing, "
            "add it to the column's missing codes."
        )
    return numbers.astype(float)


class PercentileClipper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Cap each column at percentiles learned in fit (outliers are capped, never dropped).

    Missing values are ignored when learning the percentiles and stay missing,
    so this can run before the imputer.

    Parameters
    ----------
    lower_percentile, upper_percentile : float or None
        Percentiles between 0 and 100. None means "don't cap that side".
    """

    def __init__(self, lower_percentile=None, upper_percentile=None):
        self.lower_percentile = lower_percentile
        self.upper_percentile = upper_percentile

    def fit(self, X, y=None):
        # validate_data also records n_features_in_ and feature_names_in_ (for DataFrames),
        # which OneToOneFeatureMixin uses for get_feature_names_out.
        X = validate_data(self, X, dtype=float, ensure_all_finite="allow-nan")
        self.lower_ = self._learn(X, self.lower_percentile, fallback=-np.inf)
        self.upper_ = self._learn(X, self.upper_percentile, fallback=np.inf)
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, dtype=float, ensure_all_finite="allow-nan", reset=False)
        return np.clip(X, self.lower_, self.upper_)  # NaN stays NaN

    @staticmethod
    def _learn(X, percentile, fallback):
        if percentile is None:
            return np.full(X.shape[1], fallback)
        with warnings.catch_warnings():
            # An all-missing column gives NaN (plus a warning); treat it as "no cap".
            warnings.simplefilter("ignore", RuntimeWarning)
            values = np.nanpercentile(X, percentile, axis=0)
        return np.where(np.isnan(values), fallback, values)
