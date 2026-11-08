"""Custom scikit-learn transformers (e.g. SentinelReplacer, PercentileClipper).

These follow the scikit-learn estimator rules so they work inside Pipeline,
ColumnTransformer, clone() and cross-validation:
- __init__ only stores the settings it's given (the *strategy*).
- fit() learns values from the data and stores them in attributes ending in "_".
- transform() only uses those learned values; it never looks at the new data's stats.
"""

import warnings

import numpy as np
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.utils.validation import check_is_fitted, validate_data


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
