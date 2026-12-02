import numpy as np
import pandas as pd
import pytest

import preppipe.correlation as correlation
from preppipe.correlation import (
    Measure,
    correlation_ratio,
    correlation_report,
    cramers_v,
    spearman,
)
from preppipe.schema import ColumnType
from preppipe.split import TaskType

NUM, CAT = ColumnType.NUMERIC, ColumnType.CATEGORICAL
N = 1000


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def train(rng):
    """A training split with one known relation of each kind."""
    income = rng.lognormal(8, 0.5, N)
    default = (rng.random(N) < 0.2).astype(int)
    return pd.DataFrame(
        {
            "income": income,
            "income_k": income / 1000 + rng.normal(0, 0.01, N),  # near-duplicate of income
            "age": rng.integers(20, 80, N).astype(float),  # unrelated to everything
            "city": rng.choice(["NY", "LA", "SF"], N),  # unrelated to everything
            "default_label": np.where(default == 1, "yes", "no"),  # the target, as text: leak!
            "signup": pd.date_range("2024-01-01", periods=N, freq="h"),  # not analyzed
            "default": default,
        }
    )


TYPES = {"income": NUM, "income_k": NUM, "age": NUM, "city": CAT,
         "default_label": CAT, "signup": ColumnType.DATETIME}  # fmt: skip


@pytest.fixture
def report(train):
    return correlation_report(train, TYPES, target="default", task=TaskType.CLASSIFICATION)


def issue_pairs(report, kind):
    return {(i.column, i.kind) for i in report.issues if i.kind == kind}


# ---------- the three measures ----------


def test_spearman_catches_any_monotonic_relation_and_keeps_the_sign(rng):
    x = pd.Series(rng.uniform(0, 10, 200))
    assert spearman(x, x**3) == pytest.approx(1)  # not linear, still perfectly related
    assert spearman(x, -x) == pytest.approx(-1)


def test_correlation_ratio_extremes(rng):
    groups = pd.Series(rng.choice(["a", "b", "c"], 600))
    decided = groups.map({"a": 1.0, "b": 2.0, "c": 3.0})
    assert correlation_ratio(groups, decided) == pytest.approx(1)
    assert correlation_ratio(groups, pd.Series(rng.normal(0, 1, 600))) < 0.1


def test_correlation_ratio_is_not_driven_by_a_few_huge_values(rng):
    """On raw values, one 1e9 in group "a" would make "a" look very different."""
    groups = pd.Series(rng.choice(["a", "b"], 500))
    values = pd.Series(rng.normal(0, 1, 500))
    values[groups[groups == "a"].index[:3]] = 1e9
    assert correlation_ratio(groups, values) < 0.15


def test_cramers_v_extremes(rng):
    a = pd.Series(rng.choice(list("pqrs"), 500))
    assert cramers_v(a, a.map({"p": "x", "q": "y", "r": "z", "s": "w"})) == pytest.approx(1)


def test_cramers_v_bias_correction_for_many_categories(rng):
    """Two *unrelated* 40-level columns: plain V would be ~0.25 at this size."""
    a = pd.Series(rng.integers(0, 40, 800).astype(str))
    b = pd.Series(rng.integers(0, 40, 800).astype(str))
    assert cramers_v(a, b) < 0.1


@pytest.mark.parametrize(
    "func, x, y",
    [
        pytest.param(spearman, [1.0] * 20, list(range(20)), id="spearman-constant"),
        pytest.param(correlation_ratio, ["a"] * 20, list(range(20)), id="eta-one-group"),
        pytest.param(cramers_v, ["a"] * 20, list("ab") * 10, id="cramers-one-level"),
        pytest.param(spearman, [1.0, 2.0], [1.0, 2.0], id="too-few-rows"),
    ],
)
def test_no_estimate_gives_nan_not_an_error(func, x, y):
    assert np.isnan(func(pd.Series(x), pd.Series(y)))


# ---------- the report ----------


def test_matrix_covers_the_features_only(report):
    names = ["income", "income_k", "age", "city", "default_label"]
    assert list(report.matrix.index) == names and list(report.matrix.columns) == names
    assert (np.diag(report.matrix) == 1).all()
    pd.testing.assert_frame_equal(report.matrix, report.matrix.T)  # symmetric


def test_each_pair_uses_the_measure_for_its_types(report):
    measures = {t.column: t.measure for t in report.target}  # target is categorical here
    assert measures["income"] == Measure.CORRELATION_RATIO
    assert measures["city"] == Measure.CRAMERS_V


def test_regression_target_uses_spearman_for_numeric_features(train):
    report = correlation_report(train, {"income_k": NUM}, "income", TaskType.REGRESSION)
    [assoc] = report.target
    assert assoc.measure == Measure.SPEARMAN
    assert assoc.strength > 0.99 and assoc.direction > 0


def test_leaky_feature_is_flagged_and_ranked_first(report):
    assert report.target[0].column == "default_label"
    assert issue_pairs(report, "leakage") == {("default_label", "leakage")}
    assert report.issues[0].kind == "leakage"  # HIGH severity sorts first


def test_near_duplicate_features_are_flagged(report):
    assert issue_pairs(report, "multicollinearity") == {("income", "multicollinearity")}
    [issue] = [i for i in report.issues if i.kind == "multicollinearity"]
    assert "'income_k'" in issue.message


def test_unrelated_features_raise_nothing(train):
    report = correlation_report(
        train, {"age": NUM, "city": CAT}, "default", TaskType.CLASSIFICATION
    )
    assert report.issues == []
    assert all(t.strength < 0.15 for t in report.target)


def test_missing_values_are_skipped_pairwise(train):
    train.loc[::3, "income_k"] = np.nan
    report = correlation_report(train, {"income": NUM, "income_k": NUM})
    assert report.matrix.loc["income", "income_k"] > 0.99


def test_no_target_still_gives_matrix_and_collinearity(train):
    report = correlation_report(train, TYPES)
    assert report.target == []
    assert issue_pairs(report, "multicollinearity")


def test_large_data_is_sampled(train, monkeypatch):
    """monkeypatch swaps a module constant for this one test, then puts it back,
    so we can test the sampling path without building 50,000 rows."""
    monkeypatch.setattr(correlation, "MAX_ROWS", 100)
    report = correlation_report(train, TYPES, "default", TaskType.CLASSIFICATION)
    assert report.n_rows_used == 100


def test_rare_categories_are_lumped(rng):
    """A near-unique text column can't look like a perfect predictor just because
    every row has its own category."""
    df = pd.DataFrame({"code": [f"c{i}" for i in range(N)], "y": rng.integers(0, 2, N)})
    report = correlation_report(df, {"code": CAT}, "y", TaskType.CLASSIFICATION)
    assert report.target[0].strength < 0.15


def test_report_does_not_modify_the_data(train):
    before = train.copy()
    correlation_report(train, TYPES, "default", TaskType.CLASSIFICATION)
    pd.testing.assert_frame_equal(train, before)
