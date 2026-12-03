import numpy as np
import pandas as pd
import pytest

from preppipe.profile import (
    Severity,
    find_isolated_zero,
    find_numeric_sentinels,
    find_text_sentinels,
    profile_column,
    profile_dataset,
)
from preppipe.schema import ColumnType, infer_schema

NUM, CAT = ColumnType.NUMERIC, ColumnType.CATEGORICAL


@pytest.fixture
def train():
    """A small training split with one known problem per column."""
    rng = np.random.default_rng(0)
    n = 1000
    return pd.DataFrame(
        {
            # Give Me Some Credit style: counts 0-3, with 98 as a code
            "late": np.where(np.arange(n) % 50 == 0, 98, rng.poisson(0.3, n)),
            # UCI Air Quality style: -200 means missing
            "co": np.where(np.arange(n) % 10 == 0, -200, rng.normal(2, 1, n)),
            "income": np.where(np.arange(n) % 5 == 0, np.nan, rng.lognormal(8, 1, n)),
            # UCI Diabetes style: "?" means missing
            "race": rng.choice(["A", "B", "?"], n, p=[0.6, 0.37, 0.03]),
            "age": rng.integers(20, 90, n),
            "flag": ["yes"] * n,
            "default": rng.integers(0, 2, n),
        }
    )


@pytest.fixture
def profile(train):
    return profile_dataset(train, infer_schema(train), target="default")


def issues_for(profile, column):
    return {issue.kind for issue in profile.issues if issue.column == column}


# ---------- statistics ----------


def test_numeric_stats():
    p = profile_column(pd.Series(np.arange(101, dtype=float), name="x"), NUM)
    assert p.numeric.min == 0 and p.numeric.max == 100
    assert p.numeric.percentiles == {1: 1, 5: 5, 25: 25, 50: 50, 75: 75, 95: 95, 99: 99}
    assert p.numeric.skew == pytest.approx(0)
    assert p.numeric.n_outliers == 0


def test_missing_counts():
    p = profile_column(pd.Series([1.0, np.nan, 3.0, np.nan], name="x"), NUM)
    assert p.n_missing == 2 and p.missing_frac == 0.5


def test_categorical_stats():
    s = pd.Series(["a"] * 150 + ["b"] * 49 + ["c"], name="x")
    p = profile_column(s, CAT)
    assert p.categorical.top_values == {"a": 150, "b": 49, "c": 1}
    assert p.categorical.n_rare == 1  # "c" is 0.5% of rows


def test_target_and_unsupported_types_are_not_profiled(profile):
    assert "default" not in profile.columns
    assert set(profile.columns) == {"late", "co", "income", "race", "age", "flag"}


# ---------- sentinel detection ----------


@pytest.mark.parametrize(
    "column, code",
    [("late", 98), ("co", -200), ("race", "?")],
)
def test_detects_known_dataset_sentinels(profile, column, code):
    assert [s.value for s in profile.columns[column].sentinels] == [code]


def test_stats_exclude_sentinel_codes(profile):
    co = profile.columns["co"].numeric
    assert co.min > -200  # the -200s are left out of the stats...
    assert co.n_outliers < 10  # ...so they don't show up as 100 "outliers"


def test_impossible_zero_is_detected_even_inside_the_fences():
    """Give Me Some Credit has age 0. Ages 21-85 spread wide, so 0 is inside the IQR
    fences and the fence check misses it; the gap to the next value gives it away."""
    ages = pd.Series([0.0] * 3 + list(np.linspace(21, 85, 500)), name="age")
    assert find_numeric_sentinels(ages) == []
    p = profile_column(ages, NUM)
    assert [(s.value, s.count) for s in p.sentinels] == [(0, 3)]
    assert p.numeric.min >= 21  # and the 0s are left out of the stats


@pytest.mark.parametrize(
    "values",
    [
        pytest.param([0.0] * 300 + [1.0, 2.0, 3.0] * 100, id="zeros-are-common"),
        pytest.param([0.0] * 3 + list(np.linspace(0.1, 100, 500)), id="values-near-zero"),
        pytest.param([0.0] * 3 + [-5.0] + list(np.linspace(20, 80, 500)), id="has-negatives"),
        pytest.param([0.0] + [30.0] * 10, id="too-few-values"),
    ],
)
def test_genuine_zeros_are_not_flagged(values):
    assert find_isolated_zero(pd.Series(values)) == []


def test_single_extreme_value_is_an_outlier_not_a_sentinel():
    values = pd.Series([*range(100), 10_000], dtype=float)
    assert find_numeric_sentinels(values) == []


def test_repeated_value_inside_the_data_is_not_a_sentinel():
    values = pd.Series([*range(100)] * 2 + [50] * 100, dtype=float)
    assert find_numeric_sentinels(values) == []


def test_many_copies_of_a_code_cannot_hide_it():
    """Even when 40% of values are -999, the fences come from the other 60%."""
    values = pd.Series([-999.0] * 40 + list(range(60)), dtype=float)
    assert [s.value for s in find_numeric_sentinels(values)] == [-999]


def gmsc_late_counts(n_96=2):
    """Shaped like Give Me Some Credit's past-due counts: >75% zeros, a long thin tail,
    98 as a frequent code and 96 as a rare one."""
    counts = {0: 10500, 1: 1300, 2: 380, 3: 140, 4: 60, 5: 25, 7: 5, 9: 2, 13: 1, 96: n_96, 98: 21}
    return pd.Series([v for v, k in counts.items() for _ in range(k)], dtype=float)


def test_codes_in_a_mostly_zero_count_column():
    """Q1 = Q3 = 0 here, so an IQR fence can't work; the 1-99 percentile range does."""
    found = find_numeric_sentinels(gmsc_late_counts())
    assert [s.value for s in found] == [98, 96]


def test_a_rare_code_is_only_found_next_to_a_frequent_one():
    """96 alone (2 copies) is too rare to call a code; next to 98 it's family."""
    values = gmsc_late_counts()
    assert find_numeric_sentinels(values[values != 98]) == []


def test_real_tail_values_are_not_family_codes():
    """13 is far out too, but closer to the real values than to 98."""
    assert 13 not in {s.value for s in find_numeric_sentinels(gmsc_late_counts())}


def test_mostly_zero_column_reports_no_iqr_outliers():
    values = gmsc_late_counts()
    p = profile_column(values[values < 90], NUM)
    assert p.numeric.n_outliers == 0  # not "every non-zero value is an outlier"


def test_text_sentinels_ignore_case_and_spaces():
    s = pd.Series(["NY", "unknown", " ? ", "Unknown/Invalid", "LA"])
    assert {x.value for x in find_text_sentinels(s)} == {"unknown", " ? ", "Unknown/Invalid"}


def test_text_inside_a_numeric_column_is_reported():
    s = pd.Series(["1.5", "2.0", "?", "3.1", "?"], name="x")
    p = profile_column(s, NUM)
    assert p.n_non_numeric == 2
    assert [(x.value, x.count) for x in p.sentinels] == [("?", 2)]
    assert p.numeric.max == 3.1


# ---------- issue list ----------


def test_expected_issues_per_column(profile):
    assert "sentinel" in issues_for(profile, "late")
    assert "missing" in issues_for(profile, "income")
    assert "skewed" in issues_for(profile, "income")
    assert issues_for(profile, "flag") == {"constant"}
    assert issues_for(profile, "age") == set()  # a clean column raises nothing


def test_issues_are_ranked_most_severe_first(profile):
    severities = [issue.severity for issue in profile.issues]
    assert severities == sorted(severities, reverse=True)
    assert profile.issues[0].severity == Severity.HIGH


@pytest.mark.parametrize(
    "missing_frac, severity",
    [(0.5, Severity.HIGH), (0.1, Severity.MEDIUM), (0.01, Severity.LOW)],
)
def test_missing_severity_thresholds(missing_frac, severity):
    n = 1000
    n_missing = int(n * missing_frac)
    s = pd.Series([np.nan] * n_missing + list(range(n - n_missing)), dtype=float, name="x")
    df = s.to_frame()
    profile = profile_dataset(df, infer_schema(df))
    [issue] = [i for i in profile.issues if i.kind == "missing"]
    assert issue.severity == severity


def test_high_cardinality_categorical():
    df = pd.DataFrame({"zip": [f"z{i % 80}" for i in range(800)]})
    profile = profile_dataset(df, {"zip": infer_schema(df)["zip"]})
    assert "high_cardinality" in issues_for(profile, "zip")


def test_profile_does_not_modify_the_data(train):
    before = train.copy()
    profile_dataset(train, infer_schema(train), target="default")
    pd.testing.assert_frame_equal(train, before)


# ---------- date columns ----------


def test_date_column_stats():
    s = pd.Series(["2024-01-05", "2024-03-01 08:30", None, "2023-12-31"], name="d")
    p = profile_column(s, ColumnType.DATETIME)
    assert p.datetime.min == pd.Timestamp("2023-12-31")
    assert p.datetime.max == pd.Timestamp("2024-03-01 08:30")
    assert p.datetime.has_time  # one value has a time of day
    assert p.n_missing == 1


def test_dates_without_times():
    s = pd.Series(pd.date_range("2024-01-01", periods=5, freq="D"), name="d")
    assert not profile_column(s, ColumnType.DATETIME).datetime.has_time


def test_text_in_a_date_column_is_reported_as_a_missing_code():
    s = pd.Series(["2024-01-01", "?", "2024-01-02", "?"], name="d")
    p = profile_column(s, ColumnType.DATETIME)
    assert [(x.value, x.count) for x in p.sentinels] == [("?", 2)]
    assert "sentinel" in {
        i.kind for i in profile_dataset(s.to_frame(), infer_schema(s.to_frame())).issues
    }


def test_negative_code_in_a_never_negative_column():
    """UCI Air Quality: -200 sits inside 3x IQR of widely spread concentrations (2-1500),
    but it's the only negative value, and it repeats."""
    rng = np.random.default_rng(0)
    values = pd.Series([*rng.uniform(2, 1500, 1000), *[-200.0] * 50])
    assert [s.value for s in find_numeric_sentinels(values)] == [-200]


def test_negative_values_in_a_signed_column_are_not_codes():
    """Temperatures go below zero; -5 repeated is just a cold day."""
    rng = np.random.default_rng(0)
    values = pd.Series([*rng.uniform(-10, 35, 1000).round(), *[-5.0] * 50])
    assert find_numeric_sentinels(values) == []


def test_mostly_coded_column_is_reported_as_mostly_missing():
    s = pd.Series([-200.0] * 90 + list(range(1, 11)), name="nmhc")
    p = profile_column(s, NUM)
    assert p.missing_frac == 0 and p.missing_frac_after_codes == 0.9
    issues = profile_dataset(s.to_frame(), infer_schema(s.to_frame())).issues
    assert any(i.kind == "missing" and "90% missing once" in i.message for i in issues)


def test_day_first_dates_are_profiled_with_the_right_range():
    s = pd.Series(["10/03/2004", "31/03/2004", "04/04/2005"], name="Date")
    p = profile_column(s, ColumnType.DATETIME)
    assert p.datetime.dayfirst
    assert p.datetime.min == pd.Timestamp("2004-03-10")
    assert p.datetime.max == pd.Timestamp("2005-04-04")
