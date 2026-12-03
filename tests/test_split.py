import numpy as np
import pandas as pd
import pytest

from preppipe.split import SplitSettings, TaskType, analyze_target, split_data


@pytest.fixture
def credit_df():
    """1000 rows, ~7% positive class (like Give Me Some Credit).
    Seeded, so every test run sees exactly the same data."""
    rng = np.random.default_rng(0)
    n = 1000
    return pd.DataFrame(
        {
            "age": rng.integers(20, 80, n),
            "income": rng.normal(5000, 1500, n),
            "default": (rng.random(n) < 0.07).astype(int),
        }
    )


@pytest.fixture
def housing_df():
    """Regression target: continuous prices."""
    rng = np.random.default_rng(1)
    n = 500
    return pd.DataFrame({"rooms": rng.integers(1, 8, n), "price": rng.normal(300_000, 50_000, n)})


# ---------- analyze_target ----------


@pytest.mark.parametrize(
    "values, expected",
    [
        pytest.param([0, 1, 1, 0], TaskType.CLASSIFICATION, id="binary-ints"),
        pytest.param([0.0, 1.0, None, 1.0], TaskType.CLASSIFICATION, id="binary-floats-with-nan"),
        pytest.param(["cat", "dog", "cat"], TaskType.CLASSIFICATION, id="strings"),
        pytest.param([True, False, True], TaskType.CLASSIFICATION, id="bool"),
        pytest.param([1, 2, 3, 2, 1], TaskType.CLASSIFICATION, id="few-int-levels"),
        pytest.param([1.5, 2.7, 3.1, 0.2], TaskType.REGRESSION, id="floats"),
        pytest.param(list(range(100)), TaskType.REGRESSION, id="many-int-levels"),
    ],
)
def test_detect_task(values, expected):
    assert analyze_target(pd.Series(values, name="y")).task == expected


def test_imbalance_warning(credit_df):
    info = analyze_target(credit_df["default"])

    assert set(info.class_counts) == {0, 1}
    assert any("imbalanced" in w for w in info.warnings)


def test_balanced_target_has_no_warnings():
    info = analyze_target(pd.Series([0, 1] * 50))
    assert info.warnings == []


def test_missing_target_values_are_reported():
    info = analyze_target(pd.Series([0, 1, None, 1, 0, None]))
    assert any("2 rows have no target" in w for w in info.warnings)


def test_single_valued_target_raises():
    with pytest.raises(ValueError, match="fewer than two"):
        analyze_target(pd.Series([1, 1, 1]))


# ---------- split_data: the properties that prevent leakage ----------


def test_split_sizes(credit_df):
    result = split_data(credit_df, "default")

    assert len(result.train) == 800
    assert len(result.test) == 200


def test_train_and_test_do_not_overlap(credit_df):
    """The core guarantee: no row is in both splits, and none is lost."""
    result = split_data(credit_df, "default")

    assert result.train.index.intersection(result.test.index).empty
    assert len(result.train) + len(result.test) == len(credit_df)


def test_same_seed_gives_same_split(credit_df):
    a = split_data(credit_df, "default", SplitSettings(seed=7))
    b = split_data(credit_df, "default", SplitSettings(seed=7))
    c = split_data(credit_df, "default", SplitSettings(seed=8))

    assert a.test.index.equals(b.test.index)
    assert not a.test.index.equals(c.test.index)


def test_classification_is_stratified_by_default(credit_df):
    result = split_data(credit_df, "default")

    overall = credit_df["default"].mean()
    assert result.stratified
    assert result.train["default"].mean() == pytest.approx(overall, abs=0.005)
    assert result.test["default"].mean() == pytest.approx(overall, abs=0.005)


def test_regression_is_not_stratified(housing_df):
    result = split_data(housing_df, "price")

    assert result.task == TaskType.REGRESSION
    assert not result.stratified


def test_stratify_regression_raises(housing_df):
    with pytest.raises(ValueError, match="classification"):
        split_data(housing_df, "price", SplitSettings(stratify=True))


def test_task_override(credit_df):
    """User says 'treat this as regression': no stratification."""
    result = split_data(credit_df, "default", task=TaskType.REGRESSION)
    assert not result.stratified


def test_no_target_gives_random_split(credit_df):
    result = split_data(credit_df)

    assert result.target is None
    assert result.task is None
    assert not result.stratified
    assert len(result.test) == 200


def test_rows_with_missing_target_are_dropped(credit_df):
    credit_df.loc[:9, "default"] = None  # first 10 rows lose their label

    result = split_data(credit_df, "default")

    assert result.n_dropped_missing_target == 10
    assert result.train["default"].notna().all()
    assert result.test["default"].notna().all()
    assert len(result.train) + len(result.test) == 990


def test_rare_class_gives_clear_error():
    df = pd.DataFrame({"x": range(10), "y": ["a"] * 5 + ["b"] * 4 + ["c"]})
    with pytest.raises(ValueError, match="class 'c' has only 1 row"):
        split_data(df, "y")


def test_unknown_target_raises(credit_df):
    with pytest.raises(KeyError, match="nope"):
        split_data(credit_df, "nope")


@pytest.mark.parametrize("test_size", [0, 1, 1.5, -0.2])
def test_invalid_test_size_raises(credit_df, test_size):
    with pytest.raises(ValueError, match="test_size"):
        split_data(credit_df, "default", SplitSettings(test_size=test_size))


# ---------- time-based split (rule 10) ----------


@pytest.fixture
def dated_df(credit_df):
    """credit_df with one date per row, shuffled so row order says nothing about time."""
    dates = pd.date_range("2024-01-01", periods=len(credit_df), freq="h")
    df = credit_df.assign(when=dates.strftime("%Y-%m-%d %H:%M"))  # dates as text, like a CSV
    return df.sample(frac=1, random_state=0)


def test_time_split_trains_on_the_past_and_tests_on_the_future(dated_df):
    result = split_data(dated_df, "default", SplitSettings(time_column="when"))
    train_times = pd.to_datetime(result.train["when"])
    test_times = pd.to_datetime(result.test["when"])
    assert train_times.max() < result.time_cutoff <= test_times.min()
    assert len(result.test) == 200  # 20% of 1000, every timestamp distinct
    assert not result.stratified  # stratifying would mix past and future


def test_time_split_returns_rows_in_time_order(dated_df):
    """TimeSeriesSplit CV on train_raw relies on this."""
    result = split_data(dated_df, "default", SplitSettings(time_column="when"))
    assert pd.to_datetime(result.train["when"]).is_monotonic_increasing


def test_rows_sharing_a_timestamp_stay_on_one_side():
    """10 days x 10 rows each: a 25% cut would fall inside day 8; that whole day goes to test."""
    days = np.repeat(pd.date_range("2024-01-01", periods=10), 10)
    df = pd.DataFrame({"day": days, "y": np.arange(100) % 2})
    result = split_data(df, "y", SplitSettings(test_size=0.25, time_column="day"))
    assert set(result.train["day"]).isdisjoint(set(result.test["day"]))
    assert len(result.test) == 30


def test_rows_without_a_date_are_dropped_and_counted(dated_df):
    dated_df.iloc[:5, dated_df.columns.get_loc("when")] = None
    dated_df.iloc[5:8, dated_df.columns.get_loc("when")] = "not a date"
    result = split_data(dated_df, "default", SplitSettings(time_column="when"))
    assert result.n_dropped_missing_time == 8
    assert len(result.train) + len(result.test) == 992


def test_time_split_with_duplicate_index_labels_keeps_every_row(dated_df):
    dated_df.index = [0] * len(dated_df)  # e.g. after a careless concat
    result = split_data(dated_df, "default", SplitSettings(time_column="when"))
    assert len(result.train) + len(result.test) == len(dated_df)


@pytest.mark.parametrize(
    "settings, error, message",
    [
        pytest.param(
            SplitSettings(time_column="when", stratify=True),
            ValueError,
            "can't be stratified",
            id="stratify",
        ),  # fmt: skip
        pytest.param(SplitSettings(time_column="nope"), KeyError, "not found", id="unknown"),
    ],
)
def test_time_split_errors(dated_df, settings, error, message):
    with pytest.raises(error, match=message):
        split_data(dated_df, "default", settings)


def test_too_few_distinct_dates_raises():
    df = pd.DataFrame({"day": ["2024-01-01"] * 9 + ["2024-01-02"], "y": [0, 1] * 5})
    with pytest.raises(ValueError, match="too few distinct dates"):
        split_data(df, "y", SplitSettings(test_size=0.5, time_column="day"))


# ---------- missing codes in the target ----------


@pytest.fixture
def coded_target_df():
    """UCI Air Quality style: the regression target uses -200 for 'not measured'."""
    rng = np.random.default_rng(0)
    y = rng.uniform(0.1, 12, 1000).round(1)
    y[::5] = -200
    return pd.DataFrame({"x": rng.normal(0, 1, 1000), "co": y})


def test_target_missing_codes_are_detected_and_warned(coded_target_df):
    info = analyze_target(coded_target_df["co"])
    assert info.missing_codes == [-200]
    assert any("-200" in w and "dropped" in w for w in info.warnings)
    assert info.task == TaskType.REGRESSION


def test_rows_with_a_coded_target_are_dropped_from_both_splits(coded_target_df):
    settings = SplitSettings(target_missing_codes=[-200])
    result = split_data(coded_target_df, "co", settings)
    assert result.n_dropped_missing_target == 200
    assert (result.train["co"] > 0).all() and (result.test["co"] > 0).all()


def test_text_codes_in_a_class_target():
    y = pd.Series(["yes", "no", "?"] * 100)
    info = analyze_target(y)
    assert info.missing_codes == ["?"]
    assert set(info.class_counts) == {"yes", "no"}  # "?" isn't a class
