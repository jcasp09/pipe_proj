"""The sample dataset must actually contain the problems it claims to have,
otherwise the demo (and detection-accuracy checks) would be misleading."""

from preppipe.profile import profile_dataset
from preppipe.schema import ColumnType, infer_schema, suggest_exclusions
from preppipe.synthetic import INJECTED, make_synthetic


def test_same_seed_same_data():
    assert make_synthetic(seed=3).equals(make_synthetic(seed=3))


def test_columns_match_the_documented_problems():
    assert list(make_synthetic()) == list(INJECTED)


def test_injected_problems_are_detected():
    df = make_synthetic()
    schema = infer_schema(df)
    assert set(suggest_exclusions(schema)) == {"customer_id", "branch"}
    assert schema["signup_date"].type == ColumnType.DATETIME

    profile = profile_dataset(df, schema, target="default")
    assert [s.value for s in profile.columns["late_30_59_days"].sentinels] == [98]
    assert [s.value for s in profile.columns["region"].sentinels] == ["?"]
    assert 0.10 < profile.columns["monthly_income"].missing_frac < 0.20


def test_target_is_imbalanced_but_learnable():
    df = make_synthetic()
    assert 0.05 < df["default"].mean() < 0.2
    # more lateness -> more defaults, so the impact check later has signal to find
    by_late = df[df["late_30_59_days"] < 90].groupby(df["late_30_59_days"] > 0)["default"].mean()
    assert by_late[True] > by_late[False]
