"""End-to-end checks on the real demo datasets (CLAUDE.md), with the problems each is
known to have. Data files are never committed, so each test is skipped when its file
isn't in data/. These run the same steps as the app, without the UI.

Fast run without them:  uv run pytest -m "not real_data"
"""

from dataclasses import dataclass
from pathlib import Path

import pytest

from preppipe.compiler import apply_stateless_fixes
from preppipe.correlation import correlation_report
from preppipe.export import build_exports
from preppipe.impact import impact_check
from preppipe.io import load_csv
from preppipe.profile import profile_dataset
from preppipe.recipe import default_recipe, refine_with_profile
from preppipe.schema import ColumnType, infer_schema, suggest_exclusions
from preppipe.split import SplitSettings, analyze_target, split_data

DATA = Path(__file__).parents[1] / "data"
pytestmark = pytest.mark.real_data  # applies to every test in this file


@dataclass
class Run:
    loaded: object
    schema: dict
    split: object
    profile: object
    recipe: object
    exports: object


def run_flow(path: Path, target: str, time_column: str | None = None) -> Run:
    """The app's flow: load -> types -> exclusions -> split -> profile -> recipe -> export."""
    if not path.exists():
        pytest.skip(f"{path.relative_to(DATA.parent)} not downloaded")
    loaded = load_csv(path)
    df = loaded.df
    schema = infer_schema(df)
    excluded = {k for k in suggest_exclusions(schema) if k != target}
    schema = {k: v for k, v in schema.items() if k not in excluded}
    info = analyze_target(df[target])
    settings = SplitSettings(
        time_column=time_column, target_missing_codes=info.missing_codes or None
    )
    split = split_data(df, target, settings, info.task)
    profile = profile_dataset(split.train, schema, target)
    recipe = refine_with_profile(default_recipe(schema, target, info.task, settings), profile)
    exports = build_exports(recipe, split.train, split.test)
    return Run(loaded, schema, split, profile, recipe, exports)


def codes(run: Run, column: str) -> set:
    return set(run.recipe.columns[column].missing_codes or [])


def assert_clean_export(run: Run):
    """Rule 6 (one output row per input row) and every gap filled."""
    assert len(run.exports.test_clean) == len(run.split.test)
    assert run.exports.test_clean.notna().all().all()


@pytest.fixture(scope="module")  # run each flow once, share it between that dataset's tests
def credit():
    return run_flow(DATA / "Credit" / "cs-training.csv", "SeriousDlqin2yrs")


@pytest.fixture(scope="module")
def air():
    return run_flow(DATA / "Air_Quality" / "AirQualityUCI.csv", "CO(GT)", time_column="Date")


@pytest.fixture(scope="module")
def diabetes():
    return run_flow(DATA / "Diabetes" / "diabetic_data.csv", "readmitted")


# ---------- Give Me Some Credit ----------


def test_credit_finds_its_known_problems(credit):
    assert "Unnamed: 0" not in credit.schema  # saved index column excluded
    for column in ("NumberOfTime30-59DaysPastDueNotWorse", "NumberOfTimes90DaysLate",
                   "NumberOfTime60-89DaysPastDueNotWorse"):  # fmt: skip
        assert codes(credit, column) == {96, 98}
    assert codes(credit, "age") == {0}
    assert credit.split.stratified
    assert_clean_export(credit)


def test_credit_cleaning_improves_the_baseline(credit):
    """Marking 96/98 and capping DebtRatio: ROC-AUC about 0.69 -> 0.80 (a slide number)."""
    result = impact_check(credit.recipe, credit.split.train)
    assert result.gain > 0.05


# ---------- UCI Air Quality ----------


def test_air_quality_loads_its_european_csv(air):
    assert (air.loaded.delimiter, air.loaded.decimal) == (";", ",")
    assert air.loaded.n_empty_rows > 0  # ";;;;" padding at the end


def test_air_quality_marks_minus_200_everywhere(air):
    numeric = [n for n, s in air.recipe.columns.items() if s.type == ColumnType.NUMERIC]
    missing_200 = [n for n in numeric if codes(air, n) != {-200}]
    assert missing_200 == []


def test_air_quality_drops_unlabeled_rows_and_splits_by_time(air):
    assert air.split.n_dropped_missing_target > 1000  # -200 in the target too
    assert air.recipe.columns["Date"].dayfirst  # 10/03/2004 is 10 March
    assert air.split.train["Date"].str[-4:].min() == "2004"
    assert str(air.split.time_cutoff.date()) < "2005-04-05"  # inside the real range
    assert_clean_export(air)


def test_air_quality_flags_the_derived_benzene_column(air):
    """C6H6(GT) is computed from sensor PT08.S2(NMHC) - a near-perfect duplicate."""
    fixed = apply_stateless_fixes(air.recipe, air.split.train)
    types = {n: s.type for n, s in air.recipe.columns.items()}
    report = correlation_report(fixed, types)
    assert report.matrix.loc["C6H6(GT)", "PT08.S2(NMHC)"] > 0.99


# ---------- UCI Diabetes 130-US Hospitals ----------


def test_diabetes_types(diabetes):
    for column in ("diag_1", "admission_type_id", "discharge_disposition_id"):
        assert diabetes.schema[column].type == ColumnType.CATEGORICAL
    assert "encounter_id" not in diabetes.schema and "patient_nbr" not in diabetes.schema


def test_diabetes_missing_values(diabetes):
    assert codes(diabetes, "race") == {"?"}
    assert "weight" in diabetes.recipe.drop  # 97% "?"
    assert diabetes.recipe.columns["medical_specialty"].fill_value == "(missing)"
    assert_clean_export(diabetes)
