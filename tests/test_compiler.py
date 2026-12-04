import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.utils.validation import check_is_fitted

from preppipe.compiler import (
    TOP_CATEGORIES,
    apply_stateless_fixes,
    compile_recipe,
    count_marked_missing,
)
from preppipe.profile import profile_dataset
from preppipe.recipe import (
    Clip,
    ColumnStep,
    Recipe,
    ValidRange,
    default_recipe,
    refine_with_profile,
)
from preppipe.schema import ColumnType, infer_schema
from preppipe.split import SplitSettings, TaskType, split_data
from preppipe.synthetic import make_synthetic

NUM, CAT = ColumnType.NUMERIC, ColumnType.CATEGORICAL


@pytest.fixture
def recipe():
    return Recipe(
        columns={
            "age": ColumnStep(NUM, impute="median", scale="standard"),
            "income": ColumnStep(NUM, impute="median", clip=Clip(upper_percentile=90)),
            "city": ColumnStep(CAT, impute="constant", fill_value="missing", encode="onehot"),
        },
        target="default",
        task=TaskType.CLASSIFICATION,
        drop={"id": "ID-like"},
    )


@pytest.fixture
def train():
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "age": [20.0, 30.0, np.nan, 40.0, 50.0, 60.0],
            "income": [1000.0, 2000.0, 3000.0, np.nan, 4000.0, 100000.0],
            "city": ["NY", "LA", np.nan, "NY", "LA", "NY"],
            "default": [0, 1, 0, 1, 0, 1],
        }
    )


@pytest.fixture
def fitted(recipe, train):
    return compile_recipe(recipe).fit(train)


def test_compiled_pipeline_is_unfitted(recipe):
    with pytest.raises(NotFittedError):
        check_is_fitted(compile_recipe(recipe))


def test_output_columns_and_one_row_per_input_row(fitted, train):
    out = fitted.transform(train)
    assert isinstance(out, pd.DataFrame)
    assert list(out.columns) == ["age", "income", "city_LA", "city_NY", "city_missing"]
    assert len(out) == len(train)  # rule 6
    assert not out.isna().any().any()


def test_target_dropped_and_extra_columns_never_reach_output(fitted, train):
    out = fitted.transform(train.assign(surprise="x"))
    assert not {"id", "default", "surprise"} & set(out.columns)


def test_learned_values_come_from_training_split_only(fitted):
    """The core leakage guarantee: test rows are filled/capped with *training* statistics."""
    test = pd.DataFrame(
        {"age": [np.nan], "income": [np.nan], "city": ["NY"]}  # no target needed at transform
    )
    out = fitted.transform(test)
    imputer = fitted.named_steps["prepare"].named_transformers_["numeric_0"].named_steps["impute"]
    assert imputer.statistics_[0] == 40.0  # median of the training ages, not of the test row
    # income: capped at the training 90th percentile *before* imputing, then median-filled
    assert out.loc[0, "income"] == 3000.0


def test_outliers_are_capped_not_dropped(fitted):
    test = pd.DataFrame({"age": [30.0], "income": [1e9], "city": ["LA"]})
    out = fitted.transform(test)
    assert len(out) == 1
    assert out.loc[0, "income"] < 100000.0


def test_unseen_category_becomes_all_zeros(fitted):
    out = fitted.transform(pd.DataFrame({"age": [30.0], "income": [1.0], "city": ["Paris"]}))
    assert out.filter(like="city_").sum(axis=1).iloc[0] == 0


def test_missing_input_column_raises(fitted):
    with pytest.raises(ValueError, match="income"):
        fitted.transform(pd.DataFrame({"age": [30.0], "city": ["LA"]}))


def test_columns_with_the_same_step_share_one_block():
    recipe = Recipe(
        columns={
            "a": ColumnStep(NUM, impute="median"),
            "b": ColumnStep(NUM, impute="mean"),
            "c": ColumnStep(NUM, impute="median"),
        }
    )
    blocks = compile_recipe(recipe).named_steps["prepare"].transformers
    assert [(name, cols) for name, _, cols in blocks] == [
        ("numeric_0", ["a", "c"]),
        ("numeric_1", ["b"]),
    ]


@pytest.mark.parametrize("scale", ["standard", "minmax", "robust", None])
@pytest.mark.parametrize("encode", ["onehot", "onehot_top", "ordinal", None])
def test_every_option_compiles_and_runs(scale, encode, train):
    recipe = Recipe(
        columns={
            "age": ColumnStep(NUM, impute="mean", scale=scale),
            "city": ColumnStep(CAT, impute="most_frequent", encode=encode),
        }
    )
    out = compile_recipe(recipe).fit_transform(train)
    assert len(out) == len(train)


def test_onehot_top_keeps_frequent_categories_and_lumps_the_rest():
    # 50 codes with different counts: c0 is the most frequent (100 rows), c49 the rarest
    codes = [f"c{i}" for i in range(50) for _ in range(100 - 2 * i)]
    train = pd.DataFrame({"code": codes})
    recipe = Recipe(columns={"code": ColumnStep(CAT, impute="most_frequent", encode="onehot_top")})
    pipeline = compile_recipe(recipe).fit(train)

    out = pipeline.transform(pd.DataFrame({"code": ["c0", "c45", "never_seen"]}))
    assert out.shape[1] == TOP_CATEGORIES + 1  # top 20 + one shared "infrequent" column
    assert "code_c45" not in out.columns  # no column for a rare code
    other = [c for c in out.columns if "infrequent" in c]
    assert out[other[0]].tolist() == [0, 1, 1]  # a rare and an unseen code share it
    assert out.sum(axis=1).tolist() == [1, 1, 1]  # still exactly one 1 per row


def test_step_with_nothing_to_do_passes_column_through(train):
    out = compile_recipe(Recipe(columns={"city": ColumnStep(CAT)})).fit_transform(train)
    assert out["city"].tolist() == train["city"].tolist()


def test_unfitted_pipeline_works_in_cross_validation(recipe, train):
    """Rule 5: the unfitted export is cloned and refit inside each fold."""
    big = pd.concat([train] * 5, ignore_index=True)
    model = make_pipeline(compile_recipe(recipe), LogisticRegression(max_iter=1000))
    scores = cross_val_score(model, big, big["default"], cv=StratifiedKFold(3))
    assert len(scores) == 3


def test_recipe_from_json_compiles_to_the_same_pipeline(recipe, train):
    again = Recipe.from_json(recipe.to_json())
    a = compile_recipe(recipe).fit_transform(train)
    b = compile_recipe(again).fit_transform(train)
    pd.testing.assert_frame_equal(a, b)


def test_fitted_pipeline_survives_joblib_round_trip(fitted, train, tmp_path):
    path = tmp_path / "fitted.joblib"
    joblib.dump(fitted, path)
    pd.testing.assert_frame_equal(joblib.load(path).transform(train), fitted.transform(train))


# ---------- stateless fixes (missing codes, valid ranges) ----------


def test_codes_are_marked_before_anything_learns_from_them():
    """If the 98s reached the imputer, its mean would be pulled far above 2."""
    train = pd.DataFrame({"late": [1.0, 2.0, 3.0, 98.0, 98.0]})
    recipe = Recipe({"late": ColumnStep(NUM, impute="mean", missing_codes=[98])})
    pipeline = compile_recipe(recipe).fit(train)

    column_steps = pipeline.named_steps["prepare"].named_transformers_["numeric_0"]
    assert [name for name, _ in column_steps.steps] == ["mark_missing", "impute"]
    assert column_steps.named_steps["impute"].statistics_[0] == 2.0
    assert pipeline.transform(train)["late"].tolist() == [1, 2, 3, 2, 2]  # one row per row


def test_out_of_range_values_become_missing_then_imputed():
    train = pd.DataFrame({"age": [0.0, 20.0, 30.0, 40.0, 150.0]})
    step = ColumnStep(NUM, impute="median", valid_range=ValidRange(1, 120))
    out = compile_recipe(Recipe({"age": step})).fit_transform(train)
    assert out["age"].tolist() == [30, 20, 30, 40, 30]  # median of 20, 30, 40


def test_apply_stateless_fixes_marks_codes_and_leaves_the_rest():
    df = pd.DataFrame({"late": [1, 98, 2], "city": ["?", "NY", "LA"], "x": [5, 6, 7]})
    recipe = Recipe(
        {
            "late": ColumnStep(NUM, impute="median", missing_codes=[98]),
            "city": ColumnStep(CAT, missing_codes=["?"]),
            "x": ColumnStep(NUM, scale="standard"),  # no fix: must come back untouched
        }
    )
    fixed = apply_stateless_fixes(recipe, df)
    assert fixed["late"].isna().tolist() == [False, True, False]
    assert fixed["city"].isna().tolist() == [True, False, False]
    assert fixed["x"].tolist() == [5, 6, 7]  # not scaled: only the stateless step runs
    assert df["late"].tolist() == [1, 98, 2]  # input unchanged


def test_count_marked_missing():
    df = pd.DataFrame({"age": [0.0, 25.0, np.nan], "city": ["?", "NY", "LA"], "x": [1, 2, 3]})
    recipe = Recipe(
        {
            "age": ColumnStep(NUM, valid_range=ValidRange(min=1)),
            "city": ColumnStep(CAT, missing_codes=["?"]),
            "x": ColumnStep(NUM, impute="median"),
        }
    )
    # The NaN that was already missing doesn't count; "x" has no fixes at all.
    assert count_marked_missing(recipe, df) == {"age": 1, "city": 1}


def test_sample_dataset_problems_are_gone_after_the_fitted_pipeline():
    """End to end: profile -> default recipe -> fit on train -> transform test."""
    df = make_synthetic()
    task = TaskType.CLASSIFICATION
    split = split_data(df, "default", SplitSettings(seed=0), task)
    schema = infer_schema(split.train)
    profile = profile_dataset(split.train, schema, "default")
    recipe = refine_with_profile(default_recipe(schema, "default", task), profile)
    for name in ("age", "late_30_59_days"):
        recipe.columns[name].scale = None  # keep the original units to check them

    pipeline = compile_recipe(recipe).fit(split.train)
    out = pipeline.transform(split.test)

    assert len(out) == len(split.test)
    assert out["age"].min() >= 21  # no age 0
    assert out["late_30_59_days"].max() < 98  # no 98 code
    assert "region_?" not in out.columns  # "?" is not its own category
    assert out.notna().all().all()  # every marked value was imputed


# ---------- datetime columns ----------


def test_date_column_becomes_imputed_numeric_parts():
    train = pd.DataFrame({"signup": ["2024-03-04", None, "2024-03-06", "?"]})
    step = ColumnStep(
        ColumnType.DATETIME, date_parts=["year", "dayofweek"], impute="median", missing_codes=["?"]
    )
    pipeline = compile_recipe(Recipe({"signup": step})).fit(train)
    out = pipeline.transform(train)
    assert list(out.columns) == ["signup_year", "signup_dayofweek"]
    assert out["signup_year"].tolist() == [2024] * 4
    assert out["signup_dayofweek"].tolist() == [0, 1, 2, 1]  # Mon, median, Wed, median
    column_steps = pipeline.named_steps["prepare"].named_transformers_["datetime_0"]
    assert [name for name, _ in column_steps.steps] == ["mark_missing", "date_parts", "impute"]


def test_sample_date_column_is_prepared_end_to_end():
    df = make_synthetic()
    schema = infer_schema(df)
    recipe = refine_with_profile(
        default_recipe(schema, "default", TaskType.CLASSIFICATION),
        profile_dataset(df, schema, "default"),
    )
    out = compile_recipe(recipe).fit_transform(df)
    assert {"signup_date_year", "signup_date_month", "signup_date_dayofweek"} <= set(out.columns)
    assert "signup_date_hour" not in out.columns  # the sample's dates have no times
    assert out.notna().all().all()
