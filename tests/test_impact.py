import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import TimeSeriesSplit

import preppipe.impact as impact
from preppipe.impact import impact_check, raw_preprocessing
from preppipe.profile import profile_dataset
from preppipe.recipe import ColumnStep, Recipe, default_recipe, refine_with_profile
from preppipe.schema import ColumnType, infer_schema, suggest_exclusions
from preppipe.split import SplitSettings, split_data
from preppipe.synthetic import make_synthetic

NUM, CAT = ColumnType.NUMERIC, ColumnType.CATEGORICAL


def app_flow(df, target, settings=None):
    """The app's defaults: inferred types, exclusions, split, profile-refined recipe."""
    schema = infer_schema(df)
    schema = {k: v for k, v in schema.items() if k not in suggest_exclusions(schema)}
    split = split_data(df, target, settings)
    profile = profile_dataset(split.train, schema, target)
    recipe = refine_with_profile(
        default_recipe(schema, target, split.task, split.settings), profile
    )
    return recipe, split


@pytest.fixture(scope="module")
def synthetic_result():
    recipe, split = app_flow(make_synthetic(), "default")
    return impact_check(recipe, split.train)


def test_result_has_one_score_per_fold(synthetic_result):
    r = synthetic_result
    assert (r.metric, r.metric_name, r.model) == ("roc_auc_ovr", "ROC-AUC", "LogisticRegression")
    assert len(r.raw_scores) == len(r.clean_scores) == impact.N_FOLDS
    assert r.gain == pytest.approx(r.clean - r.raw)


def test_cleaning_helps_on_the_sample_with_known_problems(synthetic_result):
    """98 as 'late payments' looks like a huge lateness to the raw model; marking it
    missing removes that false signal. A known answer, so the direction is testable."""
    assert synthetic_result.gain > 0


def test_regression_uses_r2_and_ridge():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=300), "noise": rng.normal(size=300)})
    df["y"] = 3 * df["x"] + rng.normal(size=300)
    recipe, split = app_flow(df, "y")
    r = impact_check(recipe, split.train)
    assert (r.metric_name, r.model, r.cv) == ("R²", "Ridge", "KFold")
    assert r.clean > 0.8


def test_time_split_recipe_validates_on_later_folds(monkeypatch):
    """Data split by time is cross-validated by time too, like cv_example.py."""
    seen = []
    monkeypatch.setattr(impact, "cross_val_score", lambda *a, cv, **k: seen.append(cv) or [0.5])
    recipe, split = app_flow(make_synthetic(), "default", SplitSettings(time_column="signup_date"))
    r = impact_check(recipe, split.train)
    assert isinstance(seen[0], TimeSeriesSplit) and r.cv == "TimeSeriesSplit"


def test_sampling_keeps_row_order(monkeypatch):
    """A random subset, but in the original order, so time-ordered data stays ordered."""
    monkeypatch.setattr(impact, "MAX_ROWS", 50)
    df = pd.DataFrame({"x": range(200)}, index=np.arange(200)[::-1])  # labels descending
    sample = impact._sample(df, seed=0)
    assert len(sample) == 50
    assert sample["x"].is_monotonic_increasing


def test_raw_baseline_runs_on_messy_values():
    """Text in a number column and mixed int/text categories must not crash the baseline."""
    recipe = Recipe(
        columns={"n": ColumnStep(NUM, impute="median"), "c": ColumnStep(CAT, encode="onehot")}
    )
    X = pd.DataFrame({"n": [1, "?", 3, None], "c": [1, "a", None, 1]})
    out = raw_preprocessing(recipe).fit_transform(X)
    assert out.shape[0] == 4
    assert not np.isnan(out.toarray() if hasattr(out, "toarray") else out).any()


def test_needs_a_target():
    recipe = Recipe(columns={"x": ColumnStep(NUM, impute="median")})
    with pytest.raises(ValueError, match="needs a target"):
        impact_check(recipe, pd.DataFrame({"x": range(50)}))


def test_test_set_is_not_an_input():
    """Rule 2: the check only ever sees the training split. Its signature enforces it."""
    import inspect

    assert list(inspect.signature(impact_check).parameters) == ["recipe", "train", "seed"]
