import io
import runpy
import zipfile

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from preppipe.export import build_exports, cv_snippet, export_files, write_exports, zip_exports
from preppipe.recipe import Clip, ColumnStep, Recipe
from preppipe.schema import ColumnType
from preppipe.split import SplitSettings, TaskType, split_data

NUM, CAT = ColumnType.NUMERIC, ColumnType.CATEGORICAL


def make_df(n=200, seed=0):
    rng = np.random.default_rng(seed)
    age = rng.integers(20, 80, n).astype(float)
    age[::10] = np.nan
    return pd.DataFrame(
        {
            "age": age,
            "income": rng.lognormal(8, 1, n),
            "city": rng.choice(["NY", "LA", "SF"], n),
            "default": rng.integers(0, 2, n),
        }
    )


def make_recipe(target="default", task=TaskType.CLASSIFICATION):
    return Recipe(
        columns={
            "age": ColumnStep(NUM, impute="median", scale="standard"),
            "income": ColumnStep(NUM, impute="median", clip=Clip(upper_percentile=99)),
            "city": ColumnStep(CAT, impute="most_frequent", encode="onehot"),
        },
        target=target,
        task=task,
        split=SplitSettings(seed=7),
    )


@pytest.fixture
def split():
    return split_data(make_df(), target="default", settings=SplitSettings(seed=7))


@pytest.fixture
def exports(split):
    return build_exports(make_recipe(), split.train, split.test)


# ---------- build_exports ----------


def test_unfitted_stays_unfitted_and_fitted_is_fitted(exports):
    with pytest.raises(NotFittedError):
        check_is_fitted(exports.unfitted)
    check_is_fitted(exports.fitted)


def test_fitted_on_training_split_only(exports, split):
    """The imputed age must be the *training* median, whatever the test set holds."""
    imputer = exports.fitted.named_steps["prepare"].named_transformers_["numeric_0"]["impute"]
    assert imputer.statistics_[0] == split.train["age"].median()


def test_clean_splits_keep_rows_and_target(exports, split):
    for clean, raw in ((exports.train_clean, split.train), (exports.test_clean, split.test)):
        assert len(clean) == len(raw)  # rule 6
        assert clean["default"].tolist() == raw["default"].tolist()  # rows line up
        assert not clean.isna().any().any()
    assert list(exports.train_clean.columns) == list(exports.test_clean.columns)


def test_test_set_is_not_exported_raw(exports):
    assert not any(name.startswith("test_raw") for name in export_files(exports))


def test_without_target():
    df = make_df().drop(columns="default")
    split = split_data(df)
    exports = build_exports(make_recipe(target=None, task=None), split.train, split.test)
    assert "default" not in exports.train_clean.columns


def test_missing_target_column_raises(split):
    with pytest.raises(KeyError, match="test split"):
        build_exports(make_recipe(), split.train, split.test.drop(columns="default"))


# ---------- files ----------


@pytest.mark.parametrize("data_format", ["csv", "parquet"])
def test_written_files_load_back(exports, tmp_path, data_format):
    write_exports(exports, tmp_path, data_format)
    read = pd.read_csv if data_format == "csv" else pd.read_parquet

    assert Recipe.from_json((tmp_path / "recipe.json").read_text()) == exports.recipe
    test_clean = read(tmp_path / f"test_clean.{data_format}")
    pd.testing.assert_frame_equal(
        test_clean, exports.test_clean.reset_index(drop=True), check_dtype=False
    )


def test_fitted_joblib_reproduces_test_clean(exports, split, tmp_path):
    """What the API will do: load the fitted pipeline and only transform."""
    write_exports(exports, tmp_path)
    fitted = joblib.load(tmp_path / "pipeline_fitted.joblib")
    features = fitted.transform(split.test)
    pd.testing.assert_frame_equal(features, exports.test_clean.drop(columns="default"))


def test_zip_contains_every_file(exports):
    with zipfile.ZipFile(io.BytesIO(zip_exports(exports))) as zf:
        assert set(zf.namelist()) == set(export_files(exports))


def test_unknown_data_format_raises(exports):
    with pytest.raises(ValueError, match="data_format"):
        export_files(exports, "xlsx")


# ---------- the CV snippet ----------


@pytest.mark.parametrize("data_format", ["csv", "parquet"])
def test_cv_snippet_runs(exports, tmp_path, monkeypatch, capsys, data_format):
    """Run the generated script for real, in a folder holding only the exported files.

    monkeypatch.chdir changes the working directory for this test only (undone
    afterwards); capsys captures what the script prints.
    """
    write_exports(exports, tmp_path, data_format)
    monkeypatch.chdir(tmp_path)
    runpy.run_path("cv_example.py")
    assert "roc_auc_ovr:" in capsys.readouterr().out


def test_cv_snippet_regression_and_no_target():
    regression = cv_snippet(make_recipe(target="price", task=TaskType.REGRESSION))
    assert "KFold" in regression and "StratifiedKFold" not in regression
    assert "Ridge()" in regression

    no_target = cv_snippet(make_recipe(target=None, task=None))
    assert "cross_val_score(" not in no_target
    compile(no_target, "cv_example.py", "exec")  # at least valid Python


def test_cv_snippet_quotes_odd_column_names():
    snippet = cv_snippet(make_recipe(target='it\'s "late"', task=TaskType.CLASSIFICATION))
    compile(snippet, "cv_example.py", "exec")


def test_cv_snippet_for_a_time_split_runs_forward_chaining_cv(tmp_path, monkeypatch, capsys):
    """Shuffled K-fold would train on the future again; a time split gets TimeSeriesSplit."""
    df = make_df().assign(when=pd.date_range("2024-01-01", periods=200, freq="D"))
    settings = SplitSettings(time_column="when")
    split = split_data(df, "default", settings)
    recipe = make_recipe()
    recipe.split = settings

    snippet = cv_snippet(recipe)
    assert "TimeSeriesSplit(n_splits=5)" in snippet and "shuffle" not in snippet

    write_exports(build_exports(recipe, split.train, split.test), tmp_path)
    monkeypatch.chdir(tmp_path)
    runpy.run_path("cv_example.py")
    assert "roc_auc_ovr:" in capsys.readouterr().out
