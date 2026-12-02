"""Build and write the export bundle (CLAUDE.md stage 5).

From one recipe and one split we produce:
- recipe.json              strategies only, plus versions and the recipe ID
- pipeline_unfitted.joblib for the user's own cross-validation (refits per fold)
- pipeline_fitted.joblib   fit once on the full training split; for test/inference/API
- train_raw                the training split exactly as the app split it (input for CV)
- train_clean, test_clean  transformed features + the untouched target column
- cv_example.py            a ready-to-run cross-validation snippet

The test set is only ever *transformed* here (rule 2). It's not exported raw:
the test set stays locked away, and only its cleaned version is handed out.

`export_files` returns {filename: bytes} so the same bundle can be written to a
folder (`write_exports`), zipped for a Streamlit download (`zip_exports`), or
served by the API later.
"""

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from preppipe.compiler import compile_recipe
from preppipe.recipe import Recipe
from preppipe.split import TaskType

DATA_FORMATS = ("csv", "parquet")


@dataclass
class Exports:
    recipe: Recipe
    unfitted: Pipeline
    fitted: Pipeline
    train_raw: pd.DataFrame
    train_clean: pd.DataFrame
    test_clean: pd.DataFrame


def build_exports(recipe: Recipe, train: pd.DataFrame, test: pd.DataFrame) -> Exports:
    """Compile the recipe, fit a copy on `train` only, and transform both splits."""
    target = recipe.target
    if target is not None:
        for name, df in (("train", train), ("test", test)):
            if target not in df.columns:
                raise KeyError(f"target {target!r} is missing from the {name} split")

    unfitted = compile_recipe(recipe)
    fitted = compile_recipe(recipe).fit(train)  # a separate copy; `unfitted` stays unfitted
    return Exports(
        recipe=recipe,
        unfitted=unfitted,
        fitted=fitted,
        train_raw=train,
        train_clean=_with_target(fitted.transform(train), train, target),
        test_clean=_with_target(fitted.transform(test), test, target),
    )


def export_files(exports: Exports, data_format: str = "csv") -> dict[str, bytes]:
    """Every export file as {filename: content}."""
    if data_format not in DATA_FORMATS:
        raise ValueError(f"data_format must be one of {DATA_FORMATS}, got {data_format!r}")
    return {
        "recipe.json": exports.recipe.to_json().encode(),
        "pipeline_unfitted.joblib": _joblib_bytes(exports.unfitted),
        "pipeline_fitted.joblib": _joblib_bytes(exports.fitted),
        f"train_raw.{data_format}": _table_bytes(exports.train_raw, data_format),
        f"train_clean.{data_format}": _table_bytes(exports.train_clean, data_format),
        f"test_clean.{data_format}": _table_bytes(exports.test_clean, data_format),
        "cv_example.py": cv_snippet(exports.recipe, data_format).encode(),
    }


def write_exports(exports: Exports, out_dir: Path, data_format: str = "csv") -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, content in export_files(exports, data_format).items():
        path = out_dir / name
        path.write_bytes(content)
        paths.append(path)
    return paths


def zip_exports(exports: Exports, data_format: str = "csv") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, content in export_files(exports, data_format).items():
            zf.writestr(name, content)
    return buffer.getvalue()


def cv_snippet(recipe: Recipe, data_format: str = "csv") -> str:
    """Python code that cross-validates a baseline model with the *unfitted* pipeline."""
    read = "read_csv" if data_format == "csv" else "read_parquet"
    header = f'''"""Cross-validation with the PrepPipe preprocessing (recipe {recipe.recipe_id}).

Uses the UNFITTED pipeline on the RAW training split: cross_val_score refits it
inside every fold, so nothing leaks from the validation folds. Don't use
train_clean here - it was transformed with statistics from the whole training split.

Loading the pipeline needs preppipe installed (it contains custom transformers).
Swap the model for your own; preprocessing stays the same.
"""

import joblib
import pandas as pd
'''
    if recipe.target is None:
        return (
            header
            + f"""
# This recipe has no target, so there is nothing to cross-validate.
# Fit the preprocessing and transform your data like this:
train = pd.{read}("train_raw.{data_format}")
prep = joblib.load("pipeline_unfitted.joblib")
print(prep.fit_transform(train).head())
"""
        )
    if recipe.task == TaskType.CLASSIFICATION:
        model_import = "from sklearn.linear_model import LogisticRegression"
        model, splitter, scoring = (
            "LogisticRegression(max_iter=1000)",
            "StratifiedKFold",
            "roc_auc_ovr",
        )
    else:
        model_import = "from sklearn.linear_model import Ridge"
        model, splitter, scoring = "Ridge()", "KFold", "r2"
    seed = recipe.split.seed
    cv_line = f"{splitter}(n_splits=5, shuffle=True, random_state={seed})"
    if recipe.split.time_column is not None:
        # Data split by time: each fold trains on the past and validates on the next
        # stretch of time. train_raw is saved in time order, which this relies on.
        splitter, cv_line = "TimeSeriesSplit", "TimeSeriesSplit(n_splits=5)"
    return (
        header
        + f'''{model_import}
from sklearn.model_selection import {splitter}, cross_val_score
from sklearn.pipeline import make_pipeline

train = pd.{read}("train_raw.{data_format}")
X, y = train.drop(columns=[{recipe.target!r}]), train[{recipe.target!r}]

prep = joblib.load("pipeline_unfitted.joblib")
model = make_pipeline(prep, {model})
cv = {cv_line}
scores = cross_val_score(model, X, y, cv=cv, scoring={scoring!r})
print(f"{scoring}: {{scores.mean():.3f}} +/- {{scores.std():.3f}}")
'''
    )


# ---------- helpers ----------


def _with_target(features: pd.DataFrame, original: pd.DataFrame, target: str | None):
    """Append the untouched target. Same index as the input, so rows line up."""
    if target is None:
        return features
    return features.assign(**{target: original[target]})


def _joblib_bytes(obj) -> bytes:
    buffer = io.BytesIO()
    joblib.dump(obj, buffer)
    return buffer.getvalue()


def _table_bytes(df: pd.DataFrame, data_format: str) -> bytes:
    if data_format == "csv":
        return df.to_csv(index=False).encode()
    buffer = io.BytesIO()
    df.to_parquet(buffer, index=False)
    return buffer.getvalue()
