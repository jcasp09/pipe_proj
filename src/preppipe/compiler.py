"""Compile a recipe into an unfitted scikit-learn Pipeline.

The result is *unfitted*: it holds only the strategies from the recipe. That gives
the two exports from CLAUDE.md rule 5 from one function:
- use it as-is inside cross-validation (it refits inside every fold, no leakage), or
- fit it on the training split once, then only transform test/new data.

Layout: Pipeline([("prepare", ColumnTransformer(...))]). Columns that share exactly
the same step are grouped into one sub-pipeline, so 30 "median + standard" columns
become one block instead of 30. Columns are selected by name (rule 8); any column
not in the recipe (the target, dropped or unexpected columns) is left out.
"""

import json

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)

from preppipe.recipe import ColumnStep, Recipe, _step_to_dict
from preppipe.schema import ColumnType
from preppipe.transformers import DateFeatures, MissingValueMarker, PercentileClipper

TOP_CATEGORIES = 20  # onehot_top: columns for the 20 most frequent categories + one 'other'
SCALER_CLASSES = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}


def compile_recipe(recipe: Recipe) -> Pipeline:
    """Build the unfitted preprocessing pipeline for a recipe."""
    recipe.validate()
    blocks = []
    for i, columns in enumerate(_group_columns(recipe).values()):
        step = recipe.columns[columns[0]]  # all columns in a group share the same step
        blocks.append((f"{step.type}_{i}", build_column_pipeline(step), columns))

    prepare = ColumnTransformer(
        blocks,
        remainder="drop",  # target, dropped and unknown columns never reach the output
        verbose_feature_names_out=False,  # "age", "city_NY" instead of "numeric_0__age"
    )
    pipeline = Pipeline([("prepare", prepare)])
    return pipeline.set_output(transform="pandas")


def build_column_pipeline(step: ColumnStep) -> Pipeline | str:
    """The steps for one column, in order:
    mark missing -> date parts -> clip -> impute -> scale/encode.

    Missing codes are marked first, so no later step learns from them (a pile of 98s
    would otherwise shift the caps and the mean). Clipping runs before imputation so
    the percentiles come from real values only, not from values the imputer filled in.
    Returns "passthrough" if there is nothing to do.
    """
    steps = []
    if step.missing_codes is not None or step.valid_range is not None:
        valid = step.valid_range
        marker = MissingValueMarker(
            missing_codes=step.missing_codes,
            valid_min=valid.min if valid else None,
            valid_max=valid.max if valid else None,
            numeric=step.type == ColumnType.NUMERIC,
        )
        steps.append(("mark_missing", marker))
    if step.date_parts is not None:
        steps.append(("date_parts", DateFeatures(tuple(step.date_parts), bool(step.dayfirst))))
    if step.clip is not None:
        steps.append(
            ("clip", PercentileClipper(step.clip.lower_percentile, step.clip.upper_percentile))
        )
    if step.impute is not None:
        imputer = SimpleImputer(
            strategy=step.impute,
            fill_value=step.fill_value,
            keep_empty_features=True,  # keep a column even if it's all-missing in training
        )
        steps.append(("impute", imputer))
    if step.scale is not None:
        steps.append(("scale", SCALER_CLASSES[step.scale]()))
    if step.encode == "onehot":
        # Unseen categories at transform time become all-zero rows instead of an error.
        steps.append(("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)))
    elif step.encode == "onehot_top":
        # Which categories are frequent is learned from the training split. Rarer ones,
        # and ones never seen in training, share one "infrequent" column.
        encoder = OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            max_categories=TOP_CATEGORIES + 1,  # sklearn counts the "other" column too
            sparse_output=False,
        )
        steps.append(("encode", encoder))
    elif step.encode == "ordinal":
        steps.append(
            ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
        )
    return Pipeline(steps) if steps else "passthrough"


def apply_stateless_fixes(recipe: Recipe, df: pd.DataFrame) -> pd.DataFrame:
    """A copy of df with only the recipe's stateless fixes applied (codes -> missing).

    Used for analysis (correlation, previews) so it sees the data the way the
    pipeline will. The marker learns nothing, so running it on the training split
    leaks nothing. Columns without fixes are returned unchanged.
    """
    df = df.copy()
    for name, step in recipe.columns.items():
        column_pipeline = build_column_pipeline(step)
        if column_pipeline != "passthrough" and column_pipeline.steps[0][0] == "mark_missing":
            df[name] = column_pipeline.steps[0][1].fit_transform(df[[name]])[name]
    return df


def count_marked_missing(recipe: Recipe, df: pd.DataFrame) -> dict[str, int]:
    """How many values per column the stateless fixes turn into missing (for previews)."""
    fixed = apply_stateless_fixes(recipe, df)
    return {
        name: int(fixed[name].isna().sum() - df[name].isna().sum())
        for name, step in recipe.columns.items()
        if step.missing_codes is not None or step.valid_range is not None
    }


def _group_columns(recipe: Recipe) -> dict[str, list[str]]:
    """Map each distinct step (as canonical JSON) to the columns that use it, in recipe order."""
    groups: dict[str, list[str]] = {}
    for name, step in recipe.columns.items():
        key = json.dumps(_step_to_dict(step), sort_keys=True)
        groups.setdefault(key, []).append(name)
    return groups
