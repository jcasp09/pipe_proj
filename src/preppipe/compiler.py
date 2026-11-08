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
from preppipe.transformers import PercentileClipper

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
    """The steps for one column, in order: clip -> impute -> scale/encode.

    Clipping runs before imputation so the percentiles come from real values only,
    not from values the imputer filled in. Returns "passthrough" if there is nothing to do.
    """
    steps = []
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
    elif step.encode == "ordinal":
        steps.append(
            ("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
        )
    return Pipeline(steps) if steps else "passthrough"


def _group_columns(recipe: Recipe) -> dict[str, list[str]]:
    """Map each distinct step (as canonical JSON) to the columns that use it, in recipe order."""
    groups: dict[str, list[str]] = {}
    for name, step in recipe.columns.items():
        key = json.dumps(_step_to_dict(step), sort_keys=True)
        groups.setdefault(key, []).append(name)
    return groups
