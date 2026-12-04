"""Impact check: does the cleaning help a model? (CLAUDE.md stage 4, step 14)

Cross-validates one simple baseline model on the training split twice:

    raw      - the minimum needed for the model to run at all: numbers stay as they are
               (missing codes like -200 or 98 included, no capping), gaps get the median,
               categories are one-hot encoded as they appear ("?" is just one more
               category), date columns are left out.
    cleaned  - the recipe's unfitted pipeline (codes marked missing, capping, date parts,
               the chosen imputation, scaling and encoding).

Both use the same columns, the same folds and the same model, so the difference in
score comes from the preparation only. The preprocessing sits *inside* the CV
pipeline, so it's refit on each fold's training part and nothing leaks from the
validation part. The test set is never used here (rule 2): comparing settings on the
test set would turn it into one more training signal.

The model is linear on purpose (logistic regression / ridge, the same as
cv_example.py): linear models are sensitive to data quality, so they show what the
cleaning changes. Tree ensembles are more robust to codes and outliers, so the gap
would usually be smaller with them.
"""

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from preppipe.compiler import compile_recipe
from preppipe.recipe import Recipe
from preppipe.schema import ColumnType
from preppipe.split import TaskType

MAX_ROWS = 20_000  # sample above this: enough for a stable comparison, keeps the app quick
N_FOLDS = 5
METRICS = {TaskType.CLASSIFICATION: "roc_auc_ovr", TaskType.REGRESSION: "r2"}
METRIC_NAMES = {"roc_auc_ovr": "ROC-AUC", "r2": "R²"}


@dataclass
class ImpactResult:
    metric: str  # sklearn scoring name
    raw_scores: np.ndarray  # one score per fold
    clean_scores: np.ndarray
    n_rows_used: int
    model: str
    cv: str

    @property
    def metric_name(self) -> str:
        return METRIC_NAMES[self.metric]

    @property
    def raw(self) -> float:
        return float(self.raw_scores.mean())

    @property
    def clean(self) -> float:
        return float(self.clean_scores.mean())

    @property
    def gain(self) -> float:
        return self.clean - self.raw


def impact_check(recipe: Recipe, train: pd.DataFrame, seed: int = 0) -> ImpactResult:
    """Cross-validated baseline score with raw vs. cleaned preprocessing, training split only."""
    if recipe.target is None or recipe.task is None:
        raise ValueError("the impact check needs a target (it compares model scores)")
    train = _sample(train, seed)
    X, y = train.drop(columns=[recipe.target]), train[recipe.target]

    model = LogisticRegression(max_iter=1000) if recipe.task == TaskType.CLASSIFICATION else Ridge()
    cv = _splitter(recipe, seed)
    metric = METRICS[recipe.task]

    def score(prep: Pipeline | ColumnTransformer) -> np.ndarray:
        with warnings.catch_warnings():
            # A fold that doesn't fully converge still gives a fair comparison:
            # both sides get the same iteration budget.
            warnings.simplefilter("ignore", ConvergenceWarning)
            return cross_val_score(
                make_pipeline(prep, model), X, y, cv=cv, scoring=metric, n_jobs=-1
            )

    return ImpactResult(
        metric=metric,
        raw_scores=score(raw_preprocessing(recipe)),
        clean_scores=score(compile_recipe(recipe)),
        n_rows_used=len(train),
        model=type(model).__name__,
        cv=type(cv).__name__,
    )


def raw_preprocessing(recipe: Recipe) -> ColumnTransformer:
    """The 'no cleaning' baseline over the recipe's columns (see the module docstring)."""
    numeric = [n for n, s in recipe.columns.items() if s.type == ColumnType.NUMERIC]
    categorical = [n for n, s in recipe.columns.items() if s.type == ColumnType.CATEGORICAL]
    blocks = []
    if numeric:
        blocks.append(
            (
                "numeric",
                make_pipeline(
                    # Text like "?" in a number column can't reach the model at all,
                    # so even the raw baseline has to treat it as missing.
                    FunctionTransformer(_to_numbers, feature_names_out="one-to-one"),
                    SimpleImputer(strategy="median", keep_empty_features=True),
                    StandardScaler(),
                ),
                numeric,
            )
        )
    if categorical:
        blocks.append(
            (
                "categorical",
                make_pipeline(
                    FunctionTransformer(_to_text, feature_names_out="one-to-one"),
                    SimpleImputer(strategy="most_frequent"),
                    OneHotEncoder(handle_unknown="ignore"),
                ),
                categorical,
            )
        )
    if not blocks:
        raise ValueError("the raw baseline needs at least one numeric or categorical column")
    return ColumnTransformer(blocks, remainder="drop")


def _to_numbers(X: pd.DataFrame) -> pd.DataFrame:
    return X.apply(pd.to_numeric, errors="coerce").astype(float)


def _to_text(X: pd.DataFrame) -> pd.DataFrame:
    return X.astype(str).where(X.notna(), np.nan)  # mixed ints/text -> one kind of value


def _splitter(recipe: Recipe, seed: int):
    """The same folds as cv_example.py: by time if the split was by time."""
    if recipe.split.time_column is not None:
        return TimeSeriesSplit(n_splits=N_FOLDS)
    if recipe.task == TaskType.CLASSIFICATION:
        return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    return KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)


def _sample(train: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Random rows, kept in their original order (time-split data must stay in time order)."""
    if len(train) <= MAX_ROWS:
        return train
    rng = np.random.default_rng(seed)
    positions = np.sort(rng.choice(len(train), MAX_ROWS, replace=False))
    return train.iloc[positions]
