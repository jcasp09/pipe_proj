"""Target analysis and the train/test split.

The split happens once, before any EDA or fitting. After it, the test set is
only ever transformed (CLAUDE.md rules 1-2).
"""

from dataclasses import dataclass, field
from enum import StrEnum

import pandas as pd
from sklearn.model_selection import train_test_split

from preppipe.profile import find_numeric_sentinels, find_text_sentinels
from preppipe.schema import parse_dates


class TaskType(StrEnum):
    CLASSIFICATION = "classification"
    REGRESSION = "regression"


MAX_CLASSES = 20  # integer targets with more distinct values than this are regression
IMBALANCE_WARN_FRAC = 0.10  # warn when the smallest class is rarer than this


@dataclass
class TargetInfo:
    task: TaskType
    reason: str
    class_counts: dict | None = None  # classification only
    warnings: list[str] = field(default_factory=list)
    missing_codes: list = field(default_factory=list)  # e.g. [-200]: these rows have no label


@dataclass
class SplitSettings:
    test_size: float = 0.2
    seed: int = 42
    stratify: bool | None = None  # None = stratify for classification, not regression
    # Split by time instead: the latest test_size share of rows is the test set.
    time_column: str | None = None
    # Target values that mean "no label" (e.g. -200); those rows are dropped like empty ones.
    target_missing_codes: list | None = None


@dataclass
class SplitResult:
    train: pd.DataFrame
    test: pd.DataFrame
    settings: SplitSettings
    target: str | None
    task: TaskType | None
    stratified: bool
    n_dropped_missing_target: int
    n_dropped_missing_time: int = 0  # time split only: rows without a usable date
    time_cutoff: pd.Timestamp | None = None  # time split only: test rows are at/after this


def analyze_target(y: pd.Series) -> TargetInfo:
    """Detect the task type and summarize the target. Counts only; nothing is fit.

    Missing codes in the target (like -200 for "not measured") are detected the same
    way as in features. Unlike in features they can't be imputed: a row without a real
    label can't be used to train or to evaluate, so the split drops those rows.
    """
    codes = _target_codes(y.dropna())
    present = y[~y.isin(codes)].dropna()
    if present.nunique() < 2:
        raise ValueError(f"target {y.name!r} has fewer than two distinct values")

    task, reason = _detect_task(present)
    info = TargetInfo(task=task, reason=reason)

    info.missing_codes = codes
    n_missing = int(y.isna().sum())
    if n_missing:
        info.warnings.append(f"{n_missing} rows have no target value and will be dropped")
    n_coded = int(y.isin(codes).sum())
    if n_coded:
        info.warnings.append(
            f"{n_coded} rows ({n_coded / len(y):.1%}) have {codes} as the target, which looks "
            "like a missing-value code; these rows have no real label and will be dropped"
        )

    if task == TaskType.CLASSIFICATION:
        counts = present.value_counts()
        info.class_counts = counts.to_dict()
        minority_frac = counts.min() / counts.sum()
        if minority_frac < IMBALANCE_WARN_FRAC:
            info.warnings.append(
                f"imbalanced classes: '{counts.idxmin()}' is only {minority_frac:.1%} of rows. "
                "Use stratified CV and metrics like PR-AUC; if you resample, do it inside "
                "training folds only."
            )
    return info


def split_data(
    df: pd.DataFrame,
    target: str | None = None,
    settings: SplitSettings | None = None,
    task: TaskType | None = None,
) -> SplitResult:
    """Split once into train and test.

    Rows with a missing target are dropped first. `task` overrides detection
    (the user confirms it in the UI). Without a target, the split is random.
    With `settings.time_column`, the split is by time instead (see _time_split).
    """
    settings = settings or SplitSettings()
    if not 0 < settings.test_size < 1:
        raise ValueError(f"test_size must be between 0 and 1, got {settings.test_size}")

    n_dropped = 0
    stratify_labels = None
    if target is None:
        if settings.stratify:
            raise ValueError("a stratified split needs a target column")
        stratified = False
    else:
        if target not in df.columns:
            raise KeyError(f"target column {target!r} not found")
        codes = settings.target_missing_codes or []
        has_target = df[target].notna() & ~df[target].isin(codes)
        n_dropped = int((~has_target).sum())
        df = df[has_target]

        task = task or analyze_target(df[target]).task
        stratified = (
            settings.stratify if settings.stratify is not None else task == TaskType.CLASSIFICATION
        )
        if settings.time_column is not None:
            if settings.stratify:
                raise ValueError("a time-based split can't be stratified; turn off stratify")
            stratified = False
        if stratified:
            if task == TaskType.REGRESSION:
                raise ValueError("stratified split needs a classification target")
            _check_stratifiable(df[target])
            stratify_labels = df[target]

    result = SplitResult(
        train=pd.DataFrame(),
        test=pd.DataFrame(),
        settings=settings,
        target=target,
        task=task if target is not None else None,
        stratified=stratified,
        n_dropped_missing_target=n_dropped,
    )
    if settings.time_column is not None:
        result.train, result.test, result.time_cutoff, result.n_dropped_missing_time = _time_split(
            df, settings.time_column, settings.test_size
        )
    else:
        result.train, result.test = train_test_split(
            df, test_size=settings.test_size, random_state=settings.seed, stratify=stratify_labels
        )
    return result


def _time_split(df: pd.DataFrame, column: str, test_size: float):
    """Train on the past, test on the future: the latest rows become the test set.

    A random split would let the model "see the future" during training (e.g. learn
    from March to predict February), so scores would be too optimistic for data
    that really arrives later. Rows are split at one cutoff time, so all rows
    sharing a timestamp land on the same side: train < cutoff <= test.
    Rows without a usable date can't be placed in time and are dropped (and counted).
    """
    if column not in df.columns:
        raise KeyError(f"time column {column!r} not found")
    times = parse_dates(df[column])
    has_time = times.notna()
    df, times = df[has_time], times[has_time]
    if len(df) < 2:
        raise ValueError(f"time column {column!r} has fewer than two usable dates")

    # Sort by time (rows come back in time order, which TimeSeriesSplit CV expects).
    # By position, not index label: labels may repeat in user data.
    order = times.reset_index(drop=True).sort_values(kind="stable").index
    df, times = df.iloc[order], times.iloc[order]
    cutoff = times.iloc[int(len(times) * (1 - test_size))]
    is_test = times >= cutoff
    if is_test.all():
        raise ValueError(
            f"the earliest date in {column!r} already falls in the test share; there are too "
            "few distinct dates to split by time"
        )
    return df[~is_test], df[is_test], cutoff, int((~has_time).sum())


def _target_codes(present: pd.Series) -> list:
    if pd.api.types.is_bool_dtype(present):
        return []
    if pd.api.types.is_numeric_dtype(present):
        return [s.value for s in find_numeric_sentinels(present.astype(float))]
    return [s.value for s in find_text_sentinels(present.astype(str))]


def _detect_task(present: pd.Series) -> tuple[TaskType, str]:
    if pd.api.types.is_bool_dtype(present) or not pd.api.types.is_numeric_dtype(present):
        return TaskType.CLASSIFICATION, "non-numeric labels"
    n_unique = present.nunique()
    is_whole = bool((present == present.round()).all())  # 0.0/1.0 counts as whole
    if is_whole and n_unique <= MAX_CLASSES:
        return TaskType.CLASSIFICATION, f"{n_unique} distinct whole-number values"
    return TaskType.REGRESSION, f"{n_unique} distinct numeric values"


def _check_stratifiable(y: pd.Series) -> None:
    """Stratifying needs every class in both splits, so at least 2 rows per class."""
    counts = y.value_counts()
    rare = counts[counts < 2]
    if not rare.empty:
        raise ValueError(
            f"class '{rare.index[0]}' has only {rare.iloc[0]} row; a stratified split needs "
            "at least 2 per class. Merge rare classes or turn off stratify."
        )
