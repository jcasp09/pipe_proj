"""Mixed-type correlation, target association, leakage and multicollinearity checks.

Only ever run this on the *training* split (CLAUDE.md rule 2), after the stateless
fixes, so a pile of -999 codes can't fake a correlation.

Every pair of columns gets one strength between 0 (unrelated) and 1 (one decides
the other), with a measure that fits the column types:

    numeric     - numeric      Spearman |rho|   rank-based: robust to outliers and skew,
                                                and catches any monotonic relation
    categorical - numeric      correlation ratio (eta): how much of the numeric
                                                spread the categories explain
    categorical - categorical  Cramer's V (bias-corrected, so many categories
                                                don't inflate it)

Putting all three on one 0-1 scale is what lets one matrix and one set of
thresholds cover a mixed table. The values are comparable in spirit, not exactly:
treat them as "weak / moderate / strong", not as precise numbers.
"""

from dataclasses import dataclass
from enum import StrEnum
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from preppipe.profile import Issue, Severity
from preppipe.schema import ColumnType
from preppipe.split import TaskType

LEAKAGE_THRESHOLD = 0.95  # a single feature this close to the target is suspicious
COLLINEAR_THRESHOLD = 0.9  # two features this related mostly duplicate each other
MAX_ROWS = 50_000  # sample above this: plenty for a stable estimate, keeps the app fast
MAX_LEVELS = 50  # keep the top categories, lump the rest into one "other" level
MIN_ROWS = 10  # too few rows with both values present -> no estimate
OTHER = "__other__"


class Measure(StrEnum):
    SPEARMAN = "spearman"
    CORRELATION_RATIO = "correlation_ratio"
    CRAMERS_V = "cramers_v"


@dataclass
class TargetAssociation:
    column: str
    measure: Measure
    strength: float  # 0-1, NaN if it can't be estimated (e.g. a constant column)
    direction: float | None = None  # signed Spearman rho, only for numeric-numeric


@dataclass
class CorrelationReport:
    n_rows_used: int  # after sampling
    matrix: pd.DataFrame  # feature x feature strengths (0-1), symmetric, 1 on the diagonal
    target: list[TargetAssociation]  # strongest first; empty without a target
    issues: list[Issue]  # leakage and multicollinearity warnings, most severe first


def correlation_report(
    train: pd.DataFrame,
    types: dict[str, ColumnType],
    target: str | None = None,
    task: TaskType | None = None,
    seed: int = 0,
) -> CorrelationReport:
    """Associations between the feature columns in `types`, and with the target.

    `types` maps each feature to NUMERIC or CATEGORICAL (other types are skipped).
    The target is treated as categorical for classification, numeric for regression.
    """
    features = {
        name: t
        for name, t in types.items()
        if name != target and t in (ColumnType.NUMERIC, ColumnType.CATEGORICAL)
    }
    if len(train) > MAX_ROWS:
        train = train.sample(MAX_ROWS, random_state=seed)
    columns = {name: _prepare(train[name], t) for name, t in features.items()}
    is_cat = {name: t == ColumnType.CATEGORICAL for name, t in features.items()}

    names = list(features)
    matrix = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    issues = []
    for a, b in combinations(names, 2):
        strength, measure, _ = association(columns[a], columns[b], is_cat[a], is_cat[b])
        matrix.loc[a, b] = matrix.loc[b, a] = strength
        if strength >= COLLINEAR_THRESHOLD:
            issues.append(
                Issue(
                    a,
                    "multicollinearity",
                    Severity.MEDIUM,
                    f"strongly related to {b!r} ({measure} {strength:.2f}); "
                    "they carry mostly the same information, consider keeping one",
                    strength,
                )
            )

    target_assoc = []
    if target is not None:
        target_is_cat = task == TaskType.CLASSIFICATION
        y = _prepare(train[target], ColumnType.CATEGORICAL if target_is_cat else ColumnType.NUMERIC)
        for name in names:
            strength, measure, signed = association(columns[name], y, is_cat[name], target_is_cat)
            target_assoc.append(TargetAssociation(name, measure, strength, signed))
            if strength >= LEAKAGE_THRESHOLD:
                issues.append(
                    Issue(
                        name,
                        "leakage",
                        Severity.HIGH,
                        f"almost determines the target ({measure} {strength:.2f}). Check it "
                        "isn't derived from the target or only known after it; if so, drop it",
                        strength,
                    )
                )
        # NaN (no estimate) sorts last
        target_assoc.sort(key=lambda t: -1 if np.isnan(t.strength) else t.strength, reverse=True)

    issues.sort(key=lambda i: (i.severity, i.affected_frac), reverse=True)
    return CorrelationReport(len(train), matrix, target_assoc, issues)


def association(
    x: pd.Series, y: pd.Series, x_is_cat: bool, y_is_cat: bool
) -> tuple[float, Measure, float | None]:
    """(strength 0-1, measure used, signed value or None) for one pair of columns.

    Only rows where both values are present are used.
    """
    both = x.notna() & y.notna()
    x, y = x[both], y[both]
    if x_is_cat and y_is_cat:
        return cramers_v(x, y), Measure.CRAMERS_V, None
    if x_is_cat or y_is_cat:
        categories, values = (x, y) if x_is_cat else (y, x)
        return correlation_ratio(categories, values), Measure.CORRELATION_RATIO, None
    rho = spearman(x, y)
    return abs(rho), Measure.SPEARMAN, rho


def spearman(x: pd.Series, y: pd.Series) -> float:
    if len(x) < MIN_ROWS or x.nunique() < 2 or y.nunique() < 2:
        return np.nan
    return float(x.corr(y, method="spearman"))


def correlation_ratio(categories: pd.Series, values: pd.Series) -> float:
    """eta = sqrt(between-category variance / total variance), from 0 to 1.

    1 means the category decides the number; 0 means every category looks the same.
    Two tweaks to match the other measures:
    - computed on the *ranks* of the values, like Spearman, so a few huge values
      can't make one category look different on their own;
    - bias-corrected (like adjusted R^2), since with k categories eta^2 is about
      (k-1)/n even for unrelated columns.
    """
    n, k = len(values), categories.nunique()
    if n < MIN_ROWS or k < 2 or n <= k:
        return np.nan
    ranks = values.rank()
    total = ((ranks - ranks.mean()) ** 2).sum()
    if total == 0:
        return np.nan
    groups = ranks.groupby(categories, observed=True)
    between = (groups.count() * (groups.mean() - ranks.mean()) ** 2).sum()
    eta2 = between / total
    eta2_adjusted = max(0.0, 1 - (1 - eta2) * (n - 1) / (n - k))
    return float(np.sqrt(eta2_adjusted))


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    """Bias-corrected Cramer's V (Bergsma 2013), from 0 to 1.

    Plain Cramer's V is biased upward, badly so with many categories and few rows:
    two unrelated 50-level columns can score 0.3+. The correction removes most of that.
    """
    n = len(a)
    if n < MIN_ROWS:
        return np.nan
    table = pd.crosstab(a, b)
    r, k = table.shape
    if r < 2 or k < 2:
        return np.nan
    chi2 = chi2_contingency(table, correction=False)[0]
    phi2 = max(0.0, chi2 / n - (k - 1) * (r - 1) / (n - 1))
    r_corr = r - (r - 1) ** 2 / (n - 1)
    k_corr = k - (k - 1) ** 2 / (n - 1)
    denominator = min(k_corr - 1, r_corr - 1)
    return float(np.sqrt(phi2 / denominator)) if denominator > 0 else np.nan


def _prepare(s: pd.Series, col_type: ColumnType) -> pd.Series:
    """Numbers as floats; categories as text with rare levels lumped into one."""
    if col_type == ColumnType.NUMERIC:
        return pd.to_numeric(s, errors="coerce").astype(float)
    text = s.astype("string").str.strip().where(s.notna())
    top = text.value_counts().index[: MAX_LEVELS - 1]
    return text.where(text.isin(top) | text.isna(), OTHER)
