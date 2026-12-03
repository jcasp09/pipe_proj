"""Training-split profiling: stats, outliers, sentinel detection, ranked issue list.

Only ever call this on the *training* split (CLAUDE.md rule 2): what we see here
drives cleaning choices, so looking at the test set would leak it into them.

Everything here is descriptive. Nothing is fit, and every finding is a suggestion
for the user to confirm, with a human-readable message.
"""

from dataclasses import dataclass, field
from enum import IntEnum

import pandas as pd

from preppipe.schema import ColumnInfo, ColumnType, detect_dayfirst, parse_dates

PERCENTILES = (1, 5, 25, 50, 75, 95, 99)
IQR_FENCE = 1.5  # Tukey: outliers lie beyond Q1 - 1.5*IQR or Q3 + 1.5*IQR
SENTINEL_FENCE = 3.0  # a missing code must sit far outside the rest of the data...
SENTINEL_MIN_COUNT = 3  # ...and repeat, unlike a genuine one-off extreme value
SENTINEL_MIN_FRAC = 0.001
SENTINEL_EDGE_VALUES = 5  # how many of the lowest/highest distinct values to check
MAX_SENTINELS_PER_COLUMN = 3
ZERO_MAX_FRAC = 0.05  # an impossible 0 is rare...
ZERO_GAP = 0.25  # ...and far below the rest: the smallest other value is >= 25% of the median
ZERO_MIN_VALUES = 20
SKEW_WARN = 1.0  # |skewness| above this is "strongly skewed"
TOP_VALUES = 10
RARE_CATEGORY_FRAC = 0.01
HIGH_CARDINALITY = 50  # categorical columns with more levels than this

# Text placeholders pandas does *not* already read as missing (it handles "", "NA", "null", ...).
TEXT_MISSING_CODES = {"?", "-", "--", ".", "unknown", "missing", "none", "n/a", "na",
                      "not available", "unknown/invalid"}  # fmt: skip


class Severity(IntEnum):
    """Higher sorts first in the issue list."""

    LOW = 1
    MEDIUM = 2
    HIGH = 3


@dataclass
class Issue:
    column: str
    kind: str  # e.g. "missing", "sentinel", "outliers", "skewed"
    severity: Severity
    message: str
    affected_frac: float = 0.0  # share of rows involved; used to rank within a severity


@dataclass
class Sentinel:
    """A value that looks like a code for "missing" (e.g. -999, 98, "?")."""

    value: float | str
    count: int
    reason: str


@dataclass
class NumericStats:
    mean: float
    std: float
    min: float
    max: float
    percentiles: dict[int, float]
    skew: float
    n_zero: int
    n_negative: int
    n_outliers: int  # beyond the IQR fences
    # All of these exclude suspected sentinel codes (see ColumnProfile.sentinels).
    lower_fence: float
    upper_fence: float


@dataclass
class CategoricalStats:
    top_values: dict[str, int]  # most frequent first
    n_rare: int  # categories each covering < RARE_CATEGORY_FRAC of the rows


@dataclass
class DatetimeStats:
    min: pd.Timestamp
    max: pd.Timestamp
    has_time: bool  # any value with a time of day other than midnight
    dayfirst: bool = False  # written day-first, like "31/03/2004"


@dataclass
class ColumnProfile:
    name: str
    type: ColumnType
    n_rows: int
    n_missing: int
    n_unique: int
    numeric: NumericStats | None = None
    categorical: CategoricalStats | None = None
    datetime: DatetimeStats | None = None
    sentinels: list[Sentinel] = field(default_factory=list)
    n_non_numeric: int = 0  # numeric/date columns stored as text: values that don't parse

    @property
    def missing_frac(self) -> float:
        return self.n_missing / self.n_rows if self.n_rows else 0.0

    @property
    def missing_frac_after_codes(self) -> float:
        """Share missing once the suspected missing codes are marked as missing."""
        if not self.n_rows:
            return 0.0
        return (self.n_missing + sum(s.count for s in self.sentinels)) / self.n_rows


@dataclass
class DatasetProfile:
    n_rows: int
    columns: dict[str, ColumnProfile]
    issues: list[Issue]  # ranked: most severe first


PROFILED_TYPES = (ColumnType.NUMERIC, ColumnType.CATEGORICAL, ColumnType.DATETIME)


def profile_dataset(
    train: pd.DataFrame, schema: dict[str, ColumnInfo], target: str | None = None
) -> DatasetProfile:
    """Profile the numeric, categorical and date columns of the training split.

    `schema` decides which columns to profile and how, so pass it with excluded
    columns already removed. The target is skipped (it's analyzed in split.py).
    """
    columns = {
        name: profile_column(train[name], info.type)
        for name, info in schema.items()
        if name != target and info.type in PROFILED_TYPES
    }
    issues = [issue for profile in columns.values() for issue in find_issues(profile)]
    issues.sort(key=lambda i: (i.severity, i.affected_frac), reverse=True)
    return DatasetProfile(n_rows=len(train), columns=columns, issues=issues)


def profile_column(s: pd.Series, col_type: ColumnType) -> ColumnProfile:
    name = str(s.name)
    present = s.dropna()
    profile = ColumnProfile(
        name=name,
        type=col_type,
        n_rows=len(s),
        n_missing=int(s.isna().sum()),
        n_unique=int(present.nunique()),
    )
    if col_type == ColumnType.NUMERIC:
        values, text_codes = _to_numbers(present)
        profile.n_non_numeric = sum(text_codes.values())
        profile.sentinels = [
            Sentinel(value, count, "text in a numeric column")
            for value, count in text_codes.items()
        ] + find_numeric_sentinels(values)
        if not any(s.value == 0 for s in profile.sentinels):
            profile.sentinels += find_isolated_zero(values)
        # Stats describe the real values: suspected codes will become missing
        # (a stateless fix), so a pile of -999s shouldn't count as outliers or skew.
        codes = [s.value for s in profile.sentinels if not isinstance(s.value, str)]
        values = values[~values.isin(codes)]
        if len(values):
            profile.numeric = numeric_stats(values)
    elif col_type == ColumnType.DATETIME:
        dayfirst = detect_dayfirst(present)
        dates = parse_dates(present, dayfirst)
        bad = present[dates.isna()].astype(str).value_counts()
        profile.n_non_numeric = int(bad.sum())
        profile.sentinels = [
            Sentinel(value, int(count), "text in a date column") for value, count in bad.items()
        ]
        dates = dates.dropna()
        if len(dates):
            has_time = bool((dates != dates.dt.normalize()).any())
            profile.datetime = DatetimeStats(dates.min(), dates.max(), has_time, dayfirst)
    else:
        text = present.astype(str)
        profile.sentinels = find_text_sentinels(text)
        if len(text):
            profile.categorical = categorical_stats(text)
    return profile


# ---------- statistics ----------


def numeric_stats(values: pd.Series) -> NumericStats:
    pct = values.quantile([p / 100 for p in PERCENTILES])
    q1, q3 = pct[0.25], pct[0.75]
    low, high = q1 - IQR_FENCE * (q3 - q1), q3 + IQR_FENCE * (q3 - q1)
    skew = values.skew() if len(values) > 2 else 0.0
    return NumericStats(
        mean=float(values.mean()),
        std=float(values.std()) if len(values) > 1 else 0.0,
        min=float(values.min()),
        max=float(values.max()),
        percentiles={p: float(v) for p, v in zip(PERCENTILES, pct, strict=True)},
        skew=0.0 if pd.isna(skew) else float(skew),  # NaN for a constant column
        n_zero=int((values == 0).sum()),
        n_negative=int((values < 0).sum()),
        # With Q1 == Q3 (e.g. a count column that is mostly 0) every other value would be
        # an "outlier"; the IQR rule says nothing useful there, so report none.
        n_outliers=0 if q1 == q3 else int(((values < low) | (values > high)).sum()),
        lower_fence=float(low),
        upper_fence=float(high),
    )


def categorical_stats(text: pd.Series) -> CategoricalStats:
    counts = text.value_counts()
    return CategoricalStats(
        top_values={str(k): int(v) for k, v in counts.head(TOP_VALUES).items()},
        n_rare=int((counts / len(text) < RARE_CATEGORY_FRAC).sum()),
    )


# ---------- sentinel (missing-code) detection ----------


def find_numeric_sentinels(values: pd.Series) -> list[Sentinel]:
    """Repeated values far outside the bulk of the data, like -200, -999 or 96/98.

    A genuine extreme value is usually unique; a missing code repeats exactly.
    The fences are computed from the other values, so many copies of the code
    can't stretch the spread enough to hide themselves.

    A repeated negative value in a column that is otherwise never negative is a code
    too, however wide the data is: -200 in gas concentrations ranging 2-1500 sits
    inside the fences, but a concentration can't be negative.

    Codes come in families (96 and 98, -999 and -998). Once one code clearly
    qualifies, a far-out value that sits closer to it than to the real values
    is part of the same family, even if it appears only once or twice.
    """
    if len(values) < SENTINEL_MIN_COUNT:
        return []
    counts = values.value_counts().sort_index()
    # Codes sit at the edges of the data, so only the few lowest and highest
    # distinct values are candidates (keeps this fast on large columns).
    edges = pd.concat([counts.head(SENTINEL_EDGE_VALUES), counts.tail(SENTINEL_EDGE_VALUES)])
    edges = edges[~edges.index.duplicated()]
    min_count = max(SENTINEL_MIN_COUNT, SENTINEL_MIN_FRAC * len(values))
    far = {}  # value -> (count, reason, side)
    for value, count in edges.items():
        rest = values[values != value]
        side = _far_side(value, rest)
        others = f"{rest.min():g} to {rest.max():g}"
        if side:
            reason = f"repeats {count}x, far {side} the other values ({others})"
            far[value] = (int(count), reason, side)
        elif value < 0 <= rest.min() and count >= min_count:
            reason = f"repeats {count}x, negative while every other value is >= 0 ({others})"
            far[value] = (int(count), reason, "below")

    codes = [v for v, (count, _, _) in far.items() if count >= min_count]
    if not codes:
        return []
    bulk = values[~values.isin(list(far))]
    found = []
    for value, (count, reason, side) in far.items():
        if value not in codes:
            nearest_code = min(codes, key=lambda c: abs(c - value))
            bulk_edge = bulk.max() if side == "above" else bulk.min()
            if abs(value - nearest_code) >= abs(value - bulk_edge):
                continue  # closer to the real values than to any code: a real extreme
        found.append(Sentinel(_plain(value), count, reason))
    found.sort(key=lambda s: s.count, reverse=True)
    return found[:MAX_SENTINELS_PER_COLUMN]


def _far_side(value: float, rest: pd.Series) -> str | None:
    """'above' / 'below' if value is far outside the rest of the data, else None.

    Far = beyond SENTINEL_FENCE x IQR from the quartiles. Count columns are often
    mostly zeros, so the IQR is 0 (Q1 = Q3 = 0); then the 1st-99th percentile
    range measures the spread instead.
    """
    if rest.nunique() < 2:
        return None
    q1, q3 = rest.quantile([0.25, 0.75])
    if q3 == q1:
        q1, q3 = rest.quantile([0.01, 0.99])
    spread = q3 - q1
    if spread == 0:
        return None
    if value > q3 + SENTINEL_FENCE * spread:
        return "above"
    if value < q1 - SENTINEL_FENCE * spread:
        return "below"
    return None


def find_isolated_zero(values: pd.Series) -> list[Sentinel]:
    """A few 0s in a column whose real values are all well above 0, like age 0.

    The fence check in find_numeric_sentinels misses these: when the values are
    spread out (ages 21-85), 0 sits inside the IQR fences. Instead this looks for a
    gap: no negatives, and even the smallest non-zero value is far from 0 relative
    to the median. Genuine zeros (counts, amounts) are common or sit next to small values.
    """
    if len(values) < ZERO_MIN_VALUES or (values < 0).any():
        return []
    n_zero = int((values == 0).sum())
    positive = values[values > 0]
    if not n_zero or n_zero > ZERO_MAX_FRAC * len(values) or positive.empty:
        return []
    smallest = positive.min()
    if smallest < ZERO_GAP * positive.median():
        return []
    reason = f"0 looks impossible: every other value is at least {smallest:g}"
    return [Sentinel(0, n_zero, reason)]


def find_text_sentinels(text: pd.Series) -> list[Sentinel]:
    """Placeholder strings such as "?" or "Unknown" that mean "no value"."""
    counts = text.value_counts()
    return [
        Sentinel(value, int(count), "common placeholder for a missing value")
        for value, count in counts.items()
        if value.strip().lower() in TEXT_MISSING_CODES
    ]


def _to_numbers(present: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    """Numeric values, plus counts of any text that isn't a number (often a missing code)."""
    if pd.api.types.is_numeric_dtype(present):
        return present.astype(float), {}
    numbers = pd.to_numeric(present, errors="coerce")
    bad = present[numbers.isna()].astype(str).value_counts()
    return numbers.dropna().astype(float), {str(k): int(v) for k, v in bad.items()}


def _plain(value) -> float | int:
    """98.0 -> 98 so messages and the recipe show codes the way users write them."""
    return int(value) if float(value).is_integer() else float(value)


# ---------- issues ----------


def find_issues(p: ColumnProfile) -> list[Issue]:
    issues = []

    def add(kind, severity, message, affected=0.0):
        issues.append(Issue(p.name, kind, severity, message, affected))

    if p.n_rows and p.n_unique <= 1:
        add(
            "constant",
            Severity.HIGH,
            "at most one distinct value in the training split; drop it",
            1.0,
        )
        return issues  # nothing else about it matters

    if p.missing_frac >= 0.4:
        add("missing", Severity.HIGH, f"{p.missing_frac:.0%} missing", p.missing_frac)
    elif p.missing_frac >= 0.05:
        add("missing", Severity.MEDIUM, f"{p.missing_frac:.0%} missing", p.missing_frac)
    elif p.n_missing:
        add("missing", Severity.LOW, f"{p.n_missing} missing values", p.missing_frac)

    for s in p.sentinels:
        frac = s.count / p.n_rows
        add("sentinel", Severity.HIGH, f"{s.value!r} may mean missing: {s.reason}", frac)
    if p.sentinels:
        effective = p.missing_frac_after_codes
        if effective >= 0.4:
            add(
                "missing",
                Severity.HIGH,
                f"{effective:.0%} missing once the codes are marked",
                effective,
            )

    if p.numeric is not None:
        n = p.n_rows - p.n_missing - sum(s.count for s in p.sentinels)
        out_frac = p.numeric.n_outliers / n if n else 0.0
        if p.numeric.n_outliers:
            severity = Severity.MEDIUM if out_frac >= 0.01 else Severity.LOW
            add(
                "outliers",
                severity,
                f"{p.numeric.n_outliers} values ({out_frac:.1%}) beyond the IQR fences "
                f"[{p.numeric.lower_fence:g}, {p.numeric.upper_fence:g}]; consider capping",
                out_frac,
            )
        if abs(p.numeric.skew) > SKEW_WARN:
            add(
                "skewed",
                Severity.LOW,
                f"strongly skewed (skewness {p.numeric.skew:.1f}); consider robust scaling",
            )

    if p.categorical is not None:
        if p.n_unique > HIGH_CARDINALITY:
            add(
                "high_cardinality",
                Severity.MEDIUM,
                f"{p.n_unique} categories; one-hot encoding would add many columns",
            )
        if p.categorical.n_rare:
            add(
                "rare_categories",
                Severity.LOW,
                f"{p.categorical.n_rare} categories each cover <{RARE_CATEGORY_FRAC:.0%} of rows",
            )
    return issues
