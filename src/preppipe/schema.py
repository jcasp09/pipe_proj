"""Column type inference: numeric / categorical / datetime / ID / text.

Inference is a suggestion shown to the user for confirmation, so every result
carries a human-readable `reason`. Runs on the full dataset before the split:
it only looks at column shapes and fits nothing.
"""

import re
from dataclasses import dataclass
from enum import StrEnum

import pandas as pd


class ColumnType(StrEnum):
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    DATETIME = "datetime"
    ID = "id"
    TEXT = "text"


# Name patterns that suggest an identifier: "id", "user_id", "patient_nbr", "Unnamed: 0"
# (the last is how pandas names a saved index column with an empty header).
ID_NAME = re.compile(r"(^|_)(id|nbr)$|^id_|^unnamed: \d+$", re.IGNORECASE)

MIN_ROWS_FOR_UNIQUENESS = 20  # below this, "all values unique" says little
ID_NAME_MIN_UNIQUE_FRAC = 0.5  # an ID-named column must be mostly unique
MAX_CODE_LEVELS = 50  # an ID-named integer column with at most this many values holds codes
PARSE_FRAC = 0.9  # share of text values that must parse as numbers/dates
MAX_PLACEHOLDERS = 3  # numbers-as-text may hold a few distinct placeholders ("?", "NA")...
TEXT_MIN_MEAN_LENGTH = 30  # free text: long strings...
TEXT_MIN_UNIQUE_FRAC = 0.5  # ...that rarely repeat
NEAR_EMPTY_FRAC = 0.95  # missing share at which a column is suggested for exclusion


@dataclass
class ColumnInfo:
    name: str
    type: ColumnType
    reason: str
    n_unique: int
    missing_frac: float


def infer_schema(df: pd.DataFrame) -> dict[str, ColumnInfo]:
    """Infer a type for every column, keyed by column name."""
    return {name: infer_column(df[name]) for name in df.columns}


def infer_column(s: pd.Series) -> ColumnInfo:
    present = s.dropna()
    n_unique = present.nunique()
    col_type, reason = _infer_type(str(s.name), present, n_unique)
    missing_frac = float(s.isna().mean()) if len(s) else 0.0
    return ColumnInfo(str(s.name), col_type, reason, int(n_unique), missing_frac)


def suggest_exclusions(schema: dict[str, ColumnInfo]) -> dict[str, str]:
    """Columns we suggest dropping before analysis, mapped to the reason.

    The caller should not offer the chosen target column for exclusion.
    """
    suggestions = {}
    for name, info in schema.items():
        if info.missing_frac >= NEAR_EMPTY_FRAC:
            suggestions[name] = f"near-empty ({info.missing_frac:.0%} missing)"
        elif info.n_unique <= 1:
            suggestions[name] = "constant (one distinct value)"
        elif info.type == ColumnType.ID:
            suggestions[name] = "ID-like (no predictive meaning)"
    return suggestions


def _infer_type(name: str, present: pd.Series, n_unique: int) -> tuple[ColumnType, str]:
    """Rules are checked in order; the first match wins."""
    n = len(present)
    unique_frac = n_unique / n if n else 0.0

    if pd.api.types.is_bool_dtype(present):
        return ColumnType.CATEGORICAL, "boolean values"
    if pd.api.types.is_datetime64_any_dtype(present):
        return ColumnType.DATETIME, "already parsed as dates"
    if ID_NAME.search(name) and unique_frac >= ID_NAME_MIN_UNIQUE_FRAC:
        return ColumnType.ID, f"name looks like an ID and {unique_frac:.0%} of values are unique"
    if (
        ID_NAME.search(name)
        and pd.api.types.is_integer_dtype(present)
        and n_unique <= MAX_CODE_LEVELS
    ):
        # admission_type_id = 1, 2, 3...: each number names a category (1 = Emergency),
        # so 3 isn't "more" than 2. Treating them as numbers would imply an order.
        return ColumnType.CATEGORICAL, (
            f"integer codes: the name looks like an ID but there are only {n_unique} values"
        )

    if pd.api.types.is_numeric_dtype(present):
        if _is_row_counter(present):
            return ColumnType.ID, "consecutive unique integers (looks like a row number)"
        return ColumnType.NUMERIC, "numeric values"

    # Everything else is text-like: decide what the strings represent.
    text = present.astype(str)
    is_number = pd.to_numeric(text, errors="coerce").notna()
    if n and is_number.mean() >= PARSE_FRAC:
        # ...but many distinct non-numbers mean the column holds *codes* that mostly look
        # like numbers (ICD-9 diagnoses: "250.83", "V51", "E909"): labels, not amounts.
        n_other = text[~is_number].nunique()
        if n_other <= MAX_PLACEHOLDERS:
            return ColumnType.NUMERIC, "mostly numbers stored as text (others may be missing codes)"
        return ColumnType.CATEGORICAL, (
            f"codes that mostly look like numbers, plus {n_other} distinct non-numeric codes"
        )
    if n and _parses_as_dates(text):
        return ColumnType.DATETIME, "values parse as dates"
    if n >= MIN_ROWS_FOR_UNIQUENESS and n_unique == n and not text.str.contains(" ").any():
        return ColumnType.ID, "every value is a unique single token"
    if text.str.len().mean() >= TEXT_MIN_MEAN_LENGTH and unique_frac >= TEXT_MIN_UNIQUE_FRAC:
        return ColumnType.TEXT, "long, mostly unique strings (free text)"
    return ColumnType.CATEGORICAL, f"{n_unique} distinct text values"


def _is_row_counter(present: pd.Series) -> bool:
    """Integers like 0, 1, 2, ... or 1, 2, 3, ...: a saved row index."""
    if len(present) < MIN_ROWS_FOR_UNIQUENESS or not pd.api.types.is_integer_dtype(present):
        return False
    return bool((present.sort_values().diff().dropna() == 1).all())


# "10/03/2004", "10.03.04", "1-3-2004": two short numbers first, so day/month order is unclear
SHORT_DATE = re.compile(r"^\s*(\d{1,2})[/.\-](\d{1,2})[/.\-]\d{2,4}\b")


def parse_dates(s: pd.Series, dayfirst: bool | None = None) -> pd.Series:
    """Values as datetimes; anything that isn't a date becomes NaT.

    Used everywhere dates are read (type inference, time split, date features),
    so they all agree on what counts as a date. `dayfirst=None` detects the order
    from these values; pass a fixed choice when consistency matters (the pipeline
    does: a batch with only "01/02/2005" must be read the same way as training).
    """
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    if dayfirst is None:
        dayfirst = detect_dayfirst(s)
    parsed = pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=dayfirst)
    if not pd.api.types.is_datetime64_any_dtype(parsed):  # mixed time zones -> one zone
        parsed = pd.to_datetime(s, errors="coerce", format="mixed", dayfirst=dayfirst, utc=True)
    return parsed


def detect_dayfirst(s: pd.Series) -> bool:
    """True if dates like "31/03/2004" show the day comes first.

    pandas assumes month first, so "10/03/2004" would silently become October 3.
    Only a first number above 12 proves day-first (and a second number above 12
    proves month-first); with no proof either way, keep pandas' month-first default.
    """
    if pd.api.types.is_datetime64_any_dtype(s):
        return False
    parts = s.dropna().astype(str).str.extract(SHORT_DATE).dropna().astype(int)
    if parts.empty:
        return False
    return bool((parts[0] > 12).any() and not (parts[1] > 12).any())


def _parses_as_dates(text: pd.Series) -> bool:
    sample = text.head(1000)  # parsing is slow; a sample is enough to decide
    # The parser fills in missing parts ("May" -> May 1st this year), so only
    # strings containing a digit may count as dates.
    parsed = parse_dates(sample)
    is_date = parsed.notna() & sample.str.contains(r"\d")
    return is_date.mean() >= PARSE_FRAC
