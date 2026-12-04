"""Recipe data model and JSON (de)serialization.

A recipe says *how* to prepare each column ("impute with the median", "cap at the
99th percentile"), never the learned values themselves (CLAUDE.md rule 4). The
values are learned later, when the compiled pipeline is fit on the training split.
That's why one recipe can give both an unfitted pipeline (for CV) and a fitted one.
"""

import copy
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field

import pandas as pd
import sklearn

from preppipe.profile import DatasetProfile
from preppipe.schema import NEAR_EMPTY_FRAC, ColumnInfo, ColumnType, suggest_exclusions
from preppipe.split import SplitSettings, TaskType
from preppipe.transformers import DATE_PARTS

FORMAT_VERSION = 4  # bump when the JSON layout changes
# Older formats are still valid: each version only added optional keys.
# v2: missing_codes / valid_range; v3: split.time_column, datetime columns (date_parts);
# v4: dayfirst for datetime columns, split.target_missing_codes
READABLE_FORMATS = {1, 2, 3, 4}

NUMERIC_IMPUTE = {"mean", "median", "most_frequent", "constant"}
CATEGORICAL_IMPUTE = {"most_frequent", "constant"}
SCALERS = {"standard", "minmax", "robust"}
ENCODERS = {"onehot", "onehot_top", "ordinal"}
CLIP_SUGGEST_FRAC = 0.02  # suggest capping when at least this share is beyond the IQR fences
MISSING_CATEGORY_FRAC = 0.05  # categoricals missing this often get "(missing)" as a category
MISSING_CATEGORY = "(missing)"
RECIPE_COLUMN_TYPES = {ColumnType.NUMERIC, ColumnType.CATEGORICAL, ColumnType.DATETIME}
DEFAULT_DATE_PARTS = ["year", "month", "dayofweek"]


class RecipeError(ValueError):
    """An invalid recipe: the message says which column and what's wrong."""


@dataclass
class Clip:
    """Cap values at training-split percentiles (0-100). Rows are never dropped."""

    lower_percentile: float | None = None
    upper_percentile: float | None = None


@dataclass
class ValidRange:
    """Inclusive bounds for a numeric column. Values outside are impossible and become
    missing (e.g. age 0). These are fixed rules from the user, not learned values."""

    min: float | None = None
    max: float | None = None


@dataclass
class ColumnStep:
    """What to do with one column, applied in order:
    mark missing (codes, out-of-range) -> date parts -> clip -> impute -> scale/encode.

    Datetime columns become numeric date parts first, then are imputed/scaled like numbers.
    """

    type: ColumnType
    impute: str | None = None
    fill_value: float | str | None = None  # a user choice, only with impute="constant"
    clip: Clip | None = None  # numeric only
    scale: str | None = None  # numeric only
    encode: str | None = None  # categorical only
    missing_codes: list[float | int | str] | None = None  # e.g. [98] or ["?"] -> missing
    valid_range: ValidRange | None = None  # numeric only
    date_parts: list[str] | None = None  # datetime only (required), e.g. ["year", "month"]
    dayfirst: bool | None = None  # datetime only: True reads "10/03/2004" as 10 March

    def validate(self, name: str) -> None:
        def fail(msg: str):
            raise RecipeError(f"column {name!r}: {msg}")

        if self.type not in RECIPE_COLUMN_TYPES:
            fail(f"type {self.type!r} can't be prepared yet; drop the column instead")

        is_number = self.type in (ColumnType.NUMERIC, ColumnType.DATETIME)  # dates -> numbers
        allowed_impute = NUMERIC_IMPUTE if is_number else CATEGORICAL_IMPUTE
        if self.impute is not None and self.impute not in allowed_impute:
            fail(f"impute must be one of {sorted(allowed_impute)}, got {self.impute!r}")
        if self.impute == "constant" and self.fill_value is None:
            fail("impute='constant' needs a fill_value")
        if self.fill_value is not None and self.impute != "constant":
            fail("fill_value is only used with impute='constant'")

        if self.missing_codes is not None:
            _validate_codes(self.missing_codes, fail)

        if self.type == ColumnType.DATETIME:
            parts = self.date_parts
            if not parts or not set(parts) <= set(DATE_PARTS) or len(set(parts)) != len(parts):
                fail(f"date_parts must list some of {list(DATE_PARTS)} once each, got {parts}")
            if self.clip is not None or self.encode is not None or self.valid_range is not None:
                fail("datetime columns take date_parts, impute and scale only")
            if self.scale is not None and self.scale not in SCALERS:
                fail(f"scale must be one of {sorted(SCALERS)}, got {self.scale!r}")
            if self.dayfirst is not None and not isinstance(self.dayfirst, bool):
                fail(f"dayfirst must be true or false, got {self.dayfirst!r}")
            return
        if self.date_parts is not None or self.dayfirst is not None:
            fail("date_parts and dayfirst are only for datetime columns")

        if self.type == ColumnType.NUMERIC:
            if self.valid_range is not None:
                _validate_range(self.valid_range, fail)
            if self.encode is not None:
                fail("numeric columns can't be encoded")
            if self.scale is not None and self.scale not in SCALERS:
                fail(f"scale must be one of {sorted(SCALERS)}, got {self.scale!r}")
            if self.clip is not None:
                _validate_clip(self.clip, fail)
        else:
            if self.clip is not None or self.scale is not None:
                fail("categorical columns can't be clipped or scaled")
            if self.valid_range is not None:
                fail("valid_range is for numeric columns; use missing_codes instead")
            if self.encode is not None and self.encode not in ENCODERS:
                fail(f"encode must be one of {sorted(ENCODERS)}, got {self.encode!r}")


@dataclass
class Recipe:
    columns: dict[str, ColumnStep]
    target: str | None = None
    task: TaskType | None = None
    drop: dict[str, str] = field(default_factory=dict)  # column -> reason
    split: SplitSettings = field(default_factory=SplitSettings)

    def __post_init__(self):
        self.validate()

    def validate(self) -> None:
        """Runs on creation and again on export, so edits made after creation are checked."""
        if not self.columns:
            raise RecipeError("a recipe needs at least one feature column")
        if (self.target is None) != (self.task is None):
            raise RecipeError("target and task must be given together")
        if self.target is not None and (self.target in self.columns or self.target in self.drop):
            raise RecipeError(f"target {self.target!r} can't also be a feature or dropped")
        both = set(self.columns) & set(self.drop)
        if both:
            raise RecipeError(f"columns both kept and dropped: {sorted(both)}")
        for name, step in self.columns.items():
            step.validate(name)

    @property
    def recipe_id(self) -> str:
        """Short hash of the content: same strategies -> same ID, any change -> new ID."""
        canonical = json.dumps(self._content(), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]

    def to_dict(self) -> dict:
        self.validate()
        return {
            "format_version": FORMAT_VERSION,
            "recipe_id": self.recipe_id,
            "sklearn_version": sklearn.__version__,
            **self._content(),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "Recipe":
        _check_keys(d, RECIPE_KEYS, "recipe")
        if d.get("format_version") not in READABLE_FORMATS:
            raise RecipeError(f"unsupported recipe format_version {d.get('format_version')!r}")
        _check_keys(d.get("split", {}), SPLIT_KEYS, "split")
        return cls(
            columns={name: _step_from_dict(name, s) for name, s in d["columns"].items()},
            target=d.get("target"),
            task=TaskType(d["task"]) if d.get("task") else None,
            drop=dict(d.get("drop", {})),
            split=SplitSettings(**d.get("split", {})),
        )

    @classmethod
    def from_json(cls, text: str) -> "Recipe":
        return cls.from_dict(json.loads(text))

    def _content(self) -> dict:
        """Everything that defines the recipe (no metadata like versions or the ID)."""
        return {
            "target": self.target,
            "task": self.task,
            "split": asdict(self.split),
            "drop": self.drop,
            "columns": {name: _step_to_dict(step) for name, step in self.columns.items()},
        }


def default_recipe(
    schema: dict[str, ColumnInfo],
    target: str | None = None,
    task: TaskType | None = None,
    split: SplitSettings | None = None,
) -> Recipe:
    """Smart defaults: impute + scale numerics, impute + one-hot encode categoricals.

    Imputation is on even for columns without missing values: new data passed
    through the fitted pipeline later may have gaps that the training split didn't.
    """
    drop = {name: reason for name, reason in suggest_exclusions(schema).items() if name != target}
    columns = {}
    for name, info in schema.items():
        if name == target or name in drop:
            continue
        if info.type == ColumnType.NUMERIC:
            columns[name] = ColumnStep(ColumnType.NUMERIC, impute="median", scale="standard")
        elif info.type == ColumnType.CATEGORICAL:
            columns[name] = ColumnStep(
                ColumnType.CATEGORICAL, impute="most_frequent", encode="onehot"
            )
        elif info.type == ColumnType.DATETIME:
            columns[name] = ColumnStep(
                ColumnType.DATETIME,
                date_parts=list(DEFAULT_DATE_PARTS),
                impute="median",
                scale="standard",
            )
        else:
            drop[name] = f"{info.type} columns are not handled yet"
    return Recipe(columns, target=target, task=task, drop=drop, split=split or SplitSettings())


# ---------- (de)serialization helpers ----------

RECIPE_KEYS = {"format_version", "recipe_id", "sklearn_version", "target", "task", "split",
               "drop", "columns"}  # fmt: skip
SPLIT_KEYS = {"test_size", "seed", "stratify", "time_column", "target_missing_codes"}
STEP_KEYS = {"type", "impute", "fill_value", "clip", "scale", "encode", "missing_codes",
             "valid_range", "date_parts", "dayfirst"}  # fmt: skip
CLIP_KEYS = {"lower_percentile", "upper_percentile"}
RANGE_KEYS = {"min", "max"}


def _step_to_dict(step: ColumnStep) -> dict:
    """Leave out unset options so the JSON stays short and readable."""
    d = {key: value for key, value in asdict(step).items() if value is not None}
    for nested in ("clip", "valid_range"):
        if nested in d:
            d[nested] = {key: value for key, value in d[nested].items() if value is not None}
    return d


def _step_from_dict(name: str, d: dict) -> ColumnStep:
    _check_keys(d, STEP_KEYS, f"column {name!r}")
    clip = d.get("clip")
    if clip is not None:
        _check_keys(clip, CLIP_KEYS, f"column {name!r} clip")
        clip = Clip(**clip)
    valid_range = d.get("valid_range")
    if valid_range is not None:
        _check_keys(valid_range, RANGE_KEYS, f"column {name!r} valid_range")
        valid_range = ValidRange(**valid_range)
    return ColumnStep(
        **{**d, "type": ColumnType(d["type"]), "clip": clip, "valid_range": valid_range}
    )


def _check_keys(d: dict, allowed: set[str], where: str) -> None:
    unknown = set(d) - allowed
    if unknown:
        raise RecipeError(
            f"unknown key(s) {sorted(unknown)} in {where}. A recipe stores strategies "
            "(e.g. 'impute': 'median'), never learned values."
        )


def _validate_clip(clip: Clip, fail) -> None:
    low, high = clip.lower_percentile, clip.upper_percentile
    if low is None and high is None:
        fail("clip needs a lower_percentile, an upper_percentile, or both")
    for p in (low, high):
        if p is not None and not 0 < p < 100:
            fail(f"clip percentiles must be between 0 and 100, got {p}")
    if low is not None and high is not None and low >= high:
        fail(f"clip lower_percentile ({low}) must be below upper_percentile ({high})")


def _validate_codes(codes, fail) -> None:
    if not isinstance(codes, list) or not codes:
        fail("missing_codes must be a non-empty list, e.g. [98] or ['?']")
    for code in codes:
        # bool is a subclass of int, but True/False as a "missing code" is almost surely a mistake
        if isinstance(code, bool) or not isinstance(code, (int, float, str)):
            fail(f"missing codes must be numbers or text, got {code!r}")
        if isinstance(code, float) and math.isnan(code):
            fail("NaN is already missing; it can't be a missing code")
        if isinstance(code, str) and not code.strip():
            fail("an empty missing code is already read as missing")
    if len(set(codes)) != len(codes):
        fail(f"duplicate missing codes in {codes}")


def _validate_range(valid_range: ValidRange, fail) -> None:
    low, high = valid_range.min, valid_range.max
    if low is None and high is None:
        fail("valid_range needs a min, a max, or both")
    if low is not None and high is not None and low > high:
        fail(f"valid_range min ({low}) must not be above max ({high})")


# ---------- smart defaults from the profile ----------


def refine_with_profile(recipe: Recipe, profile: DatasetProfile) -> Recipe:
    """Adjust default strategies using what the training-split profile found.

    - missing codes     -> mark them missing (-999, 98, "?", an impossible 0, ...)
    - dates with times  -> add the hour to the date parts
    - day-first dates   -> read them day-first ("10/03/2004" is 10 March)
    - outliers (>=2%)   -> cap at the 1st/99th percentile on the side(s) that have them
    - strongly skewed   -> robust scaling instead of standard
    - many categories   -> one-hot for the 20 most frequent, the rest share one column
                           (avoids hundreds of columns; ordinal codes like 0..700 would
                           give the categories a fake order that linear models believe)
    - constant in train -> drop
    - near-empty once codes are marked (>=95%) -> drop
    - categorical often missing (>=5%) -> "(missing)" as its own category instead of
      the most frequent one: whether a value was recorded is often informative
      (no A1C test done), and filling half a column with one value hides that

    Returns a new recipe; the input is not changed. The user can still edit everything.
    """
    recipe = copy.deepcopy(recipe)
    kinds: dict[str, set[str]] = {}
    for issue in profile.issues:
        # A few points beyond the IQR fences are normal (~0.7% for Gaussian data, more
        # in small samples), so only suggest capping well above that.
        if issue.kind == "outliers" and issue.affected_frac < CLIP_SUGGEST_FRAC:
            continue
        kinds.setdefault(issue.column, set()).add(issue.kind)

    for name in list(recipe.columns):
        step, found = recipe.columns[name], kinds.get(name, set())
        column = profile.columns.get(name)
        if "constant" in found:
            del recipe.columns[name]
            recipe.drop[name] = "constant in the training split"
            continue
        if column is not None and column.missing_frac_after_codes >= NEAR_EMPTY_FRAC:
            del recipe.columns[name]
            recipe.drop[name] = (
                f"{column.missing_frac_after_codes:.0%} missing once codes are marked"
            )
            continue
        if column is not None and column.sentinels:
            codes = [s.value.strip() if isinstance(s.value, str) else s.value
                     for s in column.sentinels]  # fmt: skip
            step.missing_codes = list(dict.fromkeys(codes))  # " ? " and "?" -> one code
        dates = column.datetime if column else None
        if step.date_parts is not None and dates is not None and dates.has_time:
            if "hour" not in step.date_parts:
                step.date_parts.append("hour")
        if step.date_parts is not None and dates is not None and dates.dayfirst:
            step.dayfirst = True
        stats = column.numeric if column else None
        if step.type == ColumnType.NUMERIC and stats is not None:
            if "outliers" in found:
                low = 1 if stats.min < stats.lower_fence else None
                high = 99 if stats.max > stats.upper_fence else None
                if low is not None or high is not None:
                    step.clip = Clip(lower_percentile=low, upper_percentile=high)
            if "skewed" in found and step.scale is not None:
                step.scale = "robust"
        if step.type == ColumnType.CATEGORICAL and "high_cardinality" in found:
            step.encode = "onehot_top"
        if (
            step.type == ColumnType.CATEGORICAL
            and step.impute == "most_frequent"
            and column is not None
            and column.missing_frac_after_codes >= MISSING_CATEGORY_FRAC
        ):
            step.impute, step.fill_value = "constant", MISSING_CATEGORY
    recipe.validate()
    return recipe


# ---------- editable table (one row per column), used by the UI ----------

TABLE_COLUMNS = ["column", "keep", "type", "date_parts", "impute", "fill_value", "clip_lower",
                 "clip_upper", "scale", "encode"]  # fmt: skip


def steps_table(recipe: Recipe) -> pd.DataFrame:
    """The recipe's column steps as a flat table the user can edit."""
    rows = []
    for name, step in recipe.columns.items():
        clip = step.clip or Clip()
        rows.append(
            {
                "column": name,
                "keep": True,
                "type": str(step.type),
                "date_parts": ", ".join(step.date_parts) if step.date_parts else None,
                "impute": step.impute,
                "fill_value": None if step.fill_value is None else str(step.fill_value),
                "clip_lower": clip.lower_percentile,
                "clip_upper": clip.upper_percentile,
                "scale": step.scale,
                "encode": step.encode,
            }
        )
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def apply_steps_table(recipe: Recipe, table: pd.DataFrame) -> Recipe:
    """Build a new recipe from an edited table. Raises RecipeError if a choice is invalid."""
    columns, drop = {}, dict(recipe.drop)
    for row in table.to_dict("records"):
        row = {key: (None if _is_blank(value) else value) for key, value in row.items()}
        name = row["column"]
        if not row["keep"]:
            drop[name] = "dropped by user"
            continue
        col_type = ColumnType(row["type"])
        low, high = row["clip_lower"], row["clip_upper"]
        fill = row["fill_value"]
        if fill is not None and col_type == ColumnType.NUMERIC:
            try:
                fill = float(fill)
            except ValueError:
                raise RecipeError(f"column {name!r}: fill_value must be a number") from None
        before = recipe.columns[name]
        parts = row["date_parts"]
        if col_type == ColumnType.DATETIME:
            parts = [p.strip() for p in str(parts or "").split(",") if p.strip()]
        columns[name] = ColumnStep(
            type=col_type,
            date_parts=parts,
            dayfirst=before.dayfirst,  # decided from the profile, not edited in this table
            impute=row["impute"],
            fill_value=fill,
            clip=None if low is None and high is None else Clip(low, high),
            scale=row["scale"],
            encode=row["encode"],
            # Set in the stateless-fixes table, not this one: carry them over unchanged.
            missing_codes=copy.deepcopy(before.missing_codes),
            valid_range=copy.deepcopy(before.valid_range),
        )
    return Recipe(columns, recipe.target, recipe.task, drop, copy.deepcopy(recipe.split))


# ---------- stateless fixes table (missing codes, valid ranges), used by the UI ----------

FIXES_COLUMNS = ["column", "type", "missing_codes", "valid_min", "valid_max"]


def fixes_table(recipe: Recipe) -> pd.DataFrame:
    """One row per column; missing codes as comma-separated text, e.g. "98, ?"."""
    rows = []
    for name, step in recipe.columns.items():
        valid = step.valid_range or ValidRange()
        rows.append(
            {
                "column": name,
                "type": str(step.type),
                "missing_codes": ", ".join(str(c) for c in step.missing_codes or []),
                "valid_min": valid.min,
                "valid_max": valid.max,
            }
        )
    return pd.DataFrame(rows, columns=FIXES_COLUMNS)


def apply_fixes_table(recipe: Recipe, table: pd.DataFrame) -> Recipe:
    """A new recipe with the table's missing codes and valid ranges. Raises RecipeError."""
    recipe = copy.deepcopy(recipe)
    for row in table.to_dict("records"):
        row = {key: (None if _is_blank(value) else value) for key, value in row.items()}
        step = recipe.columns[row["column"]]
        step.missing_codes = parse_codes(row["missing_codes"] or "", step.type)
        low, high = row["valid_min"], row["valid_max"]
        step.valid_range = None if low is None and high is None else ValidRange(low, high)
    recipe.validate()
    return recipe


def parse_codes(text: str, col_type: ColumnType) -> list[float | int | str] | None:
    """ "98, -999, ?" -> [98, -999, "?"]. Numbers stay numbers in numeric columns;
    in categorical columns every code is text (the marker matches "96" and 96 alike)."""
    codes = []
    for token in (part.strip() for part in str(text).split(",")):
        if not token:
            continue
        if col_type == ColumnType.NUMERIC:
            try:
                number = float(token)
                token = int(number) if number.is_integer() else number
            except ValueError:
                pass  # text in a numeric column, e.g. "?"
        if token not in codes:
            codes.append(token)
    return codes or None


def _is_blank(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or value == ""
