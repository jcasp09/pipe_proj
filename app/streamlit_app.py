"""Streamlit UI. Run with: uv run streamlit run app/streamlit_app.py

How Streamlit works: the whole script reruns from top to bottom after every click.
Anything that must survive a rerun (the loaded data, the split, ...) lives in
st.session_state. This file only does UI; all logic comes from preppipe.

Each stage is shown only once the stage before it is done. Expensive results
are stored together with a *key* describing the settings they came from; when
a setting changes, the key no longer matches and the stale result is ignored.
That's what keeps e.g. the profile from silently describing an old split.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from preppipe.compiler import apply_stateless_fixes, count_marked_missing
from preppipe.correlation import CorrelationReport, correlation_report
from preppipe.export import build_exports, zip_exports
from preppipe.impact import MAX_ROWS as IMPACT_MAX_ROWS
from preppipe.impact import ImpactResult, impact_check
from preppipe.io import CANDIDATE_DELIMITERS, load_csv_bytes
from preppipe.profile import DatasetProfile, profile_dataset
from preppipe.recipe import (
    RecipeError,
    apply_fixes_table,
    apply_steps_table,
    default_recipe,
    fixes_table,
    refine_with_profile,
    steps_table,
)
from preppipe.schema import ColumnInfo, ColumnType, infer_schema, suggest_exclusions
from preppipe.split import SplitSettings, TaskType, analyze_target, split_data
from preppipe.synthetic import INJECTED, make_synthetic

st.set_page_config(page_title="PrepPipe", layout="wide")
state = st.session_state

DELIMITER_LABELS = {",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe"}


def main():
    st.title("PrepPipe")
    st.caption("Clean and explore a tabular dataset, then export a leakage-safe sklearn pipeline.")

    data = load_stage()
    if data is None:
        return
    schema = types_stage(data)
    target, task, target_codes = target_stage(data, schema)
    schema = exclusions_stage(schema, target)
    split = split_stage(data, schema, target, task, target_codes)
    if split is None:
        return
    profile = profile_stage(split, schema, target)
    base = fixes_stage(split, schema, profile)
    if base is None:
        return
    correlation_stage(split, base)
    recipe = recipe_stage(base)
    if recipe is not None:
        impact_stage(split, recipe)
        export_stage(split, recipe)


# ---------- Stage 1: load & set up (full dataset, nothing is fit) ----------


def load_stage() -> pd.DataFrame | None:
    st.header("1. Load data")
    left, right = st.columns([3, 1])
    upload = left.file_uploader("Upload a CSV file", type=["csv"], key="upload")
    if right.button("Use the sample dataset", key="use_sample"):
        state.source = ("sample", None)
    if upload is not None and state.get("source", (None, None))[1] != upload.file_id:
        state.source = ("upload", upload.file_id)

    source = state.get("source")
    if source is None:
        st.info("Upload a CSV, or try the built-in sample dataset.")
        return None

    if source[0] == "sample":
        df = make_synthetic()
        st.success(f"Sample dataset: {len(df):,} rows, {df.shape[1]} columns.")
        with st.expander("Problems injected into the sample"):
            st.table(pd.DataFrame(INJECTED.items(), columns=["column", "problem"]))
    else:
        if upload is None:  # the file was removed from the uploader
            del state.source
            st.rerun()
        df = load_upload(upload)
        if df is None:
            return None

    st.dataframe(df.head(20), width="stretch")
    return df


def load_upload(upload) -> pd.DataFrame | None:
    """Load with detection, then let the user correct the header/delimiter guess."""
    data = upload.getvalue()
    detected = load_csv_bytes(data, upload.name)
    with st.expander("Loading options (detected automatically)"):
        delimiter = st.selectbox(
            "Delimiter",
            CANDIDATE_DELIMITERS,
            index=CANDIDATE_DELIMITERS.index(detected.delimiter),
            format_func=lambda d: DELIMITER_LABELS.get(d, d),
            key="delimiter",
        )
        has_header = st.checkbox(
            "First row is a header", value=detected.has_header, key="has_header"
        )
        decimal = st.selectbox(
            "Decimal separator", [".", ","], index=[".", ","].index(detected.decimal), key="decimal"
        )
    try:
        result = load_csv_bytes(
            data, upload.name, delimiter=delimiter, has_header=has_header, decimal=decimal
        )
    except Exception as e:  # show any parsing problem instead of crashing the app
        st.error(f"Could not read the file with these options: {e}")
        return None
    msg = f"{upload.name}: {len(result.df):,} rows, {result.df.shape[1]} columns."
    if result.n_empty_rows:
        msg += f" {result.n_empty_rows:,} completely empty rows were skipped."
    st.success(msg)
    return result.df


def types_stage(df: pd.DataFrame) -> dict[str, ColumnInfo]:
    st.header("2. Column types")
    schema = infer_schema(df)
    table = pd.DataFrame(
        [{"column": c.name, "type": str(c.type), "reason": c.reason} for c in schema.values()]
    )
    st.caption("Inferred from the data. Change a type if it's wrong.")
    edited = st.data_editor(
        table,
        column_config={
            "type": st.column_config.SelectboxColumn(options=[str(t) for t in ColumnType]),
        },
        disabled=["column", "reason"],
        hide_index=True,
        width="stretch",
        key="types_editor",
    )
    for row in edited.to_dict("records"):
        info = schema[row["column"]]
        if row["type"] and row["type"] != info.type:
            info.type, info.reason = ColumnType(row["type"]), "set by user"
    return schema


def target_stage(df, schema) -> tuple[str | None, TaskType | None, list]:
    st.header("3. Target")
    options = ["(no target)", *df.columns]
    choice = st.selectbox("Target column (what you want to predict)", options, key="target")
    if choice == "(no target)":
        st.caption("Without a target the split is random and nothing is stratified.")
        return None, None, []

    try:
        info = analyze_target(df[choice])
    except ValueError as e:
        st.error(str(e))
        st.stop()
    tasks = list(TaskType)
    task = TaskType(
        st.radio(
            f"Task type (detected: {info.task} - {info.reason})",
            [str(t) for t in tasks],
            index=tasks.index(info.task),
            horizontal=True,
            key="task",
        )
    )
    for warning in info.warnings:
        st.warning(warning)
    codes = []
    if info.missing_codes and st.checkbox(
        f"Treat {info.missing_codes} in the target as missing (drop those rows)",
        value=True,
        key="target_codes",
    ):
        codes = info.missing_codes
    if task == TaskType.CLASSIFICATION:
        labels = df[choice][~df[choice].isin(codes)]
        counts = labels.value_counts().rename_axis("class").reset_index(name="rows")
        fig = px.bar(counts, x="class", y="rows", height=250)
        fig.update_xaxes(type="category")  # 0/1 labels are classes, not numbers
        st.plotly_chart(fig, width="stretch")
    return choice, task, codes


def exclusions_stage(schema, target) -> dict[str, ColumnInfo]:
    st.header("4. Excluded columns")
    suggested = {k: v for k, v in suggest_exclusions(schema).items() if k != target}
    candidates = [name for name in schema if name != target]
    excluded = st.multiselect(
        "Columns to leave out (ID-like, constant and near-empty columns are suggested)",
        candidates,
        default=[name for name in suggested if name in candidates],
        key="excluded",
    )
    for name in excluded:
        st.caption(f"`{name}`: {suggested.get(name, 'excluded by user')}")
    return {name: info for name, info in schema.items() if name not in excluded}


# ---------- Stage 2: split once, lock away the test set ----------


def split_stage(df, schema, target, task, target_codes):
    st.header("5. Train/test split")
    date_columns = [n for n, c in schema.items() if c.type == ColumnType.DATETIME and n != target]
    time_choice = st.selectbox(
        "Split by time (optional)",
        ["(random split)", *date_columns],
        key="time_column",
        help="Use when the model will predict data that arrives later: the latest rows "
        "become the test set, so the test score reflects predicting the future.",
    )
    time_column = None if time_choice == "(random split)" else time_choice

    a, b, c = st.columns(3)
    test_pct = a.slider("Test size (%)", 5, 50, 20, step=5, key="test_pct")
    seed = int(
        b.number_input(
            "Random seed", value=42, step=1, key="seed", disabled=time_column is not None
        )
    )
    can_stratify = task == TaskType.CLASSIFICATION and time_column is None
    stratify = c.checkbox(
        "Stratify by target", value=can_stratify, disabled=not can_stratify, key="stratify"
    )
    settings = SplitSettings(
        test_size=test_pct / 100,
        seed=seed,
        stratify=stratify and can_stratify,
        time_column=time_column,
        target_missing_codes=target_codes or None,
    )

    # Everything the split (and all later stages) depends on.
    key = (state.get("source"), target, task, tuple(schema), tuple(c.type for c in schema.values()),
           settings.test_size, settings.seed, settings.stratify, settings.time_column,
           tuple(target_codes))  # fmt: skip

    if st.button("Split", type="primary", key="do_split"):
        try:
            state.split = (key, split_data(df, target, settings, task))
            state.split_number = state.get("split_number", 0) + 1  # identifies this split
        except (ValueError, KeyError) as e:
            st.error(str(e))
            return None

    stored = state.get("split")
    if stored is None:
        st.info("Choose the split settings and click **Split**. Everything after this uses the "
                "training split only; the test set is locked away.")  # fmt: skip
        return None
    if stored[0] != key:
        st.warning("Settings above changed since the last split. Click **Split** again.")
        return None

    split = stored[1]
    msg = f"Train: {len(split.train):,} rows · Test: {len(split.test):,} rows (locked away)"
    if split.stratified:
        msg += " · stratified"
    if split.time_cutoff is not None:
        msg += f" · by time: test starts at {split.time_cutoff}"
    if split.n_dropped_missing_time:
        msg += f" · {split.n_dropped_missing_time} rows without a usable date dropped"
    if split.n_dropped_missing_target:
        msg += f" · {split.n_dropped_missing_target} rows without a target (or coded) dropped"
    st.success(msg)
    return split


# ---------- Stage 3: analyze (training split only) ----------


def profile_stage(split, schema, target) -> DatasetProfile:
    st.header("6. Profile (training split)")
    profile = cached(
        ("profile", state.split_number), lambda: profile_dataset(split.train, schema, target)
    )

    issues = pd.DataFrame(
        [
            {"severity": i.severity.name, "column": i.column, "issue": i.kind, "detail": i.message}
            for i in profile.issues
        ]
    )
    tab_issues, tab_numeric, tab_categorical, tab_dates, tab_plot = st.tabs(
        ["Issues", "Numeric columns", "Categorical columns", "Date columns", "Distribution"]
    )
    with tab_issues:
        if issues.empty:
            st.success("No issues found.")
        else:
            st.dataframe(issues, hide_index=True, width="stretch")
            if (issues["issue"] == "sentinel").any():
                st.caption("Suspected missing codes are left out of the stats below and "
                           "pre-filled in step 7 to become missing values.")  # fmt: skip
    with tab_numeric:
        st.dataframe(numeric_table(profile), width="stretch")
    with tab_categorical:
        st.dataframe(categorical_table(profile), width="stretch")
    with tab_dates:
        st.dataframe(datetime_table(profile), width="stretch")
    with tab_plot:
        column = st.selectbox("Column", list(profile.columns), key="plot_column")
        if column:
            fig = px.histogram(split.train, x=column, color=target if target else None)
            st.plotly_chart(fig, width="stretch")
    return profile


def numeric_table(profile: DatasetProfile) -> pd.DataFrame:
    rows = []
    for p in profile.columns.values():
        if p.numeric is None:
            continue
        s = p.numeric
        rows.append(
            {
                "column": p.name,
                "missing %": 100 * p.missing_frac,
                "mean": s.mean,
                "std": s.std,
                "min": s.min,
                **{f"p{k}": v for k, v in s.percentiles.items()},
                "max": s.max,
                "skew": s.skew,
                "outliers": s.n_outliers,
            }  # fmt: skip
        )
    return pd.DataFrame(rows).set_index("column").round(3) if rows else pd.DataFrame()


def datetime_table(profile: DatasetProfile) -> pd.DataFrame:
    rows = [
        {
            "column": p.name,
            "missing %": round(100 * p.missing_frac, 1),
            "from": p.datetime.min,
            "to": p.datetime.max,
            "has time of day": p.datetime.has_time,
        }
        for p in profile.columns.values()
        if p.datetime is not None
    ]
    return pd.DataFrame(rows).set_index("column") if rows else pd.DataFrame()


def categorical_table(profile: DatasetProfile) -> pd.DataFrame:
    rows = []
    for p in profile.columns.values():
        if p.categorical is None:
            continue
        top = ", ".join(f"{k} ({v})" for k, v in list(p.categorical.top_values.items())[:5])
        rows.append(
            {
                "column": p.name,
                "missing %": round(100 * p.missing_frac, 1),
                "categories": p.n_unique,
                "rare": p.categorical.n_rare,
                "top values": top,
            }  # fmt: skip
        )
    return pd.DataFrame(rows).set_index("column") if rows else pd.DataFrame()


# ---------- Stage 4: clean (per-column strategies) ----------


def fixes_stage(split, schema, profile):
    st.header("7. Stateless fixes")
    st.caption(
        "Values that mean *missing* become missing before anything else runs, so no later "
        "step learns from them, and the imputer then fills them. These are fixed rules "
        "(nothing is learned), so they apply the same way to the test set and to new data. "
        "Missing codes come pre-filled from the profile; remove any that are real values."
    )
    base = refine_with_profile(default_recipe(schema, split.target, split.task, split.settings),
                               profile)  # fmt: skip
    edited = st.data_editor(
        fixes_table(base),
        column_config={
            "missing_codes": st.column_config.TextColumn(
                "missing codes", help='Comma-separated, e.g. "98, -999" or "?, unknown"'
            ),
            "valid_min": st.column_config.NumberColumn(
                "valid min", help="Numeric only. Values below this are impossible -> missing"
            ),
            "valid_max": st.column_config.NumberColumn(
                "valid max", help="Numeric only. Values above this are impossible -> missing"
            ),
        },
        disabled=["column", "type"],
        hide_index=True,
        width="stretch",
        key=f"fixes_editor_{state.split_number}",
    )
    try:
        fixed = apply_fixes_table(base, edited)
    except RecipeError as e:
        st.error(str(e))
        return None
    try:
        marked = count_marked_missing(fixed, split.train)
    except ValueError as e:  # e.g. text left in a numeric column
        st.error(str(e))
        return None
    if marked:
        n = len(split.train)
        summary = ", ".join(f"`{col}`: {k:,} ({k / n:.1%})" for col, k in marked.items())
        st.info(f"Values that become missing in the training split: {summary}")
    return fixed


# Sequential blue ramp (light -> dark) for 0-1 strengths; the light end means "unrelated".
STRENGTH_SCALE = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
BAR_COLOR = "#257de0"


def correlation_stage(split, base):
    st.header("8. Correlation (training split)")
    st.caption(
        "Strength from 0 (unrelated) to 1 (one decides the other), computed after the "
        "stateless fixes. Measures: Spearman for two numeric columns, correlation ratio for "
        "numeric vs categorical, Cramér's V for two categoricals."
    )
    types = {name: step.type for name, step in base.columns.items()}
    report: CorrelationReport = cached(
        ("correlation", state.split_number, base.recipe_id),
        lambda: correlation_report(
            apply_stateless_fixes(base, split.train), types, split.target, split.task
        ),
    )
    if len(split.train) > report.n_rows_used:
        st.caption(f"Estimated on a random sample of {report.n_rows_used:,} training rows.")

    for issue in report.issues:
        text = f"**{issue.kind}** · `{issue.column}`: {issue.message}"
        (st.error if issue.kind == "leakage" else st.warning)(text)
    if report.issues:
        st.caption("To drop a column, untick *keep* for it in the recipe below.")

    tab_names = ["With target", "Between features"] if report.target else ["Between features"]
    tabs = st.tabs(tab_names)
    if report.target:
        with tabs[0]:
            target_chart(report, split.target)
    with tabs[-1]:
        matrix_chart(report)


def target_chart(report: CorrelationReport, target: str):
    rows = pd.DataFrame(
        [
            {
                "feature": t.column,
                "strength": t.strength,
                "measure": str(t.measure),
                "direction": "" if t.direction is None else ("+" if t.direction > 0 else "-"),
            }
            for t in report.target
        ]
    )
    fig = px.bar(
        rows.iloc[::-1],  # plotly draws the first bar at the bottom; strongest goes on top
        x="strength",
        y="feature",
        orientation="h",
        hover_data={"measure": True, "direction": True, "strength": ":.3f"},
        height=90 + 36 * len(rows),  # a fixed height per bar, so few bars aren't squashed
    )
    fig.update_traces(marker_color=BAR_COLOR)
    fig.update_xaxes(range=[0, 1], title=f"strength of association with {target!r} (0-1)")
    fig.update_yaxes(title=None, automargin=True)  # room for long column names
    fig.update_layout(margin={"t": 10, "l": 10})
    st.plotly_chart(fig, width="stretch")
    with st.expander("Table"):
        st.dataframe(rows.round(3), hide_index=True, width="stretch")


def matrix_chart(report: CorrelationReport):
    if len(report.matrix) < 2:
        st.info("Need at least two feature columns.")
        return
    # The diagonal (each column with itself) is always 1 and says nothing; blank it so
    # the color scale is spent on the pairs that matter.
    matrix = report.matrix.mask(np.eye(len(report.matrix), dtype=bool))
    fig = px.imshow(
        matrix,
        zmin=0,
        zmax=1,
        color_continuous_scale=STRENGTH_SCALE,
        text_auto=".2f" if len(report.matrix) <= 15 else False,  # labels only when readable
        aspect="auto",
        height=max(300, 32 * len(report.matrix) + 120),
    )
    fig.update_layout(coloraxis_colorbar_title="strength", margin={"t": 10, "l": 10})
    fig.update_yaxes(automargin=True)
    st.plotly_chart(fig, width="stretch")


def recipe_stage(base):
    st.header("9. Cleaning recipe")
    st.caption(
        "Defaults come from the profile. Each row says *how* to prepare a column; the values "
        "(medians, caps, categories) are learned from the training split when the pipeline is fit."
    )
    edited = st.data_editor(
        steps_table(base),
        column_config={
            "keep": st.column_config.CheckboxColumn(),
            "date_parts": st.column_config.TextColumn(
                "date parts",
                help="Datetime columns only. Comma-separated, any of: "
                "year, month, day, dayofweek (0 = Monday), hour",
            ),
            "impute": st.column_config.SelectboxColumn(
                options=["mean", "median", "most_frequent", "constant"]
            ),
            "fill_value": st.column_config.TextColumn(help="Only used with impute = constant"),
            "clip_lower": st.column_config.NumberColumn("clip lower %", min_value=0, max_value=100),
            "clip_upper": st.column_config.NumberColumn("clip upper %", min_value=0, max_value=100),
            "scale": st.column_config.SelectboxColumn(options=["standard", "minmax", "robust"]),
            "encode": st.column_config.SelectboxColumn(
                options=["onehot", "onehot_top", "ordinal"],
                help="onehot_top: one column for each of the 20 most frequent categories, "
                "plus one shared by the rest. ordinal: one integer per category (fine for "
                "tree models; linear models read the arbitrary order as meaningful).",
            ),
        },
        disabled=["column", "type"],
        hide_index=True,
        width="stretch",
        key=f"steps_editor_{state.split_number}",  # new split: fresh editor
    )
    try:
        recipe = apply_steps_table(base, edited)
    except RecipeError as e:
        st.error(str(e))
        return None
    if recipe.drop:
        with st.expander(f"Dropped columns ({len(recipe.drop)})"):
            st.table(pd.DataFrame(recipe.drop.items(), columns=["column", "reason"]))
    with st.expander("recipe.json"):
        st.code(recipe.to_json(), language="json")
    return recipe


def impact_stage(split, recipe):
    st.header("10. Impact check")
    if recipe.target is None:
        st.info("The impact check compares model scores, so it needs a target.")
        return
    st.caption(
        "Does the cleaning help a model? A simple baseline model is cross-validated on the "
        "training split twice: once with only the minimum preparation needed to run (codes "
        "like -200 or 98 left in, no capping, dates left out), once with this recipe's "
        "pipeline. Same columns, folds and model, so the difference comes from the "
        "preparation. The pipeline is refit inside every fold, and the test set stays unused."
    )
    key = (state.split_number, recipe.recipe_id)
    stored = state.get("_impact")
    if st.button("Run impact check", key="run_impact"):
        rows = min(len(split.train), IMPACT_MAX_ROWS)
        with st.spinner(f"Cross-validating on {rows:,} training rows..."):
            stored = state["_impact"] = (key, impact_check(recipe, split.train))
    if stored is None or stored[0] != key:
        return  # not run yet, or run for an older recipe/split
    result: ImpactResult = stored[1]

    left, right = st.columns(2)
    left.metric(f"Raw: {result.metric_name}", f"{result.raw:.3f}")
    right.metric(
        f"Cleaned: {result.metric_name}", f"{result.clean:.3f}", delta=f"{result.gain:+.3f}"
    )
    st.caption(
        f"{result.model}, {len(result.raw_scores)}-fold {result.cv}, "
        f"{result.n_rows_used:,} training rows. A linear model is used on purpose: it's "
        "sensitive to data quality, so it shows what the cleaning changes (tree models "
        "would usually show a smaller gap)."
    )
    folds = pd.DataFrame(
        {"raw": result.raw_scores, "cleaned": result.clean_scores},
        index=pd.RangeIndex(1, len(result.raw_scores) + 1, name="fold"),
    )
    with st.expander("Score per fold"):
        st.dataframe(folds.round(3), width="stretch")


# ---------- Stage 5: export ----------


def export_stage(split, recipe):
    st.header("11. Pipeline and export")
    exports = cached(
        ("exports", state.split_number, recipe.recipe_id),
        lambda: build_exports(recipe, split.train, split.test),
    )
    st.success(
        f"Recipe {recipe.recipe_id}: pipeline fit on the training split; test set transformed. "
        f"{exports.train_clean.shape[1]} output columns."
    )
    st.write("**test_clean** (first rows)")
    st.dataframe(exports.test_clean.head(10), width="stretch")

    data_format = st.radio("Data format", ["csv", "parquet"], horizontal=True, key="data_format")
    zipped = cached(
        ("zip", state.split_number, recipe.recipe_id, data_format),
        lambda: zip_exports(exports, data_format),
    )
    st.download_button(
        "Download pipeline bundle (.zip)",
        zipped,
        file_name=f"preppipe_{recipe.recipe_id}.zip",
        mime="application/zip",
        type="primary",
        key="download",
    )
    st.caption(
        "Contains recipe.json, pipeline_unfitted.joblib (for cross-validation), "
        "pipeline_fitted.joblib (for test/inference), train_raw, train_clean, test_clean "
        "and cv_example.py."
    )


def cached(key, compute):
    """Keep one result per stage name; recompute when the key changes.

    Unlike st.cache_data this never hashes the (possibly large) DataFrames:
    the key is built from cheap values like the split's id and the recipe ID.
    """
    store = state.setdefault("_cache", {})
    name = key[0]
    if name not in store or store[name][0] != key:
        store[name] = (key, compute())
    return store[name][1]


main()
