"""UI tests with Streamlit's AppTest: it runs the app script headless, lets the
test set widget values and click buttons, then inspects what was rendered.

These check the wiring (stages appear in order, nothing crashes, stale results
are not shown). The logic itself is tested in the other test files.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parents[1] / "app" / "streamlit_app.py")


@pytest.fixture
def app():
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    return at


def headers(at) -> list[str]:
    return [h.value for h in at.header]


def split_sample(at, target="default"):
    """Load the sample, choose a target and split - the common setup for later stages."""
    at.button(key="use_sample").click().run()
    at.selectbox(key="target").set_value(target).run()
    at.button(key="do_split").click().run()
    assert not at.exception, at.exception
    return at


def test_starts_with_only_the_load_stage(app):
    assert not app.exception
    assert headers(app) == ["1. Load data"]
    assert "Upload a CSV" in app.info[0].value


def test_full_flow_on_the_sample_dataset(app):
    at = split_sample(app)
    assert headers(at)[-1] == "11. Pipeline and export"
    assert "locked away" in at.success[1].value  # the split summary
    assert len(at.get("download_button")) == 1


def test_sample_issues_are_shown(app):
    at = split_sample(app)
    issues = at.dataframe[1].value  # [0] is the data preview
    assert {"late_30_59_days", "region"} <= set(issues["column"])


def test_suggested_exclusions_are_preselected(app):
    at = split_sample(app)
    assert set(at.multiselect(key="excluded").value) == {"customer_id", "branch"}


def test_changing_a_setting_after_split_hides_stale_results(app):
    at = split_sample(app)
    at.number_input(key="seed").set_value(7).run()
    assert any("changed since the last split" in w.value for w in at.warning)
    assert "6. Profile (training split)" not in headers(at)


def test_regression_target_disables_stratify(app):
    at = split_sample(app, target="monthly_income")
    assert at.radio(key="task").value == "regression"
    assert at.checkbox(key="stratify").disabled


def test_no_target_still_exports(app):
    at = split_sample(app, target="(no target)")
    assert headers(at)[-1] == "11. Pipeline and export"


def test_csv_upload_with_semicolons_and_decimal_commas(app):
    rows = "\n".join(f"{i};{i},5;{'ab'[i % 2]}" for i in range(30))
    data = f"x;y;label\n{rows}\n".encode()
    app.file_uploader[0].set_value(("air.csv", data, "text/csv")).run()
    assert not app.exception
    assert app.selectbox(key="delimiter").value == ";"
    assert list(app.dataframe[0].value.columns) == ["x", "y", "label"]
    assert app.dataframe[0].value["y"].iloc[1] == 1.5


def test_stateless_fixes_stage_previews_what_becomes_missing(app):
    at = split_sample(app)
    assert "7. Stateless fixes" in headers(at)
    preview = next(i.value for i in at.info if "become missing" in i.value)
    for column in ("age", "late_30_59_days", "region"):
        assert f"`{column}`" in preview


def test_correlation_stage_shows_target_and_matrix_tabs(app):
    at = split_sample(app)
    assert "8. Correlation (training split)" in headers(at)
    assert [t.label for t in at.tabs][-2:] == ["With target", "Between features"]


def test_correlation_without_target_shows_only_the_matrix(app):
    at = split_sample(app, target="(no target)")
    assert [t.label for t in at.tabs][-1] == "Between features"
    assert "With target" not in [t.label for t in at.tabs]


def test_time_split_on_the_sample(app):
    app.button(key="use_sample").click().run()
    app.selectbox(key="target").set_value("default").run()
    app.selectbox(key="time_column").set_value("signup_date").run()
    assert app.checkbox(key="stratify").disabled
    app.button(key="do_split").click().run()
    assert not app.exception
    assert "by time: test starts at" in app.success[1].value
    assert headers(app)[-1] == "11. Pipeline and export"


def test_impact_check_runs_on_request(app):
    at = split_sample(app)
    assert not at.metric  # nothing runs until the button is clicked (it takes a few seconds)
    at.button(key="run_impact").click().run()
    assert not at.exception, at.exception
    raw, cleaned = (m.label for m in at.metric)
    assert raw == "Raw: ROC-AUC" and cleaned == "Cleaned: ROC-AUC"


def test_impact_check_needs_a_target(app):
    at = split_sample(app, target="(no target)")
    assert "10. Impact check" in headers(at)
    assert "run_impact" not in [b.key for b in at.button]
