"""Smoke tests for the Streamlit dashboard (needs data/raw and a trained model)."""
import pytest

from flow_cast.common.paths import load_config, project_path

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

pytestmark = pytest.mark.skipif(
    not project_path(load_config("model_config")["artifacts"]["model_path"]).exists(),
    reason="trained model not found; run scripts/train_forecasting_model.py")


def _app() -> AppTest:
    app = AppTest.from_file(str(project_path("frontend/app.py")), default_timeout=120).run()
    assert not app.exception
    return app


def _button(app: AppTest, label: str):
    return next(b for b in app.button if b.label == label)


def test_user_list_has_no_risk_labels():
    app = _app()
    assert app.selectbox[0].options[0] == "U001"
    assert not any("risk" in option.lower() for option in app.selectbox[0].options)
    assert app.title[0].value.startswith("U001")


def test_next_button_changes_user():
    app = _app()
    _button(app, "Next ›").click().run()
    assert not app.exception
    assert app.title[0].value.startswith("U002")


def test_upload_example_with_parameters():
    app = _app()
    app.radio[0].set_value("Upload CSV").run()
    assert app.title[0].value == "Forecast your own transactions"
    next(n for n in app.number_input if n.label == "Minimum reserve ($)").set_value(2500.0)
    next(n for n in app.number_input if n.label == "Forecast days").set_value(14)
    _button(app, "Use the example file").click().run()
    assert not app.exception
    assert "$2,500 reserve" in app.title[0].value.replace("\\", "")
    assert any("14 days" in h.value for h in app.header)


def test_run_without_a_file_shows_an_error():
    app = _app()
    app.radio[0].set_value("Upload CSV").run()
    _button(app, "Run forecast").click().run()
    assert "Choose a CSV file first" in app.error[0].value


def test_upload_has_no_user_id_or_accuracy_controls():
    app = _app()
    app.radio[0].set_value("Upload CSV").run()
    assert not app.checkbox and not app.text_input
