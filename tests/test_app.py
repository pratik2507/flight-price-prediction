from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_app_runs_and_returns_a_price():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception and app.metric[0].value.startswith("₹")


def test_switching_to_business_limits_the_airlines():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
    app.radio[0].set_value("Business").run()
    assert next(s for s in app.selectbox if s.label == "Airline").options == ["Air India", "Vistara"]
