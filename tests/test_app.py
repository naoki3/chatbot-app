from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "app.py")


@pytest.fixture(autouse=True)
def no_dotenv(monkeypatch):
    # Keep a developer's own .env out of these tests.
    monkeypatch.setattr("dotenv.load_dotenv", lambda: False)


def test_demo_is_shown_without_an_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = AppTest.from_file(APP).run(timeout=30)
    assert not app.error and not app.exception
    assert not app.chat_input
    assert app.get("iframe")


def test_app_is_shown_with_an_api_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("OPENAI_API_MODEL", "m")
    app = AppTest.from_file(APP).run(timeout=30)
    assert not app.error and not app.exception
    assert app.chat_input
