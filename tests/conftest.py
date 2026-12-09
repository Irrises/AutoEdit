"""Fixture values make local routing tests independent of user configuration."""

import pytest


@pytest.fixture(autouse=True)
def model_environment(monkeypatch):
    monkeypatch.setenv("AUTOEDIT_LOCAL_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("AUTOEDIT_LOCAL_SERVED_MODEL", "fixture-local")
