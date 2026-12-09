from pathlib import Path

import pytest

from autoedit.config import Config

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "experiment.yaml"


def test_roles_can_choose_model_or_provider_without_changing_other_agents(monkeypatch):
    monkeypatch.setenv("AUTOEDIT_API_BASE_URL", "https://api.example.test/v1")
    monkeypatch.setenv("AUTOEDIT_API_KEY", "example")
    monkeypatch.setenv("AUTOEDIT_API_PROTOCOL", "responses")
    monkeypatch.setenv("AUTOEDIT_API_MODEL", "base")
    monkeypatch.setenv("AUTOEDIT_EDITOR_MODEL", "editor-only")
    cfg = Config(CONFIG, "api")
    assert cfg.backend("reason", "editor")["model"] == "editor-only"
    assert cfg.backend("reason", "director")["model"] == "base"
    cfg.routing["agents"]["library"] = {"backend": "local", "model": "vision-only"}
    assert cfg.backend("library", "library")["model"] == "vision-only"
    assert cfg.backend("library", "library")["name"] == "local"
    assert "api_key" not in cfg.snapshot()["resolved_agents"]["editor"]
    cfg = Config(CONFIG, "local")
    cfg.routing["agents"] = {"editor": {"backend": "api"}}
    with pytest.raises(ValueError, match="forbids external"):
        cfg.backend("reason", "editor")
