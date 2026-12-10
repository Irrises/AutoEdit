import os
from pathlib import Path
from urllib.parse import urlparse

import yaml
from dotenv import load_dotenv
from pydantic import Field

from .schemas import Contract, OutputSpec


class Budgets(Contract):
    max_model_calls_per_run: int = Field(default=200, gt=0)
    max_business_tool_calls_per_run: int = Field(default=64, gt=0)
    max_story_revisions: int = Field(default=2, ge=0, le=2)
    max_patch_revisions: int = Field(default=2, ge=0, le=2)
    max_review_repairs: int = Field(default=2, ge=0, le=2)
    max_transient_retries: int = Field(default=2, ge=0, le=2)
    wall_time_seconds: int = Field(default=3600, gt=0)
    exhaustion_status: str = "needs_review"


class Config:
    def __init__(self, path=None, profile=None):
        # Explicit project configs historically use <project>/configs/*.yaml.
        local_config = Path.cwd() / "configs" / "experiment.yaml"
        requested = Path(path) if path is not None else local_config
        if path is None and not requested.is_file():
            self.path = Path(__file__).with_name("defaults.yaml")
            self.root = Path.cwd()
        else:
            self.path = requested.absolute()
            self.root = self.path.parent.parent.resolve()
        load_dotenv(self.root / ".env", override=False)
        contents = self.path.read_text(encoding="utf-8")
        # Git on Windows can check out the shipped config symlink as a text file.
        if (
            self.path.name == "experiment.yaml"
            and contents.strip() == "../src/autoedit/defaults.yaml"
        ):
            contents = (self.path.parent / contents.strip()).read_text(encoding="utf-8")
        self.data = yaml.safe_load(contents)
        if self.data.get("schema_version") != 1:
            raise ValueError("Unsupported configuration version")
        self.profile = profile or self.data["profile"]
        if self.profile not in ("local", "api", "hybrid"):
            raise ValueError("Unknown profile")
        self.routing = self.data["profiles"][self.profile]
        if self.profile == "local" and (
            any(
                self.routing.get(k) != "local"
                for k in ("reason_backend", "observe_backend", "library_backend")
            )
            or self.routing.get("allow_api_fallback", False)
        ):
            raise ValueError("local profile forbids nonlocal routing/fallback")
        self.output = OutputSpec.model_validate(self.data["output"])
        self.budgets = Budgets.model_validate(self.data["budgets"])

    def path_for(self, name):
        return (self.root / self.data["paths"][name]).resolve()

    def backend(self, capability, role=None):
        # A role can select a named provider and/or a model on that provider.
        role_cfg = self.routing.get("agents", {}).get(role, {})
        name = role_cfg.get("backend", self.routing[f"{capability}_backend"])
        if self.profile == "local" and name != "local":
            raise ValueError("local profile forbids external agent overrides")
        cfg = self.data["models"][name]
        endpoint = os.environ.get(cfg["base_url_env"], "")
        model = (
            os.environ.get(role_cfg.get("model_env", ""), "")
            or role_cfg.get("model")
            or os.environ.get(cfg["model_env"], "")
        )
        protocol = cfg.get("protocol") or os.environ.get(cfg.get("protocol_env", ""), "")
        key = os.environ.get(cfg.get("api_key_env", ""), "")
        parsed = urlparse(endpoint)
        if not model or not parsed.hostname or protocol not in ("chat_completions", "responses"):
            raise ValueError(f"Missing/invalid {name} endpoint, model or protocol")
        if parsed.scheme not in ("http", "https") or parsed.username or parsed.query:
            raise ValueError("Endpoint must be HTTP(S) without embedded credentials/query")
        if name == "local" and parsed.hostname not in ("localhost", "127.0.0.1", "::1"):
            raise ValueError("Local backend requires a loopback endpoint")
        if name != "local" and not key:
            raise ValueError("API credentials missing; local and replay remain available")
        return dict(
            name=name,
            base_url=endpoint.rstrip("/"),
            model=model,
            protocol=protocol,
            api_key=key,
            timeout=cfg.get("timeout_seconds", 120),
            max_tokens=cfg.get("max_output_tokens", 1536),
            extras=cfg.get("request_extra", {}) if name == "local" else {},
        )

    def snapshot(self):
        snapshot = {**self.data, "profile": self.profile, "config_file": str(self.path)}
        if self.routing.get("agents"):
            snapshot["resolved_agents"] = {}
            for role in self.routing["agents"]:
                capability = {"library": "library", "reviewer": "observe"}.get(role, "reason")
                provider = self.backend(capability, role)
                snapshot["resolved_agents"][role] = {
                    key: provider[key] for key in ("name", "base_url", "model", "protocol")
                }
        return snapshot
