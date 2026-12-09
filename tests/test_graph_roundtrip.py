"""Exercise the public run/resume entry points with real media and fixture decisions."""

import json
from pathlib import Path

import yaml

from autoedit.config import Config
from autoedit.models import ModelClient
from autoedit.pipeline import execute
from autoedit.project import ProjectService, source_at_frame
from autoedit.store import Store
from autoedit.util import command


def test_order_all_commit_resume_and_trace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = Config()
    assert cfg.root == tmp_path
    # Use a real project config so a fresh Config can resume the same checkpoint.
    settings = cfg.data
    settings["output"].update(width=160, height=90)
    path = tmp_path / "configs" / "experiment.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(settings))
    sources = [tmp_path / f"{color}.mp4" for color in ("red", "blue")]
    for path, color in zip(sources, ("red", "blue"), strict=True):
        command(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color={color}:size=160x90:rate=30:duration=1",
                "-c:v",
                "libx264",
                path,
            ]
        )
    brief = tmp_path / "brief.json"
    brief.write_text(
        json.dumps(
            {"theme": "Order both clips", "target_seconds": 2, "min_seconds": 2, "max_seconds": 2}
        )
    )
    roles = []

    def scripted(self, role, prompt, schema, evidence=None, capability="reason", validate=None):
        roles.append(role)
        if role == "director":
            output = {"mode": "order_all", "slots": []}
        elif role == "editor":
            assert evidence
            output = {"order": [2, 1], "rationale": "fixture ordering"}
        elif role == "reviewer":
            assert all(Path(item.path).is_file() for item in evidence)
            output = {"summary": "fixture review", "findings": []}
        else:
            raise AssertionError(role)
        answer = schema.model_validate(output)
        if validate:
            validate(answer)
        return answer

    monkeypatch.setattr(ModelClient, "ask", scripted)
    first = execute(Config(), "example", brief, sources, stop_after="commit")
    assert first["status"] == "interrupted"
    assert roles == ["director", "editor"]
    done = execute(Config(), "example", resume=True)
    assert roles == ["director", "editor", "reviewer"]
    assert done["status"] == "complete" and done["artifact"]["technical_passed"]
    assert Path(done["directory"], "final.mp4").is_file()
    store = Store(Config().path_for("project_database"))
    try:
        timeline = ProjectService(store).current("example")
        assert timeline.total_frames == 60
        mapped = [source_at_frame(timeline, store, frame) for frame in (29, 30)]
        assert [Path(store.asset(m["asset_id"]).path) for m in mapped] == sources[::-1]
        assert mapped[1]["source_seconds"] == 0
    finally:
        store.close()
