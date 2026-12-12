"""Exercise the public run/resume entry points with real media and fixture decisions."""

import json
import time
from pathlib import Path

import pytest
import yaml

from autoedit.config import Config
from autoedit.media import ingest
from autoedit.models import ModelClient
from autoedit.pipeline import execute
from autoedit.project import ProjectService, source_at_frame
from autoedit.store import Store
from autoedit.util import command


@pytest.mark.parametrize(
    ("entry", "profile"),
    [("cli", "local"), ("cli", "api"), ("cli", "hybrid"), ("studio", "local")],
)
def test_free_brief_commit_resume_and_trace(tmp_path, monkeypatch, entry, profile):
    monkeypatch.chdir(tmp_path)
    cfg = Config()
    assert cfg.root == tmp_path
    # Use a real project config so a fresh Config can resume the same checkpoint.
    settings = cfg.data
    settings["profile"] = profile
    monkeypatch.setenv("AUTOEDIT_API_BASE_URL", "https://fixture.invalid/v1")
    monkeypatch.setenv("AUTOEDIT_API_KEY", "fixture")
    monkeypatch.setenv("AUTOEDIT_API_PROTOCOL", "responses")
    monkeypatch.setenv("AUTOEDIT_API_MODEL", "fixture-api")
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
            {
                "theme": "Move from cool blue to warm red in one uninterrupted idea.",
                "target_seconds": 2,
                "min_seconds": 2,
                "max_seconds": 2,
            }
        )
    )
    roles = []
    windows = {}

    def scripted(self, role, prompt, schema, evidence=None, capability="reason", validate=None):
        roles.append(role)
        if role == "caption":
            window_ids = json.loads(prompt.split("Required rows: ")[1])
            name = ["red", "blue"][roles.count("caption") - 1]
            output = {"windows": [{"window_id": window_ids[0], "description": name}]}
        elif role == "director":
            assert "blue.mp4" in prompt and "red.mp4" in prompt
            rows = json.loads(prompt.split("\nLibrary overview=")[1].split("\nFeedback=")[0])
            assert [row["description"] for row in rows] == ["red", "blue"]
            output = {
                "rationale": "one color change",
                "beats": [
                    {
                        "beat_id": "change",
                        "purpose": "warm up",
                        "query": "blue then red",
                        "min_seconds": 14,
                        "max_seconds": 16,
                    }
                ],
            }
        elif role == "retrieval":
            catalog = json.loads(prompt[prompt.index("{") :])
            assert catalog["active_beat_id"] == "change"
            assert list(catalog)[:3] == ["brief", "story", "index"]
            assert prompt.count("blue then red") == 1
            windows.update({Path(row[4]).stem: row[0] for row in catalog["index"]})
            assert list(windows) == ["red", "blue"]
            output = {"window_ids": [windows["blue"], windows["red"]]}
        elif role == "retrieval_observe":
            labels = [
                label["source_index"]
                for sheet in evidence
                for label in json.loads(Path(sheet.path).with_suffix(".json").read_text())
            ]
            assert labels == list(range(8)) * 2
            output = {
                "accepted": [
                    {"window_id": windows[name], "reason": name, "keep_frames": [1, 3, 7]}
                    for name in ("blue", "red")
                ]
            }
        elif role == "editor":
            assert evidence
            labels = json.loads(Path(evidence[0].path).with_suffix(".json").read_text())
            assert len(labels) == 8
            assert [x["source_index"] for x in labels if x["required"]] == [1, 3, 7] * 2
            assert all(x["beat_id"] == "change" for x in labels)
            output = {
                "rationale": "color change",
                "clips": [
                    {
                        "clip_id": name,
                        "beat_id": "change",
                        "candidate_id": windows[name],
                        "start_offset_seconds": 0,
                        "duration_seconds": 1,
                    }
                    for name in ("blue", "red")
                ],
            }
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
    before_review = ["caption", "caption", "director", "retrieval", "retrieval_observe", "editor"]
    if entry == "cli":
        job = "example"
        first = execute(Config(), job, brief, sources, stop_after="commit")
        assert first["status"] == "interrupted" and roles == before_review
        if profile == "local":
            # A later upload of identical content must not redirect this job's render.
            copy = tmp_path / "upload.mp4"
            copy.write_bytes(sources[0].read_bytes())
            store = Store(Config().path_for("project_database"))
            try:
                other = ingest(copy, tmp_path / "other", store)
                assert store.asset(other.asset_id).path == str(copy)
                assert store.asset(other.asset_id, job).path == str(sources[0])
            finally:
                store.close()
            copy.unlink()
            original = sources[0].read_bytes()
            sources[0].write_bytes(sources[1].read_bytes())
            stale = execute(Config(), job, resume=True, from_stage="editor")
            assert stale["status"] == "failed" and "Source content changed" in stale["error"]
            assert roles == before_review
            sources[0].write_bytes(original)
        done = execute(Config(), job, resume=True)
    else:
        from starlette.testclient import TestClient

        from autoedit.studio.server import create_app

        headers = {"X-AutoEdit-Studio": "1"}
        library = tmp_path / "raw"
        library.mkdir()
        sources[0] = sources[0].rename(library / sources[0].name)
        with TestClient(create_app(Config()), base_url="http://localhost") as client:
            assert client.get("/").status_code == 200
            assert client.get("/static/studio.js").status_code == 200
            assert client.get("/api/workspace").json()["library"] == ["red.mp4"]
            assert client.post("/api/jobs", json={}).status_code == 403
            assert (
                client.get("/api/source", params={"ref": "library:../blue.mp4"}).status_code == 400
            )
            uploaded = client.post(
                "/api/uploads",
                params={"name": "blue.mp4"},
                content=sources[1].read_bytes(),
                headers=headers,
            )
            assert uploaded.status_code == 201
            refs = ["library:red.mp4", uploaded.json()["source"]]
            assert (
                client.get("/api/source", params={"ref": refs[1]}).content
                == sources[1].read_bytes()
            )
            created = client.post(
                "/api/jobs",
                headers=headers,
                json={"brief": json.loads(brief.read_text()), "sources": refs},
            )
            assert created.status_code == 202
            job = created.json()["id"]
            endpoint = "/api/jobs/" + job
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                state = client.get(endpoint).json()
                if state["status"] not in ("queued", "running"):
                    break
                time.sleep(0.05)
            assert state["status"] == "complete", state
            assert client.get(state["video"], headers={"Range": "bytes=0-31"}).status_code == 206
            done = json.loads((Config().path_for("run_root") / job / "run_report.json").read_text())
            assert (
                client.get(state["video"]).content
                == Path(done["directory"], "final.mp4").read_bytes()
            )
    assert roles == [*before_review, "reviewer"]
    assert done["status"] == "complete" and done["artifact"]["technical_passed"]
    segmentation = json.loads(Path(done["directory"], "library", "segmentation.json").read_text())
    assert segmentation["detector"] == "adaptive"
    assert all(asset["windows"] == [asset["source_span"]] for asset in segmentation["assets"])
    assert Path(done["directory"], "final.mp4").is_file()
    receipt = json.loads(Path(done["directory"], "director_timing_01.json").read_text())
    assert receipt["proposed"]["beats"][0]["min_seconds"] == 14
    assert receipt["adjusted"]["beats"][0]["max_seconds"] == 2
    store = Store(Config().path_for("project_database"))
    try:
        timeline = ProjectService(store).current(job)
        assert timeline.total_frames == 60
        mapped = [source_at_frame(timeline, store, frame) for frame in (29, 30)]
        assert [Path(store.asset(m["asset_id"], job).path).name for m in mapped] == [
            "blue.mp4",
            "red.mp4",
        ]
        assert mapped[1]["source_seconds"] == 0
    finally:
        store.close()
