import json

from starlette.testclient import TestClient

from autoedit.config import Config
from autoedit.studio.server import create_app
from autoedit.util import command


def test_studio_submits_untimed_freeze_repair_without_api_credentials(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AUTOEDIT_API_KEY", "")
    config = Config(profile="api")
    raw = config.path_for("asset_root")
    raw.mkdir(parents=True)
    command(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=25:duration=1,tpad=stop_mode=clone:stop_duration=0.8",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            raw / "hold.mp4",
        ]
    )
    headers = {"X-AutoEdit-Studio": "1"}
    request = {"sources": ["library:hold.mp4"], "brief": {"theme": "选取精彩片段"}}
    with TestClient(create_app(config), base_url="http://localhost") as client:
        assert client.get("/api/workspace").json()["model_error"]
        assert client.post("/api/jobs", headers=headers, json=request).status_code == 503
        multi = {
            "sources": ["library:hold.mp4", "library:other.mp4"],
            "brief": {"operation": "remove_freezes", "theme": "删除连续重复帧"},
        }
        assert client.post("/api/jobs", headers=headers, json=multi).status_code == 422
        request["brief"] = {"theme": "删除连续重复帧，其余保持原顺序"}
        response = client.post("/api/jobs", headers=headers, json=request)
        assert response.status_code == 202, response.text
        job = response.json()["id"]

    # Exiting the lifespan waits for the worker to finish.
    root = config.path_for("run_root")
    submitted = root / ".studio" / "jobs" / job / "brief.json"
    assert json.loads(submitted.read_text()) == request["brief"]
    report = json.loads((root / job / "run_report.json").read_text())
    assert report["status"] == "complete", report
    assert report["operation"] == "remove_freezes" and report["usage"]["model_calls"] == 0
    assert (root / job / "final.mp4").is_file()
