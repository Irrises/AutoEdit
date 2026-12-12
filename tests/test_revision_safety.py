"""Generic storyboard, model-routing and delivery regressions using synthetic clips."""

import json
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from autoedit.agents.ordering import storyboard_slots
from autoedit.config import Config
from autoedit.models import ModelClient
from autoedit.pipeline import execute
from autoedit.protocols import response_text
from autoedit.schemas import EditingBrief, OutputSpec, Rational, SourceSpan
from autoedit.studio.jobs import media_file
from autoedit.studio.server import create_app
from autoedit.util import command, write_json
from autoedit.workflow.operations import source_duration_brief
from autoedit.workflow.stages.editing import _storyboard_revision
from autoedit.workflow.stages.review import _review_frames


def test_structural_duration_is_feasible_and_explicit_limits_win():
    assets = [SimpleNamespace(time_base=Rational(num=1, den=30))] * 4
    spans = [SourceSpan(asset_id=str(n), in_pts=0, out_pts=n * 30) for n in (50, 2, 4, 1)]
    brief = EditingBrief(theme="arrival and departure", storyboard=["arrival", "departure"])
    args = ("assemble_storyboard", assets, spans, OutputSpec())
    adjusted = source_duration_brief(brief, *args)
    assert adjusted.min_seconds == pytest.approx(3 - 1 / 60)
    assert adjusted.target_seconds == 6
    assert adjusted.max_seconds == pytest.approx(54 + 1 / 60)
    timed = brief.model_copy(update={"target_seconds": 32})
    assert source_duration_brief(timed, *args) is timed
    assert storyboard_slots(EditingBrief(theme="Distinct shots in full.\nShot 1.2 seconds")) == []


def test_strips_retain_all_cuts_and_single_frame_shots():
    clips = [SimpleNamespace(output_start_frame=i, output_end_frame=i + 1) for i in range(20)]
    assert _review_frames(SimpleNamespace(clips=clips), True) == list(range(20))


def test_only_swap_when_no_spare_exists():
    spans = [SourceSpan(asset_id=name, in_pts=0, out_pts=5) for name in "abc"]
    current = SimpleNamespace(
        version=2,
        clips=[
            SimpleNamespace(span=s, output_start_frame=i * 5, output_end_frame=i * 5 + 5)
            for i, s in enumerate(spans)
        ],
    )
    review = {
        "timeline_version": 2,
        "issues": [{"severity": "blocking", "start_frame": 5, "end_frame": 10}],
    }
    revision = _storyboard_revision(current, spans, review)
    assert revision["affected_slots"] == [2] and revision["swap_only"]
    review["timeline_version"] = 1
    assert _storyboard_revision(current, spans, review) is None


def test_repair_cycle_retains_last_reviewed_preview_across_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = Config()
    cfg.output = OutputSpec(width=160, height=90)
    sources = [tmp_path / f"{color}.mp4" for color in ("blue", "yellow")]
    for path in sources:
        command(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color={path.stem}:size=160x90:rate=30:duration=0.4",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                path,
            ]
        )
    proposals = iter([[1, 2], [2, 1], [1, 2]])
    reviews = []

    def scripted(self, role, prompt, schema, evidence=None, capability="reason", validate=None):
        if role == "caption":
            output = schema(windows=[{"window_id": "1", "description": "colored image"}])
        elif role == "director":
            output = schema(order=next(proposals), rationale="ordering")
        elif role == "reviewer":
            output = schema(
                summary="title present",
                findings=[
                    dict(
                        category="content",
                        severity="blocking",
                        start_frame=0,
                        end_frame=1,
                        description="title",
                        suggested_action="remove title",
                        explicit_requirement_violated=True,
                    )
                ],
            )
            reviews.append(output)
        else:
            pytest.fail(role)
        validate(output)
        return output

    monkeypatch.setattr(ModelClient, "ask", scripted)
    brief = write_json(
        tmp_path / "brief.json", {"operation": "order_sources", "theme": "No titles"}
    )
    paused = execute(cfg, "cycle", brief, sources, stop_after="reviewer")
    assert paused["status"] == "interrupted", paused
    result = execute(cfg, "cycle", resume=True)
    assert result["status"] == "needs_review", result
    assert result["timeline_version"] == 2 and len(reviews) == 2
    directory = tmp_path / "runs/cycle"
    reason = json.loads((directory / "repair_stop_v002.json").read_text())
    assert reason["matches_version"] == 1 and reason["retained_version"] == 2
    assert "repeats blocked edit" in result["feedback"]
    assert media_file(directory, result, "preview").is_file()
    assert not (directory / "timeline_v003.json").exists()
    assert not (directory / "render_v003").exists() and not (directory / "final.mp4").exists()


@pytest.mark.parametrize(
    ("protocol", "body"),
    [
        ("chat_completions", {"choices": []}),
        ("chat_completions", {"choices": [{"message": {"content": None}}]}),
        ("responses", {"output": None}),
        ("responses", {"output": [{"content": None}]}),
        ("responses", []),
    ],
)
def test_invalid_api_envelopes_are_retryable(protocol, body):
    with pytest.raises(ValueError):
        response_text(protocol, body)


def test_storyboard_review_replaces_only_flagged_slot(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = Config()
    config.output = OutputSpec(width=160, height=90)
    raw = tmp_path / "raw"
    raw.mkdir()
    files = [raw / f"{color}.mp4" for color in ("blue", "yellow", "red")]
    for path in files:
        command(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color={path.stem}:size=160x90:rate=30:duration=0.4",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                path,
            ]
        )
    attempts = []
    reviews = []

    def scripted(self, role, prompt, schema, evidence=None, capability="reason", validate=None):
        if role == "caption":
            data = {"windows": [{"window_id": "1", "description": "colored image"}]}
        elif role == "director":
            if attempts:
                assert '"affected_slots":[2]' in prompt
                with pytest.raises(ValueError, match="unchanged"):
                    validate(schema(order=[3, 1], rationale="wrong slot"))
                with pytest.raises(ValueError, match="at least one"):
                    validate(schema(order=[1, 2], rationale="no change"))
            data = {"order": [1, 3] if attempts else [1, 2], "rationale": "match colors"}
            attempts.append(data["order"])
        elif role == "reviewer":
            assert len(evidence) == 2 and '"row":"P2"' in prompt
            assert '"sampled_output_frames":[0,6,11,12,18,23]' in prompt
            issue = dict(
                severity="warning",
                category="content",
                start_frame=18,
                end_frame=19,
                description="yellow instead of red",
                suggested_action="select red",
                explicit_requirement_violated=True,
            )
            with pytest.raises(ValueError, match="sampled output frame"):
                validate(
                    schema(summary="unseen", findings=[dict(issue, start_frame=3, end_frame=4)])
                )
            data = {"summary": "colors", "findings": [] if reviews else [issue]}
            reviews.append(data)
        else:
            pytest.fail(role)
        result = schema.model_validate(data)
        validate(result)
        return result

    monkeypatch.setattr(ModelClient, "ask", scripted)
    brief = {"theme": "Blue then red", "storyboard": ["blue", "red"]}
    payload = {"sources": [f"library:{p.name}" for p in files], "brief": brief}
    with TestClient(create_app(config), base_url="http://localhost") as client:
        job = client.post("/api/jobs", json=payload, headers={"X-AutoEdit-Studio": "1"}).json()[
            "id"
        ]
    directory = tmp_path / "runs" / job
    report = json.loads((directory / "run_report.json").read_text())
    assert report["status"] == "complete", report
    assert attempts == [[1, 2], [1, 3]] and len(reviews) == 2
    patch = json.loads((directory / "edit_plan.json").read_text())
    assert [op["kind"] for op in patch["operations"]] == ["remove", "insert"]
    assert patch["operations"][1]["index"] == 1
    first = json.loads((directory / "review_v001.json").read_text())
    assert len(first["issues"][0]["evidence"]) == 1
    assert first["issues"][0]["severity"] == "blocking"
    url = f"/api/jobs/{job}"
    with TestClient(create_app(config), base_url="http://localhost") as client:
        assert client.get("/api/jobs").json()["jobs"][0]["id"] == job
        detail = client.get(url).json()
        assert detail["version"] == 2 and detail["sources"][0]["name"] == "blue.mp4"
        assert [s["source_file"] for s in detail["segments"]] == ["blue.mp4", "red.mp4"]
        assert detail["sample_count"] == 6 and detail["preview"] is None
        assert client.get(url + "/video").status_code == 200
        assert client.get(url + "/preview").status_code == 404
        approval = directory / "review_v002.json"
        review = json.loads(approval.read_text())
        write_json(approval, dict(review, issues=first["issues"]))
        assert client.get(url + "/video").status_code == 404
        write_json(approval, review)
        original = (directory / "final.mp4").read_bytes()
        (directory / "final.mp4").write_bytes(b"old")
        assert client.get(url + "/video").status_code == 404
        (directory / "final.mp4").write_bytes(original)
        write_json(directory / "run_report.json", dict(report, status="needs_review"))
        assert client.get(url + "/video").status_code == 404
        assert client.get(url).json()["preview"] == url + "/preview"
        assert client.get(url + "/preview").status_code == 200
        write_json(directory / "run_report.json", dict(report, status="failed"))
        assert client.get(url + "/preview").status_code == 404
        assert client.get(url + "/video").status_code == 404
        write_json(directory / "run_report.json", report)
    invalid = execute(config, job, resume=True, from_stage="director")
    assert invalid["status"] == "failed"
    assert json.loads((directory / "run_report.json").read_text()) == report
    restarted = execute(config, job, resume=True, from_stage="reviewer")
    assert restarted["status"] == "complete" and restarted["timeline_version"] == 2
    assert len(reviews) == 2 and len(attempts) == 2
    assert json.loads((directory / "review.json").read_text())["review_cache"]["status"] == "hit"
    monkeypatch.setenv("AUTOEDIT_LOCAL_SERVED_MODEL", "other-model")
    with pytest.raises(ValueError, match="Configuration changed"):
        execute(config, job, resume=True, from_stage="reviewer")


def test_bank_restores_missing_image_without_repeat_caption(tmp_path, monkeypatch):
    from pathlib import Path

    from autoedit.library.windows import build_bank
    from autoedit.media import ingest
    from autoedit.store import Store
    from autoedit.util import file_hash

    monkeypatch.chdir(tmp_path)
    source = tmp_path / "source.mp4"
    command(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=25:duration=1",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            source,
        ]
    )
    config = Config()
    store = Store(tmp_path / "bank.sqlite")
    calls = []

    def ask(role, prompt, schema, evidence, capability, validate):
        calls.append(role)
        notes = schema(windows=[{"window_id": "1", "description": "test pattern"}])
        validate(notes)
        return notes

    try:
        asset = ingest(source, tmp_path / "probe", store)
        span = SourceSpan(asset_id=asset.asset_id, in_pts=asset.start_pts, out_pts=asset.end_pts)
        args = (config, store, SimpleNamespace(ask=ask), [asset], [span])
        key = build_bank(*args, tmp_path / "first")
        frame = store.memories(key)[0].evidence[0]
        path = Path(frame.path)
        path.unlink()
        assert build_bank(*args, tmp_path / "second") == key
        assert file_hash(path) == frame.sha256
        path.write_bytes(b"corrupt")
        path.with_suffix(".json").write_text("{")
        assert build_bank(*args, tmp_path / "third") == key
        assert file_hash(path) == frame.sha256
        assert calls == ["caption"]
    finally:
        store.close()


def test_hybrid_role_split_and_studio_redaction(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AUTOEDIT_API_BASE_URL", "https://api.example.test/v1")
    monkeypatch.setenv("AUTOEDIT_API_PROTOCOL", "responses")
    monkeypatch.setenv("AUTOEDIT_API_MODEL", "reasoning-model")
    monkeypatch.setenv("AUTOEDIT_API_KEY", "secret-fixture")
    config = Config(profile="hybrid")
    with TestClient(create_app(config), base_url="http://localhost") as client:
        response = client.get("/api/workspace")
        models = response.json()["models"]
        assert models["retrieval"]["model"] == "reasoning-model"
        assert models["retrieval_observe"]["model"] == "fixture-local"
        assert "secret-fixture" not in response.text and "api.example" not in response.text


def test_retrieval_validates_ids_before_caching(tmp_path):
    from autoedit.agents.window_retrieval import retrieve

    def ask(role, text, schema, validate):
        with pytest.raises(ValueError, match="supplied"):
            validate(schema(window_ids=["invisible"]))
        with pytest.raises(ValueError, match="distinct"):
            validate(schema(window_ids=["one", "one"]))
        return schema(window_ids=[])

    memory = SimpleNamespace(
        memory_id="one",
        span=SourceSpan(asset_id="a", in_pts=0, out_pts=25),
        observation=SimpleNamespace(description="a test"),
    )
    assets = {
        "a": SimpleNamespace(
            asset_id="a", start_pts=0, time_base=Rational(num=1, den=25), path="test.mp4"
        )
    }
    store = SimpleNamespace(
        memories=lambda lib: [memory], search=lambda lib, q: [], consume=lambda *args: None
    )
    model = SimpleNamespace(config=Config(), ask=ask, run_id="test")
    from autoedit.schemas import StoryPlan

    story = StoryPlan(
        rationale="test",
        beats=[dict(beat_id="intro", purpose="intro", query="test", min_seconds=1, max_seconds=1)],
    )
    packs = retrieve(model, store, EditingBrief(theme="test"), story, "lib", assets, tmp_path)
    assert packs[0].status == "insufficient"
