from pathlib import Path

import httpx
import pytest

from autoedit import task_edits
from autoedit.config import Config
from autoedit.editing import fit_exact_frames
from autoedit.media import ingest, render
from autoedit.models import ModelClient
from autoedit.project import ProjectService, span_seconds
from autoedit.schemas import (
    Asset,
    Candidate,
    CandidatePackage,
    Clip,
    EditingBrief,
    EditProposal,
    OutputSpec,
    Rational,
    SourceSpan,
)
from autoedit.store import Store
from autoedit.util import command


@pytest.mark.parametrize(
    "mode,slots,invalid,valid",
    [
        ("order_all", [], [1, 2], [3, 1, 2]),
        ("match_slots", ["left", "right"], [1, 1], [3, 2]),
    ],
)
def test_whole_source_contract(mode, slots, invalid, valid):
    class CheckChoices:
        def ask(self, role, prompt, schema, images, validate):
            with pytest.raises(ValueError):
                validate(schema(order=invalid, rationale="invalid"))
            result = schema(order=valid, rationale="visible evidence")
            validate(result)
            return result

    options = {
        "sources": [
            {"number": i, "span": {"asset_id": str(i), "in_pts": 2, "out_pts": 11}}
            for i in (1, 2, 3)
        ],
        "sheets": [],
    }
    proposal = task_edits.select_whole(
        CheckChoices(),
        task_edits.EditIntent(mode=mode, slots=slots),
        EditingBrief(theme="test"),
        options,
        "",
    )
    assert [c.span.asset_id for c in proposal.clips] == list(map(str, valid))
    assert all((c.span.in_pts, c.span.out_pts) == (2, 11) for c in proposal.clips)


def test_repair_removes_duplicate_hold_and_preserves_ntsc_clock(tmp_path):
    src = tmp_path / "source.mp4"
    command(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=24000/1001:duration=2",
            "-vf",
            "tpad=stop_mode=clone:stop_duration=0.8",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            src,
        ]
    )
    store = Store(tmp_path / "store.db")
    asset = ingest(src, tmp_path / "assets", store)
    full = span_seconds(asset, 0, asset.duration)
    proposed = task_edits.detect_freezes(asset, full, tmp_path)
    assert len(proposed.clips) == 1
    kept = (proposed.clips[0].span.out_pts - asset.start_pts) * asset.time_base.value
    assert 1.9 < float(kept) < 2.1
    spec = OutputSpec(width=320, height=180, fps_num=24000, fps_den=1001)
    service = ProjectService(store)
    service.create(
        "repair",
        EditingBrief(theme="remove freeze", min_seconds=1, target_seconds=2, max_seconds=3),
        spec,
    )
    timeline = service.compile("repair", proposed.clips, 1, "test")
    artifact = render(timeline, store, tmp_path / "render")
    assert artifact["technical_passed"]
    store.close()


def test_truncated_response_and_invalid_choice_retry_within_budget(tmp_path, monkeypatch):
    import autoedit.models as models

    cfg = Config(Path(__file__).resolve().parents[1] / "configs/experiment.yaml", "api")
    monkeypatch.setenv("AUTOEDIT_API_MODEL", "test-model")
    monkeypatch.setenv("AUTOEDIT_API_BASE_URL", "http://localhost:1234/v1")
    monkeypatch.setenv("AUTOEDIT_API_PROTOCOL", "responses")
    monkeypatch.setenv("AUTOEDIT_API_KEY", "test")
    store = Store(tmp_path / "state.sqlite")
    store.start_run("test")
    limits = []
    fake_outputs = iter(
        [
            {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [],
            },
            {
                "output": [
                    {
                        "content": [
                            {
                                "type": "output_text",
                                "text": '{"order":[9],"rationale":"invalid ID"}',
                            }
                        ]
                    }
                ]
            },
            {
                "output": [
                    {
                        "content": [
                            {
                                "type": "output_text",
                                "text": '{"order":[1],"rationale":"corrected ID"}',
                            }
                        ]
                    }
                ]
            },
        ]
    )

    class FakeAPI:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def post(self, url, json, headers):
            limits.append(json["max_output_tokens"])
            return httpx.Response(200, request=httpx.Request("POST", url), json=next(fake_outputs))

    monkeypatch.setattr(models.httpx, "Client", FakeAPI)
    monkeypatch.setattr(models.time, "sleep", lambda seconds: None)

    def check(selection):
        if selection.order != [1]:
            raise ValueError("Select the supplied source 1")

    client = ModelClient(cfg, store, "test", tmp_path / "calls")
    result = client.ask("editor", "Order these sources", task_edits.SourceOrder, validate=check)
    assert result.order == [1] and limits == [2048, 4096, 4096]
    assert store.stats("test")["model_calls"] == 3
    store.close()


def test_frame_fit_keeps_anchors_and_corrects_exact_output_duration():
    asset = Asset(
        asset_id="a",
        sha256="h",
        path="unused",
        time_base=Rational(num=1, den=30),
        fps=Rational(num=30, den=1),
        start_pts=0,
        end_pts=90,
        frame_count=90,
        width=320,
        height=180,
        has_audio=False,
        cfr_verified=True,
        probe_path="unused",
    )
    source = SourceSpan(asset_id="a", in_pts=0, out_pts=90)
    candidate = Candidate(
        memory_id="w",
        span=source,
        evidence=[],
        reason="observed",
        uncertainties=[],
        required_pts=[0, 29],
    )
    pack = CandidatePackage(
        beat_id="b", status="complete", candidates=[candidate], gaps=[], exclusions=[], tool_calls=1
    )
    brief = EditingBrief(theme="exact", min_seconds=1, target_seconds=1, max_seconds=1)
    proposal = EditProposal(
        rationale="source",
        clips=[Clip(clip_id="c", beat_id="b", span=SourceSpan(asset_id="a", in_pts=0, out_pts=31))],
    )
    result = fit_exact_frames(proposal, [pack], {"a": asset}, OutputSpec(), brief)
    assert result.clips[0].span.out_pts == 30 and proposal.clips[0].span.out_pts == 31
    candidate.required_pts = [0, 30]
    assert fit_exact_frames(proposal, [pack], {"a": asset}, OutputSpec(), brief) == proposal
