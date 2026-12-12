import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from autoedit.cli import app
from autoedit.media import ingest, render, sample
from autoedit.project import ProjectService, span_seconds
from autoedit.schemas import EditingBrief, OutputSpec, TimelinePatch
from autoedit.store import Store
from autoedit.util import command


def test_replay_example_works_without_model_configuration(tmp_path, monkeypatch):
    examples = Path(__file__).resolve().parents[1] / "examples"
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AUTOEDIT_LOCAL_BASE_URL", raising=False)
    monkeypatch.delenv("AUTOEDIT_LOCAL_SERVED_MODEL", raising=False)
    (tmp_path / "raw").mkdir()
    command(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=30:duration=2",
            "-threads",
            "2",
            "-c:v",
            "libx264",
            "raw/pattern.mp4",
        ]
    )
    result = CliRunner().invoke(
        app,
        [
            "replay",
            "--plan",
            str(examples / "replay.json"),
            "--asset-map",
            str(examples / "assets.json"),
            "--project",
            "demo",
        ],
    )
    assert result.exit_code == 0, result.exception
    root = tmp_path / "runs" / "demo"
    assert "resolved_agents" not in json.loads((root / "config.json").read_text())
    assert json.loads((root / "replay_import.json").read_text())["model_calls"] == 0
    assert json.loads((root / "render_v001/technical_report.json").read_text())["passed"]


@pytest.mark.parametrize("ends,expected_frames", [((1.5, 1.5), 60), ((91 / 60, 46 / 30), 62)])
def test_real_media_no_audio_and_source_mapping(tmp_path, ends, expected_frames):
    voiced = tmp_path / "voiced.mp4"
    silent = tmp_path / "silent.mp4"
    command(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x180:rate=60:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-c:a",
            "aac",
            "-shortest",
            str(voiced),
        ]
    )
    command(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=blue:size=320x180:rate=30:duration=2",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            str(silent),
        ]
    )
    store = Store(tmp_path / "db.sqlite")
    service = ProjectService(store)
    a = ingest(voiced, tmp_path / "assets", store)
    b = ingest(silent, tmp_path / "assets", store)
    evidence = sample(a, span_seconds(a, 0.25, 0.75), tmp_path / "frames", count=2)
    assert all(e.requested_pts == e.actual_pts and Path(e.path).exists() for e in evidence)
    service.create(
        "p",
        EditingBrief(theme="test", target_seconds=2, min_seconds=1, max_seconds=3),
        OutputSpec(width=320, height=180),
    )
    patch = TimelinePatch(
        base_version=0,
        operation_id="insert",
        operations=[
            {
                "kind": "insert",
                "index": i,
                "clip": {"clip_id": str(i), "span": span_seconds(asset, 0.5, ends[i])},
            }
            for i, asset in enumerate([a, b])
        ],
    )
    timeline = service.commit("p", patch)
    artifact = render(timeline, store, tmp_path / "render")
    report = json.loads((tmp_path / "render/technical_report.json").read_text())
    assert report["passed"] and report["video_frames"] == expected_frames
    assert report["audio_packet_gaps"] == []
    mtime = Path(artifact["path"]).stat().st_mtime_ns
    assert render(timeline, store, tmp_path / "render") == artifact
    assert Path(artifact["path"]).stat().st_mtime_ns == mtime
    # A matching preview is not sufficient if the input at the registered path changed.
    silent.write_bytes(voiced.read_bytes())
    with pytest.raises(ValueError, match="Source content changed"):
        render(timeline, store, tmp_path / "render")
    store.close()


def test_audio_leading_video_uses_exact_source_pts_for_sampling_and_render(tmp_path):
    """An early audio stream must not shift an action across the trim point."""
    from PIL import Image

    from autoedit.media.sampling import sample_at
    from autoedit.schemas import Clip

    source = tmp_path / "offset.mp4"
    command(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=red:size=128x72:rate=25:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=500:duration=2",
            "-vf",
            "drawbox=color=blue:t=fill:enable='gte(n,10)',setpts=PTS+0.2/TB",
            "-vsync",
            "0",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-c:a",
            "aac",
            str(source),
        ]
    )
    store = Store(tmp_path / "project.sqlite")
    try:
        asset = ingest(source, tmp_path / "probe", store)
        assert asset.start_pts > 0
        span = span_seconds(asset, 0.4, 0.8)
        point = sample_at(asset, span.in_pts, tmp_path / "frames", 480)
        assert point.actual_pts == span.in_pts
        with Image.open(point.path) as img:
            assert img.getpixel((64, 36))[2] > 220

        service = ProjectService(store)
        service.create(
            "job",
            EditingBrief(theme="blue", target_seconds=0.4, min_seconds=0.4, max_seconds=0.4),
            OutputSpec(width=128, height=72, fps_num=25),
        )
        timeline = service.compile("job", [Clip(clip_id="one", span=span)], 1, "test")
        output = render(timeline, store, tmp_path / "render")
        preview = ingest(output["path"], tmp_path / "preview", store)
        first = sample_at(preview, preview.start_pts, tmp_path / "preview", 480)
        with Image.open(first.path) as img:
            assert img.getpixel((64, 36))[2] > 220
    finally:
        store.close()
