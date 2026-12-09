import json
from pathlib import Path

import pytest

from autoedit.media import ingest, render, sample
from autoedit.project import ProjectService, span_seconds
from autoedit.schemas import EditingBrief, OutputSpec, TimelinePatch
from autoedit.store import Store
from autoedit.util import command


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
    store.close()
