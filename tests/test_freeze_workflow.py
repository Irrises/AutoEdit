"""Round-trip an interior freeze through CLI submission, checkpoint, review and delivery."""

import json

import pytest
from typer.testing import CliRunner

from autoedit.cli import app
from autoedit.media import ffprobe
from autoedit.models import ModelClient
from autoedit.util import command, file_hash


@pytest.mark.parametrize(
    "timing",
    [{}, {"min_seconds": 2, "target_seconds": 2, "max_seconds": 2}],
    ids=["source-duration", "explicit-duration"],
)
def test_freeze_repair_cli_commit_and_resume(tmp_path, monkeypatch, timing):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "two-shots.mp4"
    # 25 moving frames, 20 duplicate frames, then a different 25-frame shot.
    command(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=25:duration=1,tpad=stop_mode=clone:stop_duration=0.8[a];"
            "testsrc2=size=160x90:rate=25:duration=1,negate[b];[a][b]concat=n=2:v=1:a=0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=480:sample_rate=48000:duration=2.8",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-c:a",
            "aac",
            source,
        ]
    )
    brief = tmp_path / "brief.json"
    brief.write_text(
        json.dumps(
            {
                "theme": "Remove the frozen frames and preserve the remaining footage and audio.",
                **timing,
            }
        )
    )

    def unexpected_model_call(*args, **kwargs):
        pytest.fail("A signal-based freeze repair requested model inference")

    monkeypatch.setattr(ModelClient, "ask", unexpected_model_call)
    cli = CliRunner()
    job = "two-shot-repair"
    first = cli.invoke(
        app,
        [
            "run",
            "--source",
            str(source),
            "--brief",
            str(brief),
            "--run-id",
            job,
            "--stop-after",
            "commit",
        ],
    )
    assert first.exit_code == 0, first.output
    folder = tmp_path / "runs" / job
    paused = json.loads((folder / "run_report.json").read_text())
    assert paused["status"] == "interrupted" and paused["next_nodes"] == ["render"]
    assert paused["operation"] == "remove_freezes" and paused["timeline_version"] == 1
    assert not (folder / "final.mp4").exists() and not (folder / "cuts.json").exists()

    resumed = cli.invoke(app, ["resume", "--run", job])
    assert resumed.exit_code == 0, resumed.output
    report = json.loads((folder / "run_report.json").read_text())
    assert report["status"] == "complete" and report["timeline_version"] == 1
    assert report["usage"]["model_calls"] == 0 and report["artifact"]["technical_passed"]
    assert json.loads((folder / "cuts.json").read_text()) == {
        "glitches": [{"type": "duplicated", "start_frame": 25, "end_frame": 45}]
    }
    segments = json.loads((folder / "segments.json").read_text())
    assert segments["video_sha256"] == file_hash(folder / "final.mp4")
    assert [(s["source_range"], s["output"]) for s in segments["segments"]] == [
        ([0.0, 1.0], [0.0, 1.0]),
        ([1.8, 2.8], [1.0, 2.0]),
    ]
    streams = ffprobe(folder / "final.mp4", "-count_frames", "-show_streams")["streams"]
    video = next(s for s in streams if s["codec_type"] == "video")
    assert (video["width"], video["height"], video["avg_frame_rate"]) == (160, 90, "25/1")
    assert int(video["nb_read_frames"]) == 50
    assert any(s["codec_name"] == "aac" for s in streams)
