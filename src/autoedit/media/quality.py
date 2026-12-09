"""Verify encoded video and audio against the timeline contract."""

from fractions import Fraction
from pathlib import Path

from ..util import command, file_hash, write_json
from .ingest import ffprobe


def technical_check(path, timeline, directory):
    directory = Path(directory)
    data = ffprobe(path, "-count_frames", "-show_streams", "-show_format")
    video = next(s for s in data["streams"] if s["codec_type"] == "video")
    audio = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    fps = Fraction(timeline.output.fps_num, timeline.output.fps_den)
    duration = float(timeline.total_frames / fps)
    checks = {
        "frame_count": int(video.get("nb_read_frames", -1)) == timeline.total_frames,
        "resolution": (video["width"], video["height"])
        == (timeline.output.width, timeline.output.height),
        "fps": Fraction(video["avg_frame_rate"]) == fps,
        "video_codec": video["codec_name"] == "h264",
        "pixel_format": video["pix_fmt"] == "yuv420p",
        "video_duration": abs(float(video["duration"]) - duration) < 1 / fps,
    }
    video_packets = ffprobe(
        path, "-select_streams", "v:0", "-show_packets", "-show_entries", "packet=pts"
    )["packets"]
    pts = sorted(int(p["pts"]) for p in video_packets)
    step = 1 / fps / Fraction(video["time_base"])
    checks["cfr_pts_grid"] = (
        len(pts) == timeline.total_frames
        and pts[0] == 0
        and all(b - a == step for a, b in zip(pts, pts[1:]))
    )
    expected_audio = timeline.output.missing_audio != "mute"
    checks["audio_presence"] = bool(audio) == expected_audio
    packet_gaps = []
    if audio:
        checks["audio_format"] = (
            audio["codec_name"],
            int(audio["sample_rate"]),
            audio["channels"],
        ) == ("aac", 48000, 2)
        checks["audio_duration"] = abs(float(audio["duration"]) - duration) <= 0.05
        packets = ffprobe(
            path,
            "-select_streams",
            "a:0",
            "-show_packets",
            "-show_entries",
            "packet=pts_time,duration_time",
        )["packets"]
        for previous, current in zip(packets, packets[1:]):
            gap = (
                float(current["pts_time"])
                - float(previous["pts_time"])
                - float(previous["duration_time"])
            )
            if abs(gap) > 2 / 48000:
                packet_gaps.append({"at_seconds": float(current["pts_time"]), "gap_seconds": gap})
        checks["audio_packet_continuity"] = not packet_gaps
    filters = ["-vf", "blackdetect=d=0.10:pix_th=0.05,freezedetect=n=-50dB:d=2"]
    if audio:
        filters += ["-af", "silencedetect=noise=-50dB:d=0.3"]
    decode = command(
        [
            "ffmpeg",
            "-hide_banner",
            "-v",
            "info",
            "-xerror",
            "-threads",
            "2",
            "-i",
            str(path),
            *filters,
            "-f",
            "null",
            "-",
        ],
        log=directory / "decode_check.log",
    )
    checks["full_decode"] = True
    events = [
        line
        for line in decode.stderr.splitlines()
        if any(
            x in line
            for x in (
                "black_start:",
                "freeze_start:",
                "freeze_end:",
                "silence_start:",
                "silence_end:",
            )
        )
    ]
    report = {
        "passed": all(checks.values()),
        "checks": checks,
        "video_frames": int(video["nb_read_frames"]),
        "expected_frames": timeline.total_frames,
        "video_duration": video.get("duration"),
        "container_duration": data["format"].get("duration"),
        "audio": audio,
        "audio_packet_gaps": packet_gaps,
        "suspected_black_freeze_silence": events,
        "audio_listened": False,
        "note": "Signal/packet checks do not establish lip sync or perceptual audio quality.",
        "preview_sha256": file_hash(path),
        "timeline_version": timeline.version,
    }
    write_json(directory / "technical_report.json", report)
    if not report["passed"]:
        raise RuntimeError(f"Technical check failed: {checks}")
    return report
