"""Render a committed timeline with FFmpeg."""

import json
from fractions import Fraction
from pathlib import Path

from ..util import command, digest, file_hash, write_json
from .quality import technical_check


def render(timeline, store, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / f"preview_v{timeline.version:03d}.mp4"
    manifest_path = directory / "render_manifest.json"
    version = command(["ffmpeg", "-version"]).stdout.splitlines()[0]
    render_key = digest([timeline.model_dump(), version, "render-v3"])
    if out.exists() and manifest_path.exists() and (directory / "technical_report.json").exists():
        manifest = json.loads(manifest_path.read_text())
        check = json.loads((directory / "technical_report.json").read_text())
        if (
            manifest["render_key"] == render_key
            and manifest["sha256"] == file_hash(out)
            and check.get("checks", {}).get("cfr_pts_grid")
        ):
            store.db.execute(
                "UPDATE render_queue SET state='done' WHERE project=? AND version=?",
                (timeline.project_id, timeline.version),
            )
            return manifest
    segments = []
    spec = timeline.output
    fps = Fraction(spec.fps_num, spec.fps_den)
    for index, clip in enumerate(timeline.clips):
        asset = store.asset(clip.span.asset_id)
        if file_hash(asset.path) != asset.sha256:
            raise ValueError("Source content changed since ingest")
        start = float((clip.span.in_pts - asset.start_pts) * asset.time_base.value)
        duration = float((clip.span.out_pts - clip.span.in_pts) * asset.time_base.value)
        output_seconds = float(clip.duration_frames / fps)
        samples = round(clip.output_end_frame * 48000 / fps) - round(
            clip.output_start_frame * 48000 / fps
        )
        key = digest([asset.sha256, clip.model_dump(), spec.model_dump(), version, "segment-v2"])
        segment = directory / f"segment_{index:03d}_{key[:10]}.mov"
        marker = segment.with_suffix(".json")
        cached = (
            segment.exists()
            and marker.exists()
            and json.loads(marker.read_text()).get("sha256") == file_hash(segment)
        )
        if not cached:
            args = [
                "ffmpeg",
                "-hide_banner",
                "-v",
                "warning",
                "-y",
                "-threads",
                "2",
                "-ss",
                f"{start:.9f}",
                "-i",
                asset.path,
            ]
            has_audio = asset.has_audio and spec.missing_audio != "mute"
            if not has_audio and spec.missing_audio != "mute":
                args += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]
            vf = (
                f"trim=duration={duration:.9f},setpts=PTS-STARTPTS,fps={fps},"
                f"scale={spec.width}:{spec.height}:force_original_aspect_ratio=decrease,"
                f"pad={spec.width}:{spec.height}:(ow-iw)/2:(oh-ih)/2,setsar=1,"
                f"tpad=stop_mode=clone:stop_duration=0.1,trim=end_frame={clip.duration_frames}"
            )
            filters = f"[0:v:0]{vf}[v]"
            if spec.missing_audio != "mute":
                ai = "0:a:0" if has_audio else "1:a:0"
                fade = min(clip.edge_fade_ms / 1000, output_seconds / 2)
                filters += (
                    f";[{ai}]atrim=duration={duration:.9f},asetpts=PTS-STARTPTS,aresample=48000,"
                    f"aformat=sample_fmts=s16:channel_layouts=stereo,volume={clip.gain},apad,"
                    f"atrim=end_sample={samples},"
                    f"afade=t=in:d={fade:.6f},afade=t=out:st={output_seconds - fade:.6f}:d={fade:.6f}[a]"
                )
            args += ["-filter_complex_threads", "1", "-filter_complex", filters, "-map", "[v]"]
            if spec.missing_audio != "mute":
                args += ["-map", "[a]", "-c:a", "pcm_s16le"]
            args += [
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-threads",
                "4",
                "-video_track_timescale",
                str(fps.numerator),
                str(segment),
            ]
            command(args, log=directory / f"segment_{index:03d}.log")
            write_json(marker, {"sha256": file_hash(segment), "clip_id": clip.clip_id, "key": key})
        segments.append(segment)
    concat = directory / "concat.txt"
    # Segment names are generated internally; no user text enters concat syntax.
    concat.write_text(
        "".join(
            f"file '{p.name}'\nduration {float(c.duration_frames / fps):.9f}\n"
            for p, c in zip(segments, timeline.clips)
        )
    )
    temp = out.with_suffix(".partial.mp4")
    # The concat demuxer rounds starts to microseconds. Re-clock encoded
    # packets on their native ticks without changing their presentation order.
    args = [
        "ffmpeg",
        "-hide_banner",
        "-v",
        "warning",
        "-y",
        "-f",
        "concat",
        "-safe",
        "1",
        "-i",
        str(concat),
        "-c:v",
        "copy",
        "-video_track_timescale",
        str(fps.numerator),
    ]
    if spec.missing_audio != "mute":
        args += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
    else:
        args += ["-an"]
    args += ["-movflags", "+faststart", str(temp)]
    command(args, log=directory / "encode.log")
    temp.replace(out)
    technical = technical_check(out, timeline, directory)
    manifest = {
        "path": str(out),
        "sha256": file_hash(out),
        "render_key": render_key,
        "ffmpeg": version,
        "timeline_version": timeline.version,
        "total_frames": timeline.total_frames,
        "source_mapping": [
            {
                "clip_id": c.clip_id,
                "span": c.span.model_dump(),
                "output_start_frame": c.output_start_frame,
                "output_end_frame": c.output_end_frame,
                "quantization_error_seconds": c.quantization_error_seconds,
            }
            for c in timeline.clips
        ],
        "technical_report": str(directory / "technical_report.json"),
        "technical_passed": technical["passed"],
    }
    write_json(manifest_path, manifest)
    store.db.execute(
        "UPDATE render_queue SET state='done' WHERE project=? AND version=?",
        (timeline.project_id, timeline.version),
    )
    return manifest
