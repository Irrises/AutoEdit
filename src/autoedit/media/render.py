"""Render a committed timeline with FFmpeg."""

from fractions import Fraction
from pathlib import Path

from ..util import cached_record, command, digest, file_hash, write_json
from .quality import technical_check
from .sampling import seek_before


def render(timeline, store, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    out = directory / f"preview_v{timeline.version:03d}.mp4"
    manifest_path = directory / "render_manifest.json"
    version = command(["ffmpeg", "-version"]).stdout.splitlines()[0]
    assets = {
        aid: store.asset(aid, timeline.project_id)
        for aid in dict.fromkeys(c.span.asset_id for c in timeline.clips)
    }
    for asset in assets.values():
        if file_hash(asset.path) != asset.sha256:
            raise ValueError("Source content changed since ingest")
    render_key = digest([timeline.model_dump(), version, "render-v5"])
    if out.is_file():
        manifest = cached_record(manifest_path)
        check = cached_record(directory / "technical_report.json")
        if (
            manifest.get("render_key") == render_key
            and manifest.get("path") == str(out)
            and manifest.get("sha256") == file_hash(out)
            and isinstance(check.get("checks"), dict)
            and check["checks"].get("cfr_pts_grid")
            and check.get("passed")
            and manifest.get("technical_passed")
            and check.get("timeline_version")
            == manifest.get("timeline_version")
            == timeline.version
            and check.get("preview_sha256") == manifest["sha256"]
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
        asset = assets[clip.span.asset_id]
        duration = float((clip.span.out_pts - clip.span.in_pts) * asset.time_base.value)
        output_seconds = float(clip.duration_frames / fps)
        samples = round(clip.output_end_frame * 48000 / fps) - round(
            clip.output_start_frame * 48000 / fps
        )
        key = digest([asset.sha256, clip.model_dump(), spec.model_dump(), version, "segment-v4"])
        segment = directory / f"segment_{index:03d}_{key[:10]}.mov"
        marker = segment.with_suffix(".json")
        record = cached_record(marker)
        cached = (
            segment.is_file()
            and record.get("key") == key
            and record.get("sha256") == file_hash(segment)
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
                seek_before(asset, clip.span.in_pts),
                "-copyts",
                "-i",
                asset.path,
            ]
            has_audio = asset.has_audio and spec.missing_audio != "mute"
            if not has_audio and spec.missing_audio != "mute":
                args += ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]
            vf = (
                f"trim=start_pts={clip.span.in_pts}:end_pts={clip.span.out_pts},"
                f"setpts=PTS-STARTPTS,fps={fps},"
                f"scale={spec.width}:{spec.height}:force_original_aspect_ratio=decrease,"
                f"pad={spec.width}:{spec.height}:(ow-iw)/2:(oh-ih)/2,setsar=1,"
                f"tpad=stop_mode=clone:stop_duration=0.1,trim=end_frame={clip.duration_frames}"
            )
            filters = f"[0:v:0]{vf}[v]"
            if spec.missing_audio != "mute":
                ai = "0:a:0" if has_audio else "1:a:0"
                fade = min(clip.edge_fade_ms / 1000, output_seconds / 2)
                # Preserve the original attack for intact clips. A partial edit starts
                # on the requested video timestamp even if the audio track starts earlier.
                audio_trim = f"duration={duration:.9f}"
                if has_audio and (clip.span.in_pts, clip.span.out_pts) != (
                    asset.start_pts,
                    asset.end_pts,
                ):
                    begin = float(clip.span.in_pts * asset.time_base.value)
                    audio_trim = f"start={begin:.9f}:end={begin + duration:.9f}"
                filters += (
                    f";[{ai}]atrim={audio_trim},asetpts=PTS-STARTPTS,aresample=48000,"
                    f"aformat=sample_fmts=s16:channel_layouts=stereo,volume={clip.gain},apad,"
                    f"atrim=end_sample={samples}"
                )
                if fade > 0:
                    filters += f",afade=t=in:d={fade:.6f},afade=t=out:st={output_seconds - fade:.6f}:d={fade:.6f}"
                filters += "[a]"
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
