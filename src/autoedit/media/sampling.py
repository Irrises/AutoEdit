"""Extract frames and proxies with source evidence."""

import re
from pathlib import Path
from uuid import uuid4

from ..project import validate_span
from ..schemas import Evidence
from ..util import cached_record, command, digest, file_hash, write_json

SAMPLE_VERSION = "sample-v2"


class EvidenceError(ValueError):
    """Source evidence is unavailable or no longer matches the inspected frames."""


def restore_frame(asset, frame, directory, long_edge):
    """Verify a stored reference after a checkpoint. Never silently substitute a new image."""
    try:
        if Path(frame.path).is_file() and file_hash(frame.path) == frame.sha256:
            return frame
        if file_hash(asset.path) != asset.sha256:
            raise EvidenceError("Source content changed since ingest")
        restored = sample_at(asset, frame.actual_pts, directory, long_edge)
    except (OSError, ValueError, RuntimeError) as exc:
        raise EvidenceError(
            f"Cannot restore {asset.asset_id} at PTS {frame.actual_pts}: {exc}"
        ) from exc
    if restored.sha256 != frame.sha256:
        raise EvidenceError(
            f"{asset.asset_id} at PTS {frame.actual_pts}: image changed since inspection"
        )
    return restored


def seek_before(asset, pts):
    """Seek coarsely, leaving a frame for rounding. trim uses original video PTS."""
    offset = (pts - asset.start_pts) * asset.time_base.value
    return f"{max(0, float(offset - 1 / asset.fps.value)):.9f}"


def source_frames(config, fallback):
    """Share only source JPEGs within a workspace. Run-specific decisions stay local."""
    if not hasattr(config, "path_for"):
        return Path(fallback)
    return config.path_for("run_root") / "visual_bank" / "frames"


def sample(asset, span, directory, count=8, long_edge=512, stats=None):
    return sample_midpoints(asset, span, directory, min(count, 8), long_edge, stats)


def sample_midpoints(asset, span, directory, count, long_edge, stats=None):
    """Extract evenly spaced source frames, capped by the number of available frames."""
    if count < 1:
        raise ValueError("Frame count must be positive")
    validate_span(asset, span)
    step = int(1 / asset.fps.value / asset.time_base.value)
    frame_count = (span.out_pts - span.in_pts) // step
    count = min(count, frame_count)
    # Midpoints avoid sampling the next shot at an exclusive endpoint.
    points = [span.in_pts + ((2 * i + 1) * frame_count // (2 * count)) * step for i in range(count)]
    return [sample_at(asset, pts, directory, long_edge, stats) for pts in points]


def sample_at(asset, pts, directory, long_edge, stats=None):
    """Return the requested CFR frame. Publish the verified image before its metadata."""
    step = 1 / asset.fps.value / asset.time_base.value
    if (
        not asset.cfr_verified
        or not asset.start_pts <= pts < asset.end_pts
        or (pts - asset.start_pts) % step
    ):
        raise ValueError("Sample must be on the source frame grid")
    key = digest([asset.sha256, pts, long_edge, SAMPLE_VERSION])
    image = Path(directory) / f"{key[:24]}.jpg"
    meta = image.with_suffix(".json")
    try:
        frame = Evidence.model_validate_json(meta.read_bytes())
        if (
            Path(frame.path) == image
            and frame.requested_pts == frame.actual_pts == pts
            and file_hash(image) == frame.sha256
        ):
            if stats is not None:
                stats["reused"] += 1
            return frame
    except (FileNotFoundError, ValueError):
        pass
    image.parent.mkdir(parents=True, exist_ok=True)
    tmp = image.with_name(f".{image.stem}.{uuid4().hex}.jpg")
    try:
        filt = (
            f"trim=start_pts={pts},showinfo,"
            f"scale=w='min({long_edge},iw)':h='min({long_edge},ih)':force_original_aspect_ratio=decrease"
        )
        run = command(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "info",
                "-y",
                "-threads",
                "2",
                "-ss",
                seek_before(asset, pts),
                "-copyts",
                "-i",
                asset.path,
                "-map",
                "0:v:0",
                "-vf",
                filt,
                "-frames:v",
                "1",
                "-threads",
                "2",
                str(tmp),
            ],
            log=image.with_suffix(".log"),
        )
        matches = re.findall(r"\bn:\s*0\s+pts:\s*(-?\d+)", run.stderr)
        if not matches:
            raise RuntimeError("Could not verify actual sampled source PTS")
        actual = int(matches[0])
        if actual != pts:
            raise RuntimeError(f"Sample PTS {actual} differs from requested PTS {pts}")
        evidence = Evidence(
            path=str(image), sha256=file_hash(tmp), requested_pts=pts, actual_pts=actual
        )
        tmp.replace(image)
        write_json(meta, evidence)
        if stats is not None:
            stats["extracted"] += 1
        return evidence
    finally:
        tmp.unlink(missing_ok=True)


def make_proxy(asset, span, directory):
    """Scoped 512px proxy + affine map; evidence still samples original PTS."""
    validate_span(asset, span)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    key = digest([asset.sha256, span.model_dump(), "proxy-v2"])
    output = directory / f"{key[:24]}.mp4"
    meta = output.with_suffix(".json")
    record = cached_record(meta)
    if (
        output.is_file()
        and record.get("path") == str(output)
        and record.get("source_span") == span.model_dump()
        and record.get("source_time_base") == asset.time_base.model_dump()
        and file_hash(output) == record.get("sha256")
    ):
        return record
    command(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-threads",
            "2",
            "-ss",
            seek_before(asset, span.in_pts),
            "-copyts",
            "-i",
            asset.path,
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            f"trim=start_pts={span.in_pts}:end_pts={span.out_pts},setpts=PTS-STARTPTS,scale=512:-2,fps=15",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "25",
            "-threads",
            "2",
            str(output),
        ],
        log=output.with_suffix(".log"),
    )
    record = {
        "path": str(output),
        "sha256": file_hash(output),
        "source_span": span.model_dump(),
        "source_time_base": asset.time_base.model_dump(),
        "proxy_fps": "15/1",
        "mapping": "source_pts = span.in_pts + proxy_seconds / source_time_base; round to source frame grid",
        "scope": "proxy only; actual evidence PTS recorded from original frames",
    }
    write_json(meta, record)
    return record
