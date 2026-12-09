"""Extract frames and proxies with source evidence."""

import json
import re
from pathlib import Path

from ..project import validate_span
from ..schemas import Evidence
from ..util import command, digest, file_hash, write_json


def sample(asset, span, directory, count=8, long_edge=512):
    validate_span(asset, span)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    step = int(1 / asset.fps.value / asset.time_base.value)
    frame_count = (span.out_pts - span.in_pts) // step
    count = min(count, frame_count, 8)
    # Midpoints avoid sampling the next shot at an exclusive endpoint.
    points = [span.in_pts + ((2 * i + 1) * frame_count // (2 * count)) * step for i in range(count)]
    result = []
    for pts in points:
        key = digest([asset.sha256, pts, long_edge, "sample-v1"])
        image = directory / f"{key[:24]}.jpg"
        meta = image.with_suffix(".json")
        if meta.exists() and image.exists():
            evidence = Evidence.model_validate_json(meta.read_text())
            if file_hash(image) == evidence.sha256:
                result.append(evidence)
                continue
        seconds = float((pts - asset.start_pts) * asset.time_base.value)
        filt = f"showinfo,scale=w='min({long_edge},iw)':h='min({long_edge},ih)':force_original_aspect_ratio=decrease"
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
                f"{seconds:.9f}",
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
                str(image),
            ],
            log=image.with_suffix(".log"),
        )
        matches = re.findall(r"\bn:\s*0\s+pts:\s*(-?\d+)", run.stderr)
        if not matches:
            raise RuntimeError("Could not verify actual sampled source PTS")
        actual = int(matches[0])
        if not span.in_pts <= actual < span.out_pts:
            raise RuntimeError(f"Sample PTS {actual} outside requested interval")
        evidence = Evidence(
            path=str(image), sha256=file_hash(image), requested_pts=pts, actual_pts=actual
        )
        write_json(meta, evidence)
        result.append(evidence)
    return result


def make_proxy(asset, span, directory):
    """Scoped 512px proxy + affine map; evidence still samples original PTS."""
    validate_span(asset, span)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    key = digest([asset.sha256, span.model_dump(), "proxy-v1"])
    output = directory / f"{key[:24]}.mp4"
    meta = output.with_suffix(".json")
    if output.exists() and meta.exists():
        record = json.loads(meta.read_text())
        if file_hash(output) == record["sha256"]:
            return record
    start = float((span.in_pts - asset.start_pts) * asset.time_base.value)
    duration = float((span.out_pts - span.in_pts) * asset.time_base.value)
    command(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-threads",
            "2",
            "-ss",
            f"{start:.9f}",
            "-i",
            asset.path,
            "-t",
            f"{duration:.9f}",
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            "scale=512:-2,fps=15,setpts=PTS-STARTPTS",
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
