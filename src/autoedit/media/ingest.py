"""Probe inputs and register assets with their source time base."""

import json
from pathlib import Path

from ..schemas import Asset, Rational
from ..util import cached_record, command, digest, file_hash, write_json


def ffprobe(path, *extra):
    return json.loads(command(["ffprobe", "-v", "error", *extra, "-of", "json", str(path)]).stdout)


def ingest(path, directory, store, *, cache_dir=None):
    """Reuse verified source metadata while keeping the current run's names and paths."""
    path = Path(path).resolve(strict=True)
    directory = Path(directory)
    sha = file_hash(path)
    aid = "a_" + sha[:20]
    probe_path = directory / f"{aid}_probe.json"
    cache = Path(cache_dir) / f"{sha}.json" if cache_dir else probe_path
    record = cached_record(cache)
    signature = record.pop("probe_digest", None)
    reused = signature == digest(["cfr-probe-v1", sha, record])
    if reused:
        record["asset"].update(path=str(path), probe_path=str(probe_path))
        record["ffprobe"].get("format", {})["filename"] = str(path)
    else:
        record = _probe(path, sha, aid, probe_path)
    asset = Asset.model_validate(record["asset"])
    record["probe_digest"] = digest(["cfr-probe-v1", sha, record])
    if not reused and cache != probe_path:
        write_json(cache, record)
    if cache != probe_path or not reused or signature != record["probe_digest"]:
        write_json(probe_path, record)
    store.register(asset)
    return asset


def _probe(path, sha, aid, probe_path):
    data = ffprobe(path, "-show_streams", "-show_format")
    videos = [s for s in data["streams"] if s["codec_type"] == "video"]
    if len(videos) != 1:
        raise ValueError("Exactly one video stream per asset is supported")
    stream = videos[0]
    if int(stream.get("tags", {}).get("rotate", 0)) or any(
        x.get("rotation", 0) for x in stream.get("side_data_list", [])
    ):
        raise ValueError("Rotated input requires explicit normalization/mapping before ingest")
    tb = Rational.parse(stream["time_base"])
    fps = Rational.parse(stream["avg_frame_rate"])
    packets = ffprobe(
        path, "-select_streams", "v:0", "-show_packets", "-show_entries", "packet=pts,duration"
    )["packets"]
    if any("pts" not in p for p in packets):
        raise ValueError("Packet PTS missing; exact source mapping unavailable")
    points = sorted(int(p["pts"]) for p in packets)
    step = 1 / fps.value / tb.value
    if (
        step.denominator != 1
        or len(points) < 2
        or any(b - a != step for a, b in zip(points, points[1:]))
    ):
        raise ValueError("Input is VFR or has discontinuous PTS; normalization not implemented")
    asset = Asset(
        asset_id=aid,
        sha256=sha,
        path=str(path),
        time_base=tb,
        fps=fps,
        start_pts=points[0],
        end_pts=points[-1] + int(step),
        frame_count=len(points),
        width=stream["width"],
        height=stream["height"],
        has_audio=any(s["codec_type"] == "audio" for s in data["streams"]),
        cfr_verified=True,
        probe_path=str(probe_path),
    )
    return {
        "asset": asset.model_dump(),
        "ffprobe": data,
        "cfr_validation": {
            "method": "all_video_packet_pts_sorted",
            "packet_count": len(points),
            "step_pts": int(step),
        },
    }
