"""Query-conditioned frame selection during evidence retrieval."""

import base64
from pathlib import Path
from urllib.parse import urlparse

import httpx

from ..util import digest, write_json
from .sampling import sample, sample_midpoints, source_frames

INSPECTION_EDGE = 800


def _query_coverage(query, report):
    if report is None:
        # Old CLIP services can safely fit at most 75 one-byte tokens plus BOS/EOS.
        if len(query.encode()) > 75:
            raise ValueError("Missing long-query coverage. Restart the updated frame selector.")
        return None
    if not isinstance(report, dict):
        raise ValueError("Invalid query coverage")
    total = report.get("content_tokens")
    limit = report.get("max_length")
    windows = report.get("windows")
    groups = report.get("windows_per_section")
    if (
        type(total) is not int
        or total <= 0
        or report.get("input_tokens") != total + 2
        or type(limit) is not int
        or not isinstance(windows, list)
        or not isinstance(groups, list)
        or any(type(count) is not int or count < 1 for count in groups)
        or sum(groups) != len(windows)
        or report.get("covered_tokens") != total
    ):
        raise ValueError("Incomplete query coverage")
    covered = 0
    for span in windows:
        if not isinstance(span, list) or len(span) != 2 or any(type(i) is not int for i in span):
            raise ValueError("Invalid query window")
        start, end = span
        if not 0 <= start <= covered < end <= total or end - start + 2 > limit:
            raise ValueError("Invalid query window or gap in query coverage")
        covered = end
    if covered != total:
        raise ValueError("Missing query tail")
    return report


def select_frames(config, asset, span, directory, query, *, long_edge, count=8, section_starts=()):
    settings = config.data["retrieval"].get("frame_selection", {})
    strategy = settings.get("strategy", "uniform")
    cache = source_frames(config, directory)
    stats = {"reused": 0, "extracted": 0}
    coverage = None
    if strategy == "uniform":
        frames = sample(asset, span, cache, count=count, long_edge=long_edge, stats=stats)
        indices = list(range(len(frames)))
    elif strategy in {"clip_topk", "tspo"}:
        url = settings["endpoint"]
        parsed = urlparse(url)
        if parsed.scheme != "http" or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Frame selector requires a local HTTP endpoint")
        pool_size = settings.get("candidate_count", 32)
        if not count <= pool_size <= 256:
            raise ValueError("candidate_count must be between the evidence budget and 256")
        frames = sample_midpoints(asset, span, cache, pool_size, long_edge, stats)
        k = min(count, len(frames))
        payload = {
            "strategy": strategy,
            "query": query,
            "section_starts": list(section_starts),
            "k": k,
            "images": [base64.b64encode(Path(f.path).read_bytes()).decode() for f in frames],
        }
        with httpx.Client(trust_env=False, timeout=120) as client:
            response = client.post(url, json=payload)
            response.raise_for_status()
        result = response.json()
        indices = result["indices"]
        if (
            not isinstance(indices, list)
            or len(indices) != k
            or any(type(i) is not int or not 0 <= i < len(frames) for i in indices)
            or sorted(set(indices)) != indices
        ):
            raise ValueError("Frame selector must return k distinct indices in source order")
        coverage = _query_coverage(query, result.get("query_coverage"))
    else:
        raise ValueError(f"Unknown frame selection strategy {strategy!r}")
    selected = [frames[i] for i in indices]
    key = digest(
        [strategy, query, section_starts, span.model_dump(), long_edge, count, len(frames)]
    )
    write_json(
        Path(directory) / f"selection_{key[:20]}.json",
        {
            "strategy": strategy,
            "query": query,
            "section_starts": list(section_starts),
            "query_coverage": coverage,
            "source_span": span.model_dump(),
            "long_edge": long_edge,
            "source_frames": stats,
            "candidate_pts": [f.actual_pts for f in frames],
            "indices": indices,
            "selected_pts": [f.actual_pts for f in selected],
        },
    )
    return selected
