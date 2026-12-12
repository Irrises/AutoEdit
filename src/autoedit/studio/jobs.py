"""Read-only views of Studio jobs, without raw model receipts or filesystem manifests."""

import json
from functools import lru_cache
from pathlib import Path

from ..util import file_hash


def read_record(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def job_summary(folder, directory, active):
    job_id = folder.name
    status = read_record(folder / "status.json")
    report = read_record(directory / "run_report.json")
    brief = read_record(folder / "brief.json")
    state = report.get("status", status.get("status", "interrupted"))
    if state in {"queued", "running"} and job_id not in active and not report:
        state = "interrupted"
    progress = read_record(directory / "progress.json")
    return {
        "id": job_id,
        "title": brief.get("theme", "").strip().split("\n")[0][:100],
        "created": int((folder / "brief.json").stat().st_mtime),
        "operation": report.get(
            "operation", progress.get("operation", brief.get("operation", "auto"))
        ),
        "status": state,
    }


@lru_cache(maxsize=128)
def _checksum(path, size, mtime_ns, ctime_ns):
    return file_hash(path)


def media_file(directory, report, kind):
    """Allow only a matching delivery or an explicitly identified review copy."""
    version = report.get("timeline_version")
    artifact = report.get("artifact") or {}
    if (
        not version
        or artifact.get("timeline_version") != version
        or not artifact.get("technical_passed")
    ):
        return None
    review = read_record(directory / f"review_v{version:03d}.json")
    if (
        review.get("timeline_version") != version
        or review.get("preview_sha256") != artifact.get("sha256")
        or not isinstance(review.get("issues"), list)
    ):
        return None
    if kind == "video" and report.get("status") == "complete":
        if any(i.get("severity") == "blocking" for i in review["issues"]):
            return None
        path = directory / "final.mp4"
        segments = read_record(directory / "segments.json")
        if segments.get("timeline_version") != version or segments.get(
            "video_sha256"
        ) != artifact.get("sha256"):
            return None
    elif kind == "preview" and report.get("status") == "needs_review":
        path = directory / f"render_v{version:03d}" / f"preview_v{version:03d}.mp4"
    else:
        return None
    if not path.is_file() or not path.resolve().is_relative_to(directory.resolve()):
        return None
    stat = path.stat()
    if _checksum(path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns) == artifact.get("sha256"):
        return path
    return None


def job_detail(folder, directory, active):
    summary = job_summary(folder, directory, active)
    status = read_record(folder / "status.json")
    progress = read_record(directory / "progress.json")
    report = read_record(directory / "run_report.json")
    detail = status.get("detail", "")
    if report:
        detail = report.get("error") or report.get("feedback", "")
    if summary["status"] == "interrupted" and not detail:
        detail = "任务已中断。有检查点的任务可用 autoedit resume 恢复。"
    usage = report.get("usage") or progress.get("stats", {})
    result = dict(
        summary,
        detail=detail,
        stage=progress.get("stage"),
        video=None,
        preview=None,
        segments=[],
        issues=[],
        model_calls=usage.get("model_calls", 0),
        tool_calls=usage.get("tool_calls", 0),
        brief=read_record(folder / "brief.json"),
        sources=read_record(folder / "sources.json").get("items", []),
    )
    version = report.get("timeline_version")
    if not version or report.get("status") not in ("complete", "needs_review"):
        return result
    kind = "video" if report["status"] == "complete" else "preview"
    if not media_file(directory, report, kind):
        if kind == "video":
            result.update(status="failed", detail="交付文件缺失或与当前版本不匹配，请重新导出。")
        return result
    result[kind] = f"/api/jobs/{folder.name}/{kind}"
    result["version"] = version
    timeline = read_record(directory / f"timeline_v{version:03d}.json")
    if timeline.get("version") != version:
        return result
    spec = timeline["output"]
    fps = spec["fps_num"] / spec["fps_den"]
    result.update(width=spec["width"], height=spec["height"], fps=fps)
    assets = {a["asset_id"]: a for a in read_record(directory / "assets.json")}
    for clip in timeline["clips"]:
        span = clip["span"]
        asset = assets.get(span["asset_id"])
        if not asset:
            continue
        tb = asset["time_base"]["num"] / asset["time_base"]["den"]
        result["segments"].append(
            {
                "source_file": Path(asset["path"]).name,
                "source_range": [
                    (span[key] - asset["start_pts"]) * tb for key in ("in_pts", "out_pts")
                ],
                "output": [clip[key] / fps for key in ("output_start_frame", "output_end_frame")],
            }
        )
    review = read_record(directory / f"review_v{version:03d}.json")
    if (
        review.get("timeline_version") == version
        and review.get("preview_sha256") == report["artifact"]["sha256"]
    ):
        result["issues"] = [
            {
                "time": issue["start_frame"] / fps,
                "severity": issue["severity"],
                "description": issue["description"],
                "action": issue["suggested_action"],
            }
            for issue in review["issues"]
        ]
        result["summary"] = review["summary"]
        result["sample_count"] = len(review.get("sampled_output_frames", []))
        result["glitches"] = len(review.get("glitches", []))
        if result["issues"] and result["detail"].startswith("{"):
            result["detail"] = "审片发现问题，请在预览中核对标记的画面。"
    return result
