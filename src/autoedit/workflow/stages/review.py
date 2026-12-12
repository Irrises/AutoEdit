"""Review nodes for the editing graph."""

import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

from ... import agents
from ...agents.ordering import slots_in_theme, storyboard_slots
from ...library.windows import contact_sheet
from ...media import ingest, sample
from ...project import span_seconds
from ...schemas import ReviewIssue
from ...util import canonical, file_hash, write_json
from ..context import RunContext
from ..operations import check_whole_sources, checked_cuts, edit_fingerprint, timeline_segments
from ..state import State


def _review_frames(timeline, strips):
    positions = set()
    for clip in timeline.clips:
        start, end = clip.output_start_frame, clip.output_end_frame
        positions.add((start + end) // 2)
        if strips or start:
            positions.add(start)
        if strips or end < timeline.total_frames:
            positions.add(end - 1)
    return sorted(positions)


def _review_images(timeline, preview, folder, mode):
    # For long timelines use numbered strips rather than dropping clips to fit eight images.
    structural = mode in {"order_sources", "assemble_storyboard"}
    strips = structural or len(_review_frames(timeline, False)) > 8
    positions = _review_frames(timeline, strips)
    rows, locations, frames = [], [], {}
    for index, clip in enumerate(timeline.clips, 1):
        row = []
        for frame in positions:
            if not clip.output_start_frame <= frame < clip.output_end_frame:
                continue
            span = span_seconds(preview, frame / preview.fps.value, (frame + 1) / preview.fps.value)
            (image,) = sample(preview, span, folder / "frames", count=1)
            frames[frame] = image
            row.append(image)
            locations.append(
                {
                    "output_frame": frame,
                    "position": index,
                    "beat_id": clip.beat_id,
                    "clip": clip.clip_id,
                    "preview_pts": image.actual_pts,
                }
            )
        rows.append((f"P{index}", preview, row))
    if not strips:
        return frames, locations, list(frames.values())
    per_page = (len(rows) + 7) // 8
    sheets = [
        contact_sheet(rows[i : i + per_page], folder / "sheets", output_frames=True)
        for i in range(0, len(rows), per_page)
    ]
    return frames, locations, sheets


def reviewer(ctx: RunContext, state: State) -> dict:
    timeline = ctx.service.current(ctx.run_id)
    artifact = state["artifact"]
    technical = json.loads(Path(artifact["technical_report"]).read_text())
    if (
        state["timeline_version"] != timeline.version
        or file_hash(artifact["path"]) != artifact["sha256"]
        or not technical["passed"]
        or artifact["timeline_version"] != timeline.version
        or technical["timeline_version"] != timeline.version
        or technical["preview_sha256"] != artifact["sha256"]
    ):
        raise ValueError("Technical results do not match the timeline and preview under review")
    mode = state.get("operation", "free_edit")
    if mode == "remove_freezes":
        detection = json.loads((ctx.directory / "freeze_ranges.json").read_text())
        cuts = checked_cuts(timeline, state, ctx.store, detection)
        report = {
            "timeline_version": timeline.version,
            "preview_sha256": artifact["sha256"],
            "summary": "Verified chronological source coverage, removed intervals and encoded frame count.",
            "glitches": cuts["glitches"],
            "issues": [],
            "coverage": "Decoded video and audio, source interval complement and frame counts; signal-based freeze detection.",
            "audio_listened": False,
        }
        write_json(ctx.directory / f"review_v{timeline.version:03d}.json", report)
        write_json(ctx.directory / "review.json", report)
        return {"review": report, "route": "deliver", "status": "running"}
    if mode in {"order_sources", "assemble_storyboard"}:
        check_whole_sources(timeline, state)
    preview = ingest(artifact["path"], ctx.directory / "preview_assets", ctx.store)
    frames, locations, evidence = _review_images(
        timeline, preview, ctx.directory / f"review_v{timeline.version:03d}", mode
    )
    positions = list(frames)
    context = {
        "checks": technical["checks"],
        "preview_time_base": preview.time_base.model_dump(),
        "output_fps": preview.fps.model_dump(),
        "sampled_output_frames": positions,
        "audio_listened": False,
        "sample_locations": [
            {
                "row": f"P{index}",
                "output_frames": [v["output_frame"] for v in locations if v["position"] == index],
            }
            for index in range(1, len(timeline.clips) + 1)
        ]
        if len(frames) > 8 or mode in {"order_sources", "assemble_storyboard"}
        else locations,
        "video_transitions": "hard cuts",
        "edge_fade_ms_applies_to": "audio samples only",
    }
    if mode in {"order_sources", "assemble_storyboard"}:
        slots = storyboard_slots(ctx.brief) if mode == "assemble_storyboard" else []
        if slots_in_theme(ctx.brief, slots):
            slots = [f"Brief.theme slot {i + 1}" for i in range(len(slots))]
        context["verified_whole_source_order"] = [
            {
                "row": f"P{i}",
                "source_file": segment["source_file"],
                "output_frames": [clip.output_start_frame, clip.output_end_frame],
                "requirement": slots[i - 1] if slots else None,
            }
            for i, (clip, segment) in enumerate(
                zip(timeline.clips, timeline_segments(timeline, ctx.store), strict=True), 1
            )
        ]
        context["verified_structure"] = {
            "whole_sources": True,
            "distinct_sources": True,
            "clip_count": len(timeline.clips),
        }
        context["delivery"] = "segments.json is serialized from this timeline at final export."
    review_cache = {}
    visual = agents.review(
        ctx.model,
        ctx.brief,
        timeline,
        context,
        evidence,
        preview_sha256=artifact["sha256"],
        receipt=review_cache,
    )
    issues = []
    for finding in visual.findings:
        if not 0 <= finding.start_frame < finding.end_frame <= timeline.total_frames:
            raise ValueError("Reviewer returned an out-of-range finding")
        fields = finding.model_dump(exclude={"explicit_requirement_violated"})
        if finding.explicit_requirement_violated:
            fields["severity"] = "blocking"
        issues.append(
            ReviewIssue(
                **fields,
                timeline_version=timeline.version,
                preview_sha256=artifact["sha256"],
                evidence=[
                    image
                    for f, image in frames.items()
                    if finding.start_frame <= f < finding.end_frame
                ],
            )
        )
    blocking = [i for i in issues if i.severity == "blocking"]
    report = {
        "timeline_version": timeline.version,
        "preview_sha256": artifact["sha256"],
        "summary": visual.summary,
        "review_cache": review_cache,
        "issues": [i.model_dump() for i in issues],
        "sampled_output_frames": positions,
        "audio_listened": False,
        "sample_locations": locations,
        "coverage": "Sparse boundary and interior frames. No exhaustive frame or audio review.",
    }
    write_json(ctx.directory / f"review_v{timeline.version:03d}.json", report)
    write_json(ctx.directory / "review.json", report)
    if blocking:
        repairs = state.get("repairs", 0)
        route = (
            ("director" if any(i.category == "content" for i in blocking) else "editor")
            if repairs < ctx.config.budgets.max_review_repairs
            else "stop"
        )
        if mode in {"order_sources", "assemble_storyboard"} and route != "stop":
            route = "editor"
        feedback = canonical(
            {
                "previous_choices": [
                    {"clip": c.clip_id, "beat_id": c.beat_id, "span": c.span.model_dump()}
                    for c in timeline.clips
                ],
                "findings": [i.model_dump(exclude={"evidence"}) for i in blocking],
            }
        )
        return {
            "review": report,
            "blocked_edits": {
                **state.get("blocked_edits", {}),
                edit_fingerprint(timeline): timeline.version,
            },
            "repairs": repairs + 1,
            "route": route,
            "status": "needs_review",
            "feedback": feedback,
        }
    return {"review": report, "route": "deliver", "status": "running"}


def deliver(ctx: RunContext, state: State) -> dict:
    artifact = state["artifact"]
    if (
        file_hash(artifact["path"]) != artifact["sha256"]
        or artifact["timeline_version"] != state["timeline_version"]
        or state["review"]["timeline_version"] != state["timeline_version"]
    ):
        raise ValueError("Artifact/review is stale")
    if not artifact["technical_passed"] or state["review"]["preview_sha256"] != artifact["sha256"]:
        raise ValueError("Delivery requires a passing review for this render")
    if any(i["severity"] == "blocking" for i in state["review"]["issues"]):
        raise ValueError("Cannot deliver a preview with unresolved blocking findings")
    timeline = ctx.service.current(ctx.run_id)
    if timeline.version != state["timeline_version"]:
        raise ValueError("Timeline changed since review")
    segments = {
        "timeline_version": timeline.version,
        "video_sha256": artifact["sha256"],
        "segments": timeline_segments(timeline, ctx.store),
    }
    mode = state.get("operation", "free_edit")
    if mode in {"order_sources", "assemble_storyboard"}:
        check_whole_sources(timeline, state)
    cuts = None
    if mode == "remove_freezes":
        cuts = checked_cuts(
            timeline,
            state,
            ctx.store,
            json.loads((ctx.directory / "freeze_ranges.json").read_text()),
        )
    with NamedTemporaryFile(dir=ctx.directory, suffix=".partial.mp4", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        shutil.copyfile(artifact["path"], temp_path)
        if file_hash(temp_path) != artifact["sha256"]:
            raise ValueError("Preview changed during delivery")
        with ctx.store.transaction():
            if ctx.service.current(ctx.run_id).version != timeline.version:
                raise ValueError("Timeline changed during delivery")
            if cuts is not None:
                write_json(ctx.directory / "cuts.json", cuts)
            write_json(ctx.directory / "segments.json", segments)
            temp_path.replace(ctx.directory / "final.mp4")
    finally:
        temp_path.unlink(missing_ok=True)
    return {"status": "complete", "feedback": ""}
