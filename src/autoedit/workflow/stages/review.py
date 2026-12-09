"""Review nodes for the editing graph."""

import json
import shutil
from fractions import Fraction
from pathlib import Path

from ... import agents
from ...media import ingest, sample
from ...project import span_seconds
from ...schemas import ReviewIssue
from ...util import canonical, file_hash, write_json
from ..context import RunContext
from ..state import State


def reviewer(ctx: RunContext, state: State) -> dict:
    timeline = ctx.service.current(ctx.run_id, state["timeline_version"])
    artifact = state["artifact"]
    technical = json.loads(Path(artifact["technical_report"]).read_text())
    preview = ingest(artifact["path"], ctx.directory / "preview_assets", ctx.store)
    # Sample both sides of cuts, then add representative interior frames; capped by model capacity.
    positions = []
    for clip in timeline.clips[1:]:
        positions.extend([clip.output_start_frame - 1, clip.output_start_frame])
    positions += [(c.output_start_frame + c.output_end_frame) // 2 for c in timeline.clips]
    positions = sorted(set(max(0, min(timeline.total_frames - 1, f)) for f in positions))
    if len(positions) > 8:
        positions = [positions[i * (len(positions) - 1) // 7] for i in range(8)]
    evidence = []
    for frame in positions:
        span = span_seconds(
            preview,
            Fraction(frame, 1) / preview.fps.value,
            Fraction(frame + 1, 1) / preview.fps.value,
        )
        evidence.extend(
            sample(
                preview, span, ctx.directory / f"review_v{timeline.version:03d}" / "frames", count=1
            )
        )
    context = {
        "checks": technical["checks"],
        "preview_time_base": preview.time_base.model_dump(),
        "sampled_output_frames": positions,
        "audio_listened": False,
        "sample_locations": [
            {"output_frame": f, "beat_id": c.beat_id, "clip": c.clip_id}
            for f in positions
            for c in timeline.clips
            if c.output_start_frame <= f < c.output_end_frame
        ],
        "video_transitions": "hard cuts",
        "edge_fade_ms_applies_to": "audio samples only",
    }
    visual = agents.review(ctx.model, ctx.brief, timeline, context, evidence)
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
                evidence=evidence,
            )
        )
    blocking = [i for i in issues if i.severity == "blocking"]
    report = {
        "timeline_version": timeline.version,
        "preview_sha256": artifact["sha256"],
        "summary": visual.summary,
        "issues": [i.model_dump() for i in issues],
        "sampled_output_frames": positions,
        "audio_listened": False,
        "coverage": "sparse boundary/interior frames; not an exhaustive frame-by-frame or auditory review",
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
        or state["review"]["timeline_version"] != state["timeline_version"]
    ):
        raise ValueError("Artifact/review is stale")
    shutil.copyfile(artifact["path"], ctx.directory / "final.mp4")
    return {"status": "complete", "feedback": ""}
