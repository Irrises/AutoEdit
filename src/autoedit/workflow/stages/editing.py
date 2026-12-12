"""Editing nodes for the editing graph."""

from ... import agents
from ...agents.editor import editor_sheets
from ...agents.ordering import order_sources, storyboard_slots
from ...editing import fit_exact_frames, validate_proposal
from ...media.freezes import freeze_keep_clips
from ...media.sampling import EvidenceError
from ...schemas import Asset, CandidatePackage, SourceSpan, StoryPlan, TimelinePatch
from ...util import canonical, digest, write_json
from ..context import RunContext
from ..operations import edit_fingerprint
from ..state import State


def _free_proposal(ctx, state, assets, current):
    story = StoryPlan.model_validate(state["story"])
    packages = [CandidatePackage.model_validate(p) for p in state["packages"]]
    images = editor_sheets(ctx.config, packages, assets, ctx.directory / "editor_sheets")
    proposal = agents.edit(
        ctx.model, ctx.brief, story, packages, assets, state.get("feedback", ""), images
    )
    adjusted = fit_exact_frames(proposal, packages, assets, current.output, ctx.brief)
    if adjusted != proposal:
        write_json(
            ctx.directory / "frame_rounding.json",
            {"model_proposal": proposal.model_dump(), "adjusted": adjusted.model_dump()},
        )
    proposal = adjusted
    validate_proposal(proposal, story, packages, assets, current.output)
    return proposal.rationale, proposal.clips


def _storyboard_revision(current, spans, review):
    if not review or review["timeline_version"] != current.version:
        return None
    blocking = [i for i in review["issues"] if i["severity"] == "blocking"]
    if not blocking:
        return None
    source_ids = {span.asset_id: i for i, span in enumerate(spans, 1)}
    affected = [
        i
        for i, clip in enumerate(current.clips, 1)
        if any(
            issue["start_frame"] < clip.output_end_frame
            and issue["end_frame"] > clip.output_start_frame
            for issue in blocking
        )
    ]
    # With no spare source, a single-slot correction necessarily involves a swap.
    swap = len(affected) == 1 and len(current.clips) == len(spans)
    return {
        "previous_order": [source_ids[c.span.asset_id] for c in current.clips],
        "affected_slots": affected,
        "editable_slots": list(range(1, len(spans) + 1)) if swap else affected,
        "swap_only": swap,
    }


def _revision_feedback(state):
    return canonical(
        {
            "issues": [
                {k: v for k, v in issue.items() if k != "evidence"}
                for issue in state["review"]["issues"]
                if issue["severity"] == "blocking"
            ],
            "validation_error": state.get("feedback", "") if state.get("edit_errors") else "",
        }
    )


def editor(ctx: RunContext, state: State) -> dict:
    current = ctx.service.current(ctx.run_id)
    mode = state.get("operation", "free_edit")
    try:
        assets = {a["asset_id"]: Asset.model_validate(a) for a in state["assets"]}
        spans = [SourceSpan.model_validate(s) for s in state["spans"]]
        revision = None
        if mode == "remove_freezes":
            rationale = "Retain the source in order and remove only the detected duplicate frames."
            clips = freeze_keep_clips(assets[spans[0].asset_id], spans[0], ctx.directory)
        elif mode in {"order_sources", "assemble_storyboard"}:
            if mode == "assemble_storyboard":
                revision = _storyboard_revision(current, spans, state.get("review"))
                if revision and len(spans) == 1:
                    return {"route": "stop", "status": "needs_review"}
            proposal = order_sources(
                ctx.model,
                ctx.brief,
                list(assets.values()),
                spans,
                ctx.store.memories(state["library"]),
                ctx.directory / f"ordering_v{current.version + 1:03d}",
                _revision_feedback(state) if revision else state.get("feedback", ""),
                slots=storyboard_slots(ctx.brief) if mode == "assemble_storyboard" else (),
                revision=revision,
            )
            rationale, clips = proposal.rationale, proposal.clips
        else:
            rationale, clips = _free_proposal(ctx, state, assets, current)
        proposed = ctx.service.compile(ctx.run_id, clips, current.version + 1, "validation")
        unchanged = {
            i
            for i, (before, after) in enumerate(zip(current.clips, clips))
            if revision and before.span == after.span
        }
        if any(c.locked for i, c in enumerate(current.clips) if i not in unchanged):
            raise ValueError(
                "Full automatic replanning cannot remove locked clips; use a targeted revise patch"
            )
        blocked = state.get("blocked_edits", {})
        if blocked and (previous := blocked.get(edit_fingerprint(proposed))):
            # Keep the current reviewed preview. A repeated proposal is never a new version.
            reason = {
                "reason": "repeated_blocked_edit",
                "matches_version": previous,
                "retained_version": current.version,
                "proposal": [c.model_dump() for c in clips],
            }
            write_json(ctx.directory / f"repair_stop_v{current.version:03d}.json", reason)
            return {
                "route": "stop",
                "status": "needs_review",
                "feedback": f"Repair repeats blocked edit v{previous}. Kept preview v{current.version} for review.",
            }
        operations = [
            {"kind": "remove", "clip_id": c.clip_id}
            for i, c in enumerate(current.clips)
            if i not in unchanged
        ]
        operations += [
            {"kind": "insert", "index": i, "clip": c.model_dump()}
            for i, c in enumerate(clips)
            if i not in unchanged
        ]
        patch = TimelinePatch(
            base_version=current.version,
            operation_id=f"auto-{current.version}-" + digest(operations)[:20],
            operations=operations,
        )
        write_json(
            ctx.directory / "editor_proposal.json",
            {
                "rationale": rationale,
                "clips": [clip.model_dump() for clip in clips],
            },
        )
        write_json(ctx.directory / "edit_plan.json", patch)
        return {"patch": patch.model_dump(), "route": "commit", "edit_errors": 0, "feedback": ""}
    except EvidenceError as exc:
        return {"feedback": str(exc), "route": "stop", "status": "needs_review"}
    except ValueError as exc:
        count = state.get("edit_errors", 0) + 1
        return {
            "feedback": str(exc),
            "edit_errors": count,
            "route": "editor"
            if mode != "remove_freezes" and count <= ctx.config.budgets.max_patch_revisions
            else "stop",
            "status": "needs_review",
        }


def commit(ctx: RunContext, state: State) -> dict:
    timeline = ctx.service.commit(ctx.run_id, TimelinePatch.model_validate(state["patch"]))
    write_json(ctx.directory / f"timeline_v{timeline.version:03d}.json", timeline)
    return {"timeline_version": timeline.version, "status": "running"}
