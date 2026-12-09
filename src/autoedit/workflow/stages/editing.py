"""Editing nodes for the editing graph."""

from ... import agents, task_edits
from ...editing import fit_exact_frames, validate_proposal
from ...library.windows import contact_sheet
from ...schemas import Asset, CandidatePackage, EditProposal, StoryPlan, TimelinePatch
from ...util import digest, write_json
from ..context import RunContext
from ..state import State


def editor(ctx: RunContext, state: State) -> dict:
    current = ctx.service.current(ctx.run_id)
    try:
        assets = {a["asset_id"]: Asset.model_validate(a) for a in state["assets"]}
        mode = state.get("intent", {}).get("mode", "narrative")
        story = None
        packages = []
        if mode == "remove_freezes":
            proposal = EditProposal.model_validate(state["repair_proposal"])
        elif mode in ("order_all", "match_slots"):
            proposal = task_edits.select_whole(
                ctx.model,
                task_edits.EditIntent.model_validate(state["intent"]),
                ctx.brief,
                state["source_options"],
                state.get("feedback", ""),
                _fixed_slots(state, current) if mode == "match_slots" else {},
            )
        else:
            story = StoryPlan.model_validate(state["story"])
            packages = [CandidatePackage.model_validate(p) for p in state["packages"]]
            rows = [
                (
                    c.memory_id,
                    assets[c.span.asset_id],
                    c.evidence[:: max(1, (len(c.evidence) + 3) // 4)][:4],
                )
                for p in packages
                for c in p.candidates
                if c.evidence
            ]
            # Up to 30 candidates, at most eight images per call.
            images = [
                contact_sheet(rows[i : i + 4], ctx.directory / "editor_sheets")
                for i in range(0, len(rows), 4)
            ]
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
        ctx.service.compile(ctx.run_id, proposal.clips, current.version + 1, "validation")
        if any(c.locked for c in current.clips):
            raise ValueError(
                "Full automatic replanning cannot remove locked clips; use a targeted revise patch"
            )
        operations = [{"kind": "remove", "clip_id": c.clip_id} for c in current.clips]
        operations += [
            {"kind": "insert", "index": i, "clip": c.model_dump()}
            for i, c in enumerate(proposal.clips)
        ]
        patch = TimelinePatch(
            base_version=current.version,
            operation_id=f"auto-{current.version}-" + digest(proposal)[:20],
            operations=operations,
        )
        write_json(ctx.directory / "editor_proposal.json", proposal)
        write_json(ctx.directory / "edit_plan.json", patch)
        return {"patch": patch.model_dump(), "route": "commit", "edit_errors": 0, "feedback": ""}
    except ValueError as exc:
        count = state.get("edit_errors", 0) + 1
        return {
            "feedback": str(exc),
            "edit_errors": count,
            "route": "editor" if count <= ctx.config.budgets.max_patch_revisions else "stop",
            "status": "needs_review",
        }


def commit(ctx: RunContext, state: State) -> dict:
    timeline = ctx.service.commit(ctx.run_id, TimelinePatch.model_validate(state["patch"]))
    write_json(ctx.directory / f"timeline_v{timeline.version:03d}.json", timeline)
    return {"timeline_version": timeline.version, "status": "running"}


def _fixed_slots(state, current):
    fixed = {}
    if state.get("review", {}).get("timeline_version") == current.version:
        flagged = [i for i in state["review"]["issues"] if i["severity"] == "blocking"]
        numbers = {s["span"]["asset_id"]: s["number"] for s in state["source_options"]["sources"]}
        for index, c in enumerate(current.clips):
            if not any(
                i["start_frame"] < c.output_end_frame and c.output_start_frame < i["end_frame"]
                for i in flagged
            ):
                fixed[index] = numbers[c.span.asset_id]
    return fixed
