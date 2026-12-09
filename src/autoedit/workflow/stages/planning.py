"""Planning nodes for the editing graph."""

from ... import agents
from ...agents.window_retrieval import retrieve as retrieve_windows
from ...schemas import Asset, RetrievalTask, SourceSpan, StoryPlan
from ...util import canonical, write_json
from ..context import RunContext
from ..state import State


def director(ctx: RunContext, state: State) -> dict:
    if state.get("intent", {}).get("mode", "narrative") != "narrative":
        return {"story_round": state.get("story_round", 0) + 1}
    story = agents.direct(
        ctx.model, ctx.brief, ctx.store.memories(state["library"]), state.get("feedback", "")
    )
    round_no = state.get("story_round", 0) + 1
    write_json(ctx.directory / f"story_plan_{round_no:02d}.json", story)
    write_json(ctx.directory / "story_plan.json", story)
    return {"story": story.model_dump(), "story_round": round_no}


def retrieval(ctx: RunContext, state: State) -> dict:
    if state.get("intent", {}).get("mode", "narrative") != "narrative":
        return {"route": "editor", "status": "running"}
    story = StoryPlan.model_validate(state["story"])
    packages = []
    used = []
    timeline = ctx.service.current(ctx.run_id)
    if ctx.config.routing.get("evidence_windows"):
        assets = {a["asset_id"]: Asset.model_validate(a) for a in state["assets"]}
        packages = retrieve_windows(
            ctx.model,
            ctx.store,
            ctx.brief,
            story,
            state["library"],
            assets,
            ctx.directory / f"retrieval_{state['story_round']:02d}",
        )
    else:
        for i, beat in enumerate(story.beats):
            task = RetrievalTask(
                beat=beat,
                library_version=state["library"],
                timeline_version=timeline.version,
                used_spans=used,
                locked_clip_ids=[c.clip_id for c in timeline.clips if c.locked],
                max_tool_calls=ctx.config.data["retrieval"]["max_tool_calls_per_task"],
            )
            package = agents.retrieve(
                ctx.config,
                ctx.store,
                ctx.model,
                ctx.run_id,
                task,
                ctx.store.memories(state["library"]),
                [SourceSpan.model_validate(s) for s in state["spans"]],
                ctx.directory / f"retrieval_{state['story_round']:02d}" / f"beat_{i:02d}",
                timeline,
            )
            packages.append(package)
            # Reserve the first recommendation, not all alternatives, for later beats.
            if package.candidates:
                used.append(package.candidates[0].span)
    missing = [p for p in packages if not p.candidates or p.status == "insufficient"]
    write_json(ctx.directory / "candidates.json", [p.model_dump() for p in packages])
    if missing:
        return {
            "packages": [p.model_dump() for p in packages],
            "feedback": canonical([p.model_dump() for p in missing]),
            "route": "director"
            if state["story_round"] <= ctx.config.budgets.max_story_revisions
            else "stop",
            "status": "needs_review",
        }
    return {"packages": [p.model_dump() for p in packages], "route": "editor", "status": "running"}
