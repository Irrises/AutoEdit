"""Planning nodes for the editing graph."""

from pathlib import Path

from ... import agents
from ...agents.window_retrieval import retrieve as retrieve_windows
from ...schemas import Asset, StoryPlan
from ...util import canonical, write_json
from ..context import RunContext
from ..state import State


def director(ctx: RunContext, state: State) -> dict:
    story = agents.direct(
        ctx.model,
        ctx.brief,
        ctx.store.memories(state["library"]),
        state.get("feedback", ""),
        sources={
            a["asset_id"]: Path(name).name
            for a, name in zip(state["assets"], ctx.manifest["inputs"], strict=True)
        },
    )
    round_no = state.get("story_round", 0) + 1
    write_json(ctx.directory / f"story_plan_{round_no:02d}.json", story)
    write_json(ctx.directory / "story_plan.json", story)
    return {"story": story.model_dump(), "story_round": round_no}


def retrieval(ctx: RunContext, state: State) -> dict:
    story = StoryPlan.model_validate(state["story"])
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
