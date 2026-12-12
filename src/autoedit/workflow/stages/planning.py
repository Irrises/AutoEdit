"""Planning nodes for the editing graph."""

from fractions import Fraction
from pathlib import Path

from ... import agents
from ...agents.duration import DurationInfeasible, fit_duration
from ...agents.window_retrieval import retrieve as retrieve_windows
from ...project import round_frames
from ...schemas import Asset, StoryPlan
from ...util import canonical, write_json
from ..context import RunContext
from ..state import State


def _frames(span, assets, fps):
    return round_frames((span.out_pts - span.in_pts) * assets[span.asset_id].time_base.value * fps)


def director(ctx: RunContext, state: State) -> dict:
    round_no = state.get("story_round", 0) + 1
    assets = {a["asset_id"]: Asset.model_validate(a) for a in state["assets"]}
    fps = Fraction(ctx.config.output.fps_num, ctx.config.output.fps_den)
    memories = ctx.store.memories(state["library"])

    def record(before, after):
        write_json(
            ctx.directory / f"director_timing_{round_no:02d}.json",
            {"fps": str(fps), "proposed": before.model_dump(), "adjusted": after.model_dump()},
        )

    try:
        story = agents.direct(
            ctx.model,
            ctx.brief,
            memories,
            state.get("feedback", ""),
            sources={
                aid: Path(name).name
                for aid, name in zip(assets, ctx.manifest["inputs"], strict=True)
            },
            fps=fps,
            assets=assets,
            window_frames=[_frames(m.span, assets, fps) for m in memories],
            on_adjust=record,
        )
    except DurationInfeasible as exc:
        return {
            "status": "needs_review",
            "feedback": str(exc),
            "route": "stop",
            "story_round": round_no,
        }
    write_json(ctx.directory / f"story_plan_{round_no:02d}.json", story)
    write_json(ctx.directory / "story_plan.json", story)
    return {"story": story.model_dump(), "story_round": round_no, "route": "retrieval"}


def retrieval(ctx: RunContext, state: State) -> dict:
    story = StoryPlan.model_validate(state["story"])
    assets = {a["asset_id"]: Asset.model_validate(a) for a in state["assets"]}
    folder = ctx.directory / f"retrieval_{state['story_round']:02d}"
    packages = retrieve_windows(
        ctx.model,
        ctx.store,
        ctx.brief,
        story,
        state["library"],
        assets,
        folder,
    )
    fps = Fraction(ctx.config.output.fps_num, ctx.config.output.fps_den)
    # Each ID names one disjoint bank window. A window proposed for two beats
    # contributes only once to total available footage.
    windows = {c.memory_id: _frames(c.span, assets, fps) for p in packages for c in p.candidates}
    caps = [sum(windows[c.memory_id] for c in p.candidates) for p in packages]
    missing = [p for p in packages if not p.candidates]
    feedback = canonical([{"beat": p.beat_id, "gaps": p.gaps} for p in missing]) if missing else ""
    if not missing:
        try:
            adjusted = fit_duration(story, ctx.brief, fps, caps, sum(windows.values()))
        except DurationInfeasible as exc:
            feedback = str(exc)
        else:
            if adjusted != story:
                write_json(
                    folder / "verified_timing.json",
                    {
                        "fps": str(fps),
                        "capacity_frames": caps,
                        "proposed": story.model_dump(),
                        "adjusted": adjusted.model_dump(),
                    },
                )
                story = adjusted
                write_json(ctx.directory / "story_plan.json", story)
            for p in packages:
                if p.status == "insufficient":
                    p.status = "complete"
                    p.gaps = []
    serialized = [p.model_dump() for p in packages]
    write_json(ctx.directory / "candidates.json", serialized)
    if feedback:
        return {
            "packages": serialized,
            "feedback": feedback,
            "route": "director"
            if state["story_round"] <= ctx.config.budgets.max_story_revisions
            else "stop",
            "status": "needs_review",
        }
    return {
        "packages": serialized,
        "story": story.model_dump(),
        "route": "editor",
        "status": "running",
    }
