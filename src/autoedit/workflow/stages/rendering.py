"""Rendering nodes for the editing graph."""

from ...media import render
from ..context import RunContext
from ..state import State


def render_preview(ctx: RunContext, state: State) -> dict:
    timeline = ctx.service.current(ctx.run_id, state["timeline_version"])
    artifact = render(timeline, ctx.store, ctx.directory / f"render_v{timeline.version:03d}")
    return {"artifact": artifact}
