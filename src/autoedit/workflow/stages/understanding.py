"""Understanding nodes for the editing graph."""

from ... import task_edits
from ...library.scenes import build_library
from ...library.windows import build_bank
from ...schemas import Asset, SourceSpan
from ...util import write_json
from ..context import RunContext
from ..state import State


def understand(ctx: RunContext, state: State) -> dict:
    assets = [Asset.model_validate(a) for a in state["assets"]]
    spans = [SourceSpan.model_validate(s) for s in state["spans"]]
    mode = state.get("intent", {}).get("mode", "narrative")
    if mode == "remove_freezes":
        proposal = task_edits.detect_freezes(assets[0], spans[0], ctx.directory)
        return {"repair_proposal": proposal.model_dump()}
    if mode in ("order_all", "match_slots"):
        options = task_edits.source_options(assets, spans, ctx.directory / "library")
        write_json(ctx.directory / "whole_sources.json", options)
        return {"source_options": options}
    if ctx.config.routing.get("evidence_windows"):
        library = build_bank(
            ctx.config, ctx.store, ctx.model, assets, spans, ctx.directory / "library"
        )
    else:
        library = build_library(
            ctx.config, ctx.store, ctx.model, ctx.run_id, assets, spans, ctx.directory / "library"
        )
    return {"library": library}
