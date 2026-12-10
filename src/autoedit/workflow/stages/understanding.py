"""Understanding nodes for the editing graph."""

from ...library.windows import build_bank
from ...schemas import Asset, SourceSpan
from ..context import RunContext
from ..state import State


def understand(ctx: RunContext, state: State) -> dict:
    assets = [Asset.model_validate(a) for a in state["assets"]]
    spans = [SourceSpan.model_validate(s) for s in state["spans"]]
    library = build_bank(ctx.config, ctx.store, ctx.model, assets, spans, ctx.directory / "library")
    return {"library": library}
