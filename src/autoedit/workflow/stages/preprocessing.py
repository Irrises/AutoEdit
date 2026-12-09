"""Preprocessing nodes for the editing graph."""

from ... import task_edits
from ...media import ingest
from ...project import span_seconds
from ...schemas import OutputSpec
from ...util import write_json
from ..context import RunContext
from ..state import State


def preprocess(ctx: RunContext, state: State) -> dict:
    paths = ctx.manifest["inputs"]
    if not 1 <= len(paths) <= 20:
        raise ValueError("Expected 1–20 source files")
    if ctx.brief.speech_centric:
        raise NotImplementedError("Speech-centric tasks require an implemented ASR/audio path")
    assets = [ingest(p, ctx.directory / "assets", ctx.store) for p in paths]
    if len({a.asset_id for a in assets}) != len(assets):
        raise ValueError("Duplicate source content")
    if sum(float(a.duration) for a in assets) > 900:
        raise ValueError("First profile is limited to 15 minutes of source")
    if len(assets) > 1 and (ctx.manifest["start"] or ctx.manifest["end"]):
        raise ValueError("Scoped source interval is only supported for single-file pilot runs")
    spans = [
        span_seconds(a, ctx.manifest["start"], ctx.manifest["end"] or float(a.duration))
        for a in assets
    ]
    output = (
        ctx.config.output.model_copy(update={"missing_audio": "mute"})
        if ctx.brief.audio_policy == "mute"
        else ctx.config.output
    )
    intent = task_edits.interpret(ctx.model, ctx.brief, len(assets))
    if intent.mode == "remove_freezes":
        a = assets[0]
        output = OutputSpec.model_validate(
            {
                **output.model_dump(),
                "width": a.width,
                "height": a.height,
                "fps_num": a.fps.num,
                "fps_den": a.fps.den,
            }
        )
    ctx.service.create(ctx.run_id, ctx.brief, output)
    write_json(ctx.directory / "edit_intent.json", intent)
    write_json(ctx.directory / "assets.json", [a.model_dump() for a in assets])
    write_json(ctx.directory / "brief.json", ctx.brief)
    return {
        "assets": [a.model_dump() for a in assets],
        "spans": [s.model_dump() for s in spans],
        "status": "running",
        "intent": intent.model_dump(),
    }
