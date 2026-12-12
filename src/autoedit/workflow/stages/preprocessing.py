"""Preprocessing nodes for the editing graph."""

from ...agents.ordering import storyboard_slots
from ...media import ingest
from ...project import span_seconds
from ...util import write_json
from ..context import RunContext
from ..operations import needs_speech_analysis, resolve_operation, source_duration_brief
from ..state import State


def preprocess(ctx: RunContext, state: State) -> dict:
    paths = ctx.manifest["inputs"]
    if not 1 <= len(paths) <= 20:
        raise ValueError("Expected 1–20 source files")
    if needs_speech_analysis(ctx.brief):
        return {
            "status": "needs_review",
            "feedback": "This edit requires time-aligned speech evidence. Audio analysis and "
            "speech-based cutting are unavailable in the current workflow.",
        }
    probes = ctx.config.path_for("run_root") / "visual_bank" / "probes"
    assets = [ingest(p, ctx.directory / "assets", ctx.store, cache_dir=probes) for p in paths]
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
    operation = resolve_operation(ctx.brief, len(assets))
    if operation in {"order_sources", "assemble_storyboard"} and (
        ctx.manifest["start"] or ctx.manifest["end"]
    ):
        raise ValueError("Whole-source ordering requires untrimmed inputs")

    output = (
        ctx.config.output.model_copy(update={"missing_audio": "mute"})
        if ctx.brief.audio_policy == "mute"
        else ctx.config.output
    )
    if operation == "remove_freezes":
        source = assets[0]
        output = output.model_copy(
            update={
                "width": source.width,
                "height": source.height,
                "fps_num": source.fps.num,
                "fps_den": source.fps.den,
                "missing_audio": "mute" if not source.has_audio else output.missing_audio,
            }
        )
        output = type(output).model_validate(output.model_dump())
    brief = source_duration_brief(ctx.brief, operation, assets, spans, output)
    ctx.service.create(ctx.run_id, brief, output, assets=assets)
    write_json(ctx.directory / "assets.json", [a.model_dump() for a in assets])
    write_json(ctx.directory / "brief.json", brief)
    return {
        "operation": operation,
        "slot_count": len(storyboard_slots(brief)) if operation == "assemble_storyboard" else 0,
        "effective_brief": brief.model_dump(),
        "assets": [a.model_dump() for a in assets],
        "spans": [s.model_dump() for s in spans],
        "status": "running",
    }
