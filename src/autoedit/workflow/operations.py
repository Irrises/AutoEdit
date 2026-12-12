"""Verify structural editing contracts against a committed timeline."""

import re
from fractions import Fraction
from pathlib import Path

from ..agents.ordering import requires_whole_source_order, storyboard_slots
from ..media.freezes import executed_freeze_cuts, requires_freeze_removal
from ..project import round_frames
from ..schemas import SourceSpan
from ..util import digest


def edit_fingerprint(timeline):
    """Identify the rendered edit, ignoring renamed clips and administrative IDs."""
    return digest(
        [
            timeline.output.model_dump(),
            [(c.span.model_dump(), c.gain, c.edge_fade_ms) for c in timeline.clips],
        ]
    )


def needs_speech_analysis(brief):
    """Recognize explicit requests to locate and remove spoken disfluencies."""
    if brief.speech_centric:
        return True
    text = "\n".join([brief.theme, *brief.required]).casefold()
    for clause in re.split(r"[.!?;,\n。！？，；]", text):
        if re.search(r"\b(?:avoid|without|never|do not|don't)\b|不要|禁止", clause):
            continue
        if re.search(
            r"\b(?:remove|cut|delete|trim|edit out)\b.{0,60}\b(?:filler (?:words?|moments?|sounds?)|disfluencies|verbal hesitations)\b"
            r"|(?:删除|去掉|剪掉|移除|删掉).{0,18}(?:口头禅|语气词|口癖|填充词)",
            clause,
        ):
            return True
    return False


def resolve_operation(brief, source_count):
    if brief.operation == "remove_freezes" and source_count != 1:
        raise ValueError("Freeze removal needs exactly one source timeline")
    if brief.operation in {"auto", "assemble_storyboard"}:
        slots = storyboard_slots(brief)
        if slots or brief.operation == "assemble_storyboard":
            if not 1 <= len(slots) <= source_count:
                raise ValueError(
                    "Provide one storyboard description per slot and enough distinct sources"
                )
            return "assemble_storyboard"
    if brief.operation != "auto":
        return brief.operation
    if source_count == 1 and requires_freeze_removal(brief):
        return "remove_freezes"
    if source_count > 1 and requires_whole_source_order(brief):
        return "order_sources"
    return "free_edit"


def source_duration_brief(brief, operation, assets, spans, output):
    """Use source length when the user gave a structural edit no duration constraint."""
    duration_keys = {"target_seconds", "min_seconds", "max_seconds"}
    if operation == "free_edit" or duration_keys & brief.model_fields_set:
        return brief
    fps = Fraction(output.fps_num, output.fps_den)
    lengths = sorted(
        round_frames((span.out_pts - span.in_pts) * asset.time_base.value * fps)
        for asset, span in zip(assets, spans, strict=True)
    )
    if not lengths or lengths[0] < 1:
        raise ValueError("Source material is shorter than one output frame")
    target = maximum = sum(lengths)
    minimum = maximum if operation == "order_sources" else 1
    if operation == "assemble_storyboard":
        # Only k distinct inputs will be placed. Give an attainable neutral target,
        # without directing the model to choose longer shots to fill unused time.
        k = len(storyboard_slots(brief))
        if not 1 <= k <= len(lengths):
            raise ValueError("Storyboard needs one distinct source per slot")
        middle = (len(lengths) - k) // 2
        minimum = sum(lengths[:k])
        target = sum(lengths[middle : middle + k])
        maximum = sum(lengths[-k:])
    # Half a frame of tolerance makes rational durations safe to persist as JSON floats.
    half = Fraction(1, 2)
    return brief.model_copy(
        update={
            "min_seconds": float((minimum - half) / fps),
            "target_seconds": float(target / fps),
            "max_seconds": float((maximum + half) / fps),
        }
    )


def timeline_segments(timeline, store):
    fps = Fraction(timeline.output.fps_num, timeline.output.fps_den)
    segments = []
    for clip in timeline.clips:
        asset = store.asset(clip.span.asset_id, timeline.project_id)
        tb = asset.time_base.value
        name = Path(asset.path)
        segments.append(
            {
                "source": name.stem,
                "source_file": name.name,
                "asset_id": asset.asset_id,
                "source_range": [
                    float((pts - asset.start_pts) * tb)
                    for pts in (clip.span.in_pts, clip.span.out_pts)
                ],
                "output": [
                    float(f / fps) for f in (clip.output_start_frame, clip.output_end_frame)
                ],
            }
        )
    return segments


def check_whole_sources(timeline, state):
    expected = {s["asset_id"]: SourceSpan.model_validate(s) for s in state["spans"]}
    actual = {c.span.asset_id: c.span for c in timeline.clips}
    if state.get("operation") == "assemble_storyboard":
        if (
            len(timeline.clips) != state["slot_count"]
            or len(actual) != len(timeline.clips)
            or any(span != expected.get(aid) for aid, span in actual.items())
        ):
            raise ValueError("Each storyboard slot must contain one distinct, whole source")
    elif len(timeline.clips) != len(expected) or actual != expected:
        raise ValueError("The timeline must contain every complete source exactly once")


def checked_cuts(timeline, state, store, detection):
    span = SourceSpan.model_validate(state["spans"][0])
    asset = store.asset(span.asset_id, timeline.project_id)
    cuts = executed_freeze_cuts(asset, span, timeline.clips)
    removed = [[g["start_frame"], g["end_frame"]] for g in cuts["glitches"]]
    if detection["source"] != asset.asset_id or detection["removed"] != removed:
        raise ValueError("Executed cuts do not match the detected source-frame intervals")
    source_frames = (span.out_pts - span.in_pts) * asset.time_base.value * asset.fps.value
    if timeline.total_frames != source_frames - sum(hi - lo for lo, hi in removed):
        raise ValueError("The output does not retain the expected number of source frames")
    return cuts
