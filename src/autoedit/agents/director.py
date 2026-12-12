"""Plan narrative beats and validate the duration allocation."""

from fractions import Fraction

from ..schemas import StoryPlan
from ..util import canonical
from .duration import DurationInfeasible, fit_duration
from .memory import compact, overview, source_order


def direct(
    model,
    brief,
    memories,
    feedback="",
    sources=None,
    *,
    fps=Fraction(30),
    window_frames=None,
    assets=None,
    on_adjust=None,
):
    ordered = overview(source_order(memories, sources or assets))
    rows = [compact(m) for m in ordered]
    if assets is not None:
        for row, memory in zip(rows, ordered, strict=True):
            asset = assets[memory.span.asset_id]
            row["source_start_seconds"] = float(
                (memory.span.in_pts - asset.start_pts) * asset.time_base.value
            )
            row["duration_seconds"] = float(
                (memory.span.out_pts - memory.span.in_pts) * asset.time_base.value
            )
    prompt = (
        "Design an edit for the user’s brief using the available footage. Use up to ten beats per plan. Choose the number, order "
        "and pacing of beats from the request and the evidence. A beat is a unit of editorial intent. "
        "One is enough for a single continuous idea. Honor any requested sequence, named sources, "
        "inclusions and exclusions. Use the library to find a structure when the brief leaves it open. "
        "Give each beat a purpose, a searchable visual query and feasible duration bounds. "
        "Each beat can use at most three inspected windows. Plan more beats for short shots. "
        "Combined bounds must allow a length within the brief. Leave exact cuts to the editor. "
        "Captions are provisional. Do not invent events or repeat footage to fill time.\nBrief="
        + canonical(brief)
        + "\nSources (in input order)="
        + canonical([{"asset_id": aid, "filename": name} for aid, name in (sources or {}).items()])
        + "\nLibrary overview="
        + canonical(rows)
        + "\nFeedback="
        + feedback
    )
    if window_frames is not None:
        window_frames = sorted(window_frames, reverse=True)
        prompt += "\nAvailable window durations (output frames, longest first)=" + canonical(
            {"fps": str(fps), "longest_30": window_frames[:30], "window_count": len(window_frames)}
        )
        max_coverage = sum(window_frames[:30])
        if max_coverage < Fraction(str(brief.min_seconds)) * fps:
            raise DurationInfeasible(
                f"The brief requires at least {brief.min_seconds}s. At {fps} fps the indexed "
                f"windows can supply at most {max_coverage} output frames across 30 cuts."
            )
    for attempt in range(model.config.budgets.max_patch_revisions + 1):
        result = model.ask("director", prompt, StoryPlan)
        n = len(result.beats)
        caps = None if window_frames is None else [sum(window_frames[:3])] * n
        total = None if window_frames is None else sum(window_frames[: 3 * n])
        try:
            adjusted = fit_duration(result, brief, fps, caps, total)
        except DurationInfeasible as exc:
            if attempt == model.config.budgets.max_patch_revisions:
                raise
            prompt += "\nChange the beat structure to address this coverage limit: " + str(exc)
            continue
        if on_adjust is not None and adjusted != result:
            on_adjust(result, adjusted)
        return adjusted
