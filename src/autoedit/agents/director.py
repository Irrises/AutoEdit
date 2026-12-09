"""Plan narrative beats and validate the duration allocation."""

from ..schemas import StoryPlan
from ..util import canonical
from .memory import compact


def direct(model, brief, memories, feedback=""):
    # Evenly spread overview when the library exceeds one context; Retrieval sees the full FTS bank.
    ordered = sorted(memories, key=lambda m: (m.span.asset_id, m.span.in_pts))
    limit = 96 if getattr(model.config, "routing", {}).get("evidence_windows") else 24
    if len(ordered) > limit:
        ordered = [ordered[i * (len(ordered) - 1) // (limit - 1)] for i in range(limit)]
    beat_range = "6–10" if brief.target_seconds > 90 else "3–5"
    prompt = (
        f"Plan {beat_range} chronological/coherent narrative beats supported by this library. "
        "No exact cut points yet. Each beat needs a search query and realistic duration bounds. "
        "Duration bounds are PER BEAT, not the whole brief: sum of beat minima must not exceed brief.max_seconds, "
        "and sum of maxima must reach brief.min_seconds. Divide the target duration between the beats. "
        "For a short edit, prefer three simple beats with ONE observable action each. Do not combine several actions "
        "into a mandatory search need. Library captions are provisional observations, not ground truth: avoid precise "
        "posture, physical contact, eating or causality when observations are uncertain. A quiet ending needs no new event. "
        "Keep story within brief, do not invent a conflict or repeat scenes to fill duration. "
        "Queries may use English or Chinese.\nBrief="
        + canonical(brief)
        + "\nLibrary overview="
        + canonical([compact(m) for m in ordered])
        + "\nFeedback="
        + feedback
    )
    for attempt in range(model.config.budgets.max_patch_revisions + 1):
        result = model.ask("director", prompt, StoryPlan)
        if (
            sum(b.min_seconds for b in result.beats) <= brief.max_seconds
            and sum(b.max_seconds for b in result.beats) >= brief.min_seconds
        ):
            return result
        prompt += (
            "\nInvalid previous plan: the combined beat duration ranges cannot satisfy the brief. "
            + canonical(result)
        )
    raise ValueError("Director duration allocation is infeasible after bounded corrections")
