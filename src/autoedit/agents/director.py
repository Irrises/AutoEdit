"""Plan narrative beats and validate the duration allocation."""

from ..schemas import StoryPlan
from ..util import canonical
from .memory import compact


def direct(model, brief, memories, feedback="", sources=None):
    # Evenly spread overview when the library exceeds one context; Retrieval sees the full FTS bank.
    ordered = sorted(memories, key=lambda m: (m.span.asset_id, m.span.in_pts))
    limit = 96 if getattr(model.config, "routing", {}).get("evidence_windows") else 24
    if len(ordered) > limit:
        ordered = [ordered[i * (len(ordered) - 1) // (limit - 1)] for i in range(limit)]
    prompt = (
        "Design an edit for the user’s brief using the available footage. Use up to ten beats per plan. Choose the number, order "
        "and pacing of beats from the request and the evidence. A beat is a unit of editorial intent. "
        "One is enough for a single continuous idea. Honor any requested sequence, named sources, "
        "inclusions and exclusions. Use the library to find a structure when the brief leaves it open. "
        "Give each beat a purpose, a searchable visual query and feasible duration bounds. "
        "Combined bounds must allow a length within the brief. Leave exact cuts to the editor. "
        "Captions are provisional. Do not invent events or repeat footage to fill time.\nBrief="
        + canonical(brief)
        + "\nSources (in input order)="
        + canonical([{"asset_id": aid, "filename": name} for aid, name in (sources or {}).items()])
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
