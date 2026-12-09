"""Translate inspected candidates into a proposed sequence."""

from ..editing import EditSelection, selection_to_proposal
from ..util import canonical


def edit(model, brief, story, packages, assets, feedback="", evidence=None):
    options = [
        {
            "beat_id": p.beat_id,
            "candidates": [
                {
                    "candidate_id": c.memory_id,
                    "available_seconds": float(
                        (c.span.out_pts - c.span.in_pts) * assets[c.span.asset_id].time_base.value
                    ),
                    "keep_offsets_seconds": [
                        round(
                            float((pts - c.span.in_pts) * assets[c.span.asset_id].time_base.value),
                            5,
                        )
                        for pts in c.required_pts
                    ],
                    "source_asset": c.span.asset_id,
                    "source_in_pts": c.span.in_pts,
                    "reason": c.reason,
                    "uncertainties": c.uncertainties,
                }
                for c in p.candidates
            ],
        }
        for p in packages
    ]
    selection = model.ask(
        "editor",
        "Choose an ordered sequence of clips from the inspected candidates. "
        "Use start_offset_seconds relative to the beginning of that candidate, and duration_seconds for the chosen portion. "
        "Offset plus duration cannot exceed available_seconds. Engineering converts your seconds to source frame PTS. "
        "Use stable unique clip_ids and an existing beat_id. Include every beat. Do not repeat overlapping footage. "
        "Each chosen clip MUST include ALL its keep_offsets_seconds, with out point strictly after them. Leave a small handle around action. "
        "Keep continuity, and order actions by visible chronology within a beat. Avoid reversing the order of source windows accidentally. "
        "Do not compute output positions. Respect each beat's min/max seconds AND total brief duration. "
        "Aim for target_seconds without filler. Compare labeled source frame strips where supplied.\nBrief="
        + canonical(brief)
        + "\nStory="
        + canonical(story)
        + "\nCandidates="
        + canonical(options)
        + "\nValidation feedback="
        + feedback,
        EditSelection,
        evidence,
    )
    return selection_to_proposal(selection, packages, assets)
