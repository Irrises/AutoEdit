"""Translate inspected candidates into a proposed sequence."""

from ..editing import EditSelection, selection_to_proposal
from ..library.windows import contact_sheet
from ..media.sampling import EvidenceError, restore_frame, source_frames
from ..media.selection import INSPECTION_EDGE
from ..util import canonical


def choose_editor_frames(candidate, limit=4):
    """Pin inspected actions, then maximize temporal coverage within the image budget."""
    frames = {f.actual_pts: f for f in candidate.evidence}
    chosen = set(candidate.required_pts)
    if not frames or not chosen.issubset(frames) or len(chosen) > limit:
        raise EvidenceError(f"{candidate.memory_id}: missing evidence or too many required frames")
    if any(not candidate.span.in_pts <= p < candidate.span.out_pts for p in frames):
        raise EvidenceError(f"{candidate.memory_id}: evidence outside the candidate")
    while len(chosen) < min(limit, len(frames)):
        # Earlier timestamp breaks ties, including the first pick for unpinned candidates.
        remaining = sorted(frames.keys() - chosen)
        chosen.add(max(remaining, key=lambda p: min((abs(p - q) for q in chosen), default=0)))
    return [frames[p] for p in sorted(chosen)]


def editor_sheets(config, packages, assets, folder):
    rows, annotations = [], {}
    cache = source_frames(config, folder / "frames")
    for number, package in enumerate(packages, 1):
        for candidate in package.candidates:
            asset = assets[candidate.span.asset_id]
            name = f"B{number} {candidate.memory_id}"
            indices = {f.actual_pts: i for i, f in enumerate(candidate.evidence)}
            frames = []
            for frame in choose_editor_frames(candidate):
                pts = frame.actual_pts
                offset = float((pts - candidate.span.in_pts) * asset.time_base.value)
                required = pts in candidate.required_pts
                annotations[name, pts] = dict(
                    source_index=indices[pts],
                    beat_id=package.beat_id,
                    memory_id=candidate.memory_id,
                    offset_seconds=offset,
                    required=required,
                    label=f"#{indices[pts]} | +{offset:.3f}s" + (" KEEP" if required else ""),
                )
                frames.append(restore_frame(asset, frame, cache, INSPECTION_EDGE))
            rows.append((name, asset, frames))
    # Up to ten beats with three candidates each. Four rows fit one of eight images.
    return [
        contact_sheet(rows[i : i + 4], folder, annotations=annotations)
        for i in range(0, len(rows), 4)
    ]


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
        "Follow the requested order and the plan. Use visible action continuity to guide cuts. "
        "Do not compute output positions. Respect each beat's min/max seconds AND total brief duration. "
        "Aim for target_seconds without filler. B1, B2, ... follow beat order. "
        "Each strip shows the original sample indices and offsets from the candidate start. KEEP marks required frames.\nBrief="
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
