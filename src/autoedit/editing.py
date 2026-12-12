"""Model-facing seconds proposals; source PTS are produced by engineering code."""

from fractions import Fraction

from pydantic import Field

from .project import round_frames, span_seconds
from .schemas import Clip, Contract, EditProposal


class ClipSelection(Contract):
    clip_id: str
    beat_id: str
    candidate_id: str
    start_offset_seconds: float = Field(ge=0)
    duration_seconds: float = Field(gt=0, le=30)


class EditSelection(Contract):
    rationale: str
    clips: list[ClipSelection] = Field(min_length=1, max_length=30)


def selection_to_proposal(selection, packages, assets):
    clips = []
    for choice in selection.clips:
        candidates = [
            c
            for p in packages
            if p.beat_id == choice.beat_id
            for c in p.candidates
            if c.memory_id == choice.candidate_id
        ]
        if len(candidates) != 1:
            raise ValueError("Selection must reference one inspected candidate of the stated beat")
        candidate = candidates[0]
        asset = assets[candidate.span.asset_id]
        origin = float((candidate.span.in_pts - asset.start_pts) * asset.time_base.value)
        start = origin + choice.start_offset_seconds
        span = span_seconds(asset, start, start + choice.duration_seconds)
        if span.in_pts < candidate.span.in_pts or span.out_pts > candidate.span.out_pts:
            raise ValueError("Seconds selection extends beyond inspected candidate")
        if any(not span.in_pts <= pts < span.out_pts for pts in candidate.required_pts):
            raise ValueError(
                f"{choice.candidate_id}: trim excluded verified evidence; check required offsets"
            )
        clips.append(Clip(clip_id=choice.clip_id, beat_id=choice.beat_id, span=span))
    return EditProposal(rationale=selection.rationale, clips=clips)


def fit_exact_frames(proposal, packages, assets, output, brief):
    """Resolve cumulative frame rounding at existing trim handles only."""
    if brief.min_seconds != brief.max_seconds:
        return proposal
    fps = Fraction(output.fps_num, output.fps_den)
    target = Fraction(str(brief.target_seconds)) * fps
    if target.denominator != 1:
        return proposal

    def placed(clip):
        a = assets[clip.span.asset_id]
        return round_frames((clip.span.out_pts - clip.span.in_pts) * a.time_base.value * fps)

    clips = [c.model_copy(deep=True) for c in proposal.clips]
    remaining = int(target) - sum(map(placed, clips))
    if not remaining or abs(remaining) > (len(clips) + 1) // 2:
        return proposal
    for _ in range(abs(remaining)):
        direction = 1 if remaining > 0 else -1
        for clip in reversed(clips):
            span = clip.span
            candidates = [
                c
                for p in packages
                if p.beat_id == clip.beat_id
                for c in p.candidates
                if c.span.asset_id == span.asset_id
                and c.span.in_pts <= span.in_pts < span.out_pts <= c.span.out_pts
            ]
            if len(candidates) != 1:
                continue
            anchor = candidates[0]
            a = assets[span.asset_id]
            step = int(1 / a.fps.value / a.time_base.value)
            found = False
            for pts in range(1, max(2, int(a.fps.value / fps) + 2)):
                for left, right in [
                    (span.in_pts, span.out_pts + direction * pts * step),
                    (span.in_pts - direction * pts * step, span.out_pts),
                ]:
                    if not anchor.span.in_pts <= left < right <= anchor.span.out_pts:
                        continue
                    if any(not left <= p < right for p in anchor.required_pts):
                        continue
                    if any(
                        x is not clip
                        and x.span.asset_id == span.asset_id
                        and max(x.span.in_pts, left) < min(x.span.out_pts, right)
                        for x in clips
                    ):
                        continue
                    new_frames = round_frames((right - left) * a.time_base.value * fps)
                    if new_frames < 1 or new_frames - placed(clip) != direction:
                        continue
                    clip.span = span.model_copy(update={"in_pts": left, "out_pts": right})
                    found = True
                    break
                if found:
                    break
            if found:
                remaining -= direction
                break
        else:
            return proposal
        if remaining == 0:
            return proposal.model_copy(update={"clips": clips})
    return proposal


def validate_proposal(proposal, story, packages, assets, output):
    """Check beat coverage, inspected bounds and source overlap before committing."""
    if story and {c.beat_id for c in proposal.clips} != {b.beat_id for b in story.beats}:
        raise ValueError("Include every story beat using its exact beat_id")
    for i, clip in enumerate(proposal.clips):
        if packages:
            package = next(p for p in packages if p.beat_id == clip.beat_id)
            if not any(
                c.span.asset_id == clip.span.asset_id
                and c.span.in_pts <= clip.span.in_pts < clip.span.out_pts <= c.span.out_pts
                and all(clip.span.in_pts <= pts < clip.span.out_pts for pts in c.required_pts)
                for c in package.candidates
            ):
                raise ValueError(
                    "Proposed clip is outside its inspected beat candidates or lost required evidence"
                )
        for previous in proposal.clips[:i]:
            if previous.span.asset_id == clip.span.asset_id and max(
                previous.span.in_pts, clip.span.in_pts
            ) < min(previous.span.out_pts, clip.span.out_pts):
                raise ValueError(
                    "Overlapping repeated source footage is not allowed in automatic draft"
                )
    # The director gives approximate bounds. User duration remains a hard
    # constraint in ProjectService.compile on the actual output frame grid.
    tick = Fraction(output.fps_den, output.fps_num)
    for beat in story.beats if story else []:
        seconds = sum(
            (c.span.out_pts - c.span.in_pts) * assets[c.span.asset_id].time_base.value
            for c in proposal.clips
            if c.beat_id == beat.beat_id
        )
        if (
            not Fraction(str(beat.min_seconds)) - tick
            <= seconds
            <= Fraction(str(beat.max_seconds)) + tick
        ):
            raise ValueError(
                f"Beat {beat.beat_id} has {float(seconds):.3f}s; requires [{beat.min_seconds},{beat.max_seconds}] seconds"
            )
