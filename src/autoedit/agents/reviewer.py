"""Review sampled frames of the rendered timeline."""

from pydantic import Field

from ..schemas import ReviewFinding, TimelineVersion, VisualReview
from ..util import canonical
from .review_cache import reviewed_once


class RequirementFinding(ReviewFinding):
    end_frame: int = Field(ge=0)
    explicit_requirement_violated: bool


class RequirementReview(VisualReview):
    findings: list[RequirementFinding]


def review(model, brief, timeline, technical, evidence, *, preview_sha256=None, receipt=None):
    sampled = set(technical.get("sampled_output_frames", ()))

    def valid_ranges(review):
        for finding in review.findings:
            # A point observation at an actual sampled frame has a one-frame extent.
            start, end = finding.start_frame, finding.end_frame
            if start == end and start in sampled and 0 <= start < timeline.total_frames:
                finding.end_frame = start + 1
            if not 0 <= start < finding.end_frame <= timeline.total_frames:
                raise ValueError(
                    f"Use output frame indices with 0 <= start < end <= {timeline.total_frames}"
                )

            if not any(start <= f < finding.end_frame for f in sampled):
                raise ValueError("Each finding must include a sampled output frame")

    plan = technical.get("verified_whole_source_order", timeline)
    if isinstance(plan, TimelineVersion):
        plan = plan.model_dump(exclude={"project_id", "version", "operation_id"})
    prompt = (
        "Review these actual rendered preview frames in output order against the brief. "
        "This is a sparse visual review: do not claim to have seen unsampled frames or heard audio. "
        "Use the labeled output frame numbers, not PTS or image indices. "
        "The timeline determines clip count, source identity and duration. Do not infer those "
        "facts from similar images, or flag missing files that are created only at delivery. "
        "For storyboard slots compare each numbered row to its own requirement. "
        "Report visible violations of an explicit user requirement as blocking. Identify the affected frames, "
        "the requirement and the observed discrepancy. Set explicit_requirement_violated true only with direct evidence "
        "of a definite violation. Use warning for genuine uncertainty. "
        "For individual images match preview_pts to output_frame in sample_locations. "
        "Every finding must reference valid "
        "half-open output frame indices using the supplied timeline's fps. Identify missing theme coverage, repetitions, discontinuity or visibly truncated action. "
        "category=content for unsupported story/material; category=edit for sequence/cut problems.\nBrief="
        + canonical(
            brief.model_dump(exclude={"storyboard"})
            if "verified_whole_source_order" in technical
            else brief
        )
        + "\nTimeline="
        + canonical(plan)
        + "\nTechnical="
        + canonical({k: v for k, v in technical.items() if k != "verified_whole_source_order"})
    )

    def evaluate():
        return model.ask(
            "reviewer",
            prompt,
            RequirementReview,
            evidence,
            capability="observe",
            validate=valid_ranges,
        )

    if not preview_sha256:
        return evaluate()
    return reviewed_once(
        model,
        preview_sha256,
        prompt,
        RequirementReview,
        evidence,
        valid_ranges,
        evaluate,
        receipt if receipt is not None else {},
    )
