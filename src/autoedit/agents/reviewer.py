"""Review sampled frames of the rendered timeline."""

from ..schemas import ReviewFinding, VisualReview
from ..util import canonical


class RequirementFinding(ReviewFinding):
    explicit_requirement_violated: bool


class RequirementReview(VisualReview):
    findings: list[RequirementFinding]


def review(model, brief, timeline, technical, evidence):
    return model.ask(
        "reviewer",
        "Review these actual rendered preview frames in output order against the brief. "
        "This is a sparse visual review: do not claim to have seen unsampled frames or heard audio. "
        "Report a visible mismatch with an explicit required slot/shot constraint as blocking, naming the slot, "
        "the requirement and the observed discrepancy. Set explicit_requirement_violated true only with direct evidence "
        "of a definite violation. Use warning for genuine uncertainty. "
        "Frame PTS in the labels belong to the preview time_base supplied below. Every finding must reference valid "
        "half-open output frame indices using the supplied timeline's fps. Identify missing theme coverage, repetitions, discontinuity or visibly truncated action. "
        "category=content for unsupported story/material; category=edit for sequence/cut problems.\nBrief="
        + canonical(brief)
        + "\nTimeline="
        + canonical(timeline)
        + "\nTechnical="
        + canonical(technical),
        RequirementReview,
        evidence,
        capability="observe",
    )
