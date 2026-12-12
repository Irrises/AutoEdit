from types import SimpleNamespace

import pytest

from autoedit.agents.reviewer import review
from autoedit.schemas import EditingBrief


@pytest.mark.parametrize(("frame", "expected"), [(0, 1), (479, 480), (958, 959), (20, None)])
def test_point_finding_requires_an_observed_output_frame(frame, expected):
    class Timeline(dict):
        total_frames = 959

    def ask(role, text, schema, evidence, capability, validate):
        answer = schema.model_validate(
            {
                "summary": "A sampled frame contains a title.",
                "findings": [
                    dict(
                        severity="blocking",
                        category="content",
                        start_frame=frame,
                        end_frame=frame,
                        description="Title present",
                        suggested_action="Check title",
                        explicit_requirement_violated=True,
                    )
                ],
            }
        )
        validate(answer)
        return answer

    args = (
        SimpleNamespace(ask=ask),
        EditingBrief(theme="Omit titles"),
        Timeline(),
        {"sampled_output_frames": [0, 479, 958]},
        [],
    )
    if expected is None:
        with pytest.raises(ValueError, match="output frame"):
            review(*args)
    else:
        finding = review(*args).findings[0]
        assert (finding.start_frame, finding.end_frame) == (frame, expected)
        assert finding.explicit_requirement_violated and finding.severity == "blocking"
