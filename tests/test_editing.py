import pytest

from autoedit.editing import EditSelection, selection_to_proposal
from autoedit.schemas import Asset, Candidate, CandidatePackage, Rational, SourceSpan


def test_seconds_proposal_maps_to_native_pts_and_rejects_unobserved_material():
    asset = Asset(
        asset_id="a",
        sha256="hash",
        path="unused",
        time_base=Rational(num=1, den=15360),
        fps=Rational(num=60, den=1),
        start_pts=0,
        end_pts=153600,
        frame_count=600,
        width=1280,
        height=720,
        has_audio=True,
        cfr_verified=True,
        probe_path="unused",
    )
    candidate = Candidate(
        memory_id="m",
        span=SourceSpan(asset_id="a", in_pts=30720, out_pts=122880),
        evidence=[],
        reason="contract fixture",
        uncertainties=[],
    )
    package = CandidatePackage(
        beat_id="b", status="complete", candidates=[candidate], exclusions=[], gaps=[], tool_calls=3
    )
    data = {
        "rationale": "fixture",
        "clips": [
            {
                "clip_id": "c",
                "beat_id": "b",
                "candidate_id": "m",
                "start_offset_seconds": 0.5,
                "duration_seconds": 2,
            }
        ],
    }
    result = selection_to_proposal(EditSelection.model_validate(data), [package], {"a": asset})
    assert result.clips[0].span.in_pts == 38400
    assert result.clips[0].span.out_pts == 69120
    candidate.required_pts = [result.clips[0].span.out_pts - 256]
    selection_to_proposal(EditSelection.model_validate(data), [package], {"a": asset})
    candidate.required_pts = [result.clips[0].span.out_pts]
    with pytest.raises(ValueError, match="excluded verified evidence"):
        selection_to_proposal(EditSelection.model_validate(data), [package], {"a": asset})
    data["clips"][0]["duration_seconds"] = 7
    with pytest.raises(ValueError, match="beyond inspected"):
        selection_to_proposal(EditSelection.model_validate(data), [package], {"a": asset})
    data["clips"][0]["candidate_id"] = "uninspected"
    with pytest.raises(ValueError, match="inspected candidate"):
        selection_to_proposal(EditSelection.model_validate(data), [package], {"a": asset})
