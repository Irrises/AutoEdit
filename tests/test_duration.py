from fractions import Fraction
from types import SimpleNamespace

import pytest

from autoedit.agents.director import direct
from autoedit.agents.duration import DurationInfeasible, fit_duration
from autoedit.schemas import EditingBrief, StoryBeat, StoryPlan


def story(bounds):
    return StoryPlan(
        rationale="Keep the sequence",
        beats=[
            StoryBeat(
                beat_id=str(i),
                purpose=f"purpose {i}",
                query=f"shot {i}",
                min_seconds=lo,
                max_seconds=hi,
            )
            for i, (lo, hi) in enumerate(bounds)
        ],
    )


def test_confirmed_window_capacity_redistributes_and_preserves_source_queries():
    brief = EditingBrief(theme="Two actions", min_seconds=8, target_seconds=8, max_seconds=8)
    plan = story([(7, 10), (1, 2)])
    repaired = fit_duration(plan, brief, Fraction(30), capacities=[60, 180], total_capacity=240)
    assert repaired.beats[0].max_seconds == 2
    assert repaired.beats[1].min_seconds <= 6 <= repaired.beats[1].max_seconds
    assert [b.query for b in repaired.beats] == [b.query for b in plan.beats]
    assert fit_duration(repaired, brief, Fraction(30), [60, 180], 240) is repaired
    # If two beats have the same footage, independent capacities alone overcount it.
    with pytest.raises(DurationInfeasible, match="180 frames"):
        fit_duration(plan, brief, Fraction(30), [180, 180], 180)


def test_impossible_brief_has_no_model_request():
    brief = EditingBrief(theme="One shot", min_seconds=2, target_seconds=2, max_seconds=2)
    with pytest.raises(DurationInfeasible, match="at most 30 output frames"):
        direct(None, brief, [], fps=Fraction(30), window_frames=[30])
    # Satisfying exact seconds would require a fractional output frame.
    with pytest.raises(DurationInfeasible):
        fit_duration(story([(1, 1)]), brief, Fraction(30000, 1001))


def test_on_grid_plan_with_fractional_fps_survives_round_trip():
    fps = Fraction(30000, 1001)
    brief = EditingBrief(
        theme="Two frames", min_seconds=0.065, target_seconds=0.067, max_seconds=0.07
    )
    plan = story([(2, 2), (3, 3)])
    repaired = fit_duration(plan, brief, fps, capacities=[1, 1], total_capacity=2)
    assert fit_duration(repaired, brief, fps, [1, 1], 2) is repaired


def test_replan_structure_if_more_beats_are_needed_for_short_shots():
    brief = EditingBrief(theme="Multiple angles", min_seconds=6, max_seconds=6, target_seconds=6)
    seen = []

    def ask(role, prompt, schema):
        seen.append(prompt)
        return story([(6, 6)] if len(seen) == 1 else [(3, 3), (3, 3)])

    model = SimpleNamespace(
        ask=ask, config=SimpleNamespace(budgets=SimpleNamespace(max_patch_revisions=1))
    )
    result = direct(model, brief, [], fps=Fraction(30), window_frames=[30] * 6)
    assert len(result.beats) == len(seen) == 2
    assert "per-beat limits [90]" in seen[-1]


def test_short_source_requests_review_without_render(tmp_path, monkeypatch):
    import json

    from autoedit.config import Config
    from autoedit.models import ModelClient
    from autoedit.pipeline import execute
    from autoedit.util import command

    monkeypatch.chdir(tmp_path)
    source = tmp_path / "source.mp4"
    command(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=red:size=160x90:rate=30:duration=1",
            "-c:v",
            "libx264",
            source,
        ]
    )
    brief = tmp_path / "brief.json"
    brief.write_text(
        json.dumps({"theme": "Red", "min_seconds": 2, "target_seconds": 2, "max_seconds": 2})
    )

    def caption(self, role, prompt, schema, *args, **kwargs):
        assert role == "caption"
        rows = json.loads(prompt.split("Required rows: ")[1])
        return schema.model_validate(
            {"windows": [{"window_id": mid, "description": "A static red frame."} for mid in rows]}
        )

    monkeypatch.setattr(ModelClient, "ask", caption)
    result = execute(Config(), "short", brief, [source])
    assert result["status"] == "needs_review"
    assert "at most 30 output frames" in result["feedback"]
    assert result["artifact"] is None
