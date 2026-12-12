from types import SimpleNamespace

import pytest

from autoedit.agents.ordering import slots_in_theme, storyboard_slots
from autoedit.schemas import EditingBrief, SourceSpan
from autoedit.workflow.operations import (
    check_whole_sources,
    needs_speech_analysis,
    resolve_operation,
)


def test_selects_exactly_one_distinct_intact_source_per_storyboard_slot():
    brief = EditingBrief(theme="Use distinct sources in full.\nShot 1: arriving\nShot 2: leaving")
    assert resolve_operation(brief, 3) == "assemble_storyboard"
    assert storyboard_slots(brief) == ["arriving", "leaving"]
    sources = [SourceSpan(asset_id=s, in_pts=20, out_pts=160) for s in ("a", "b", "c")]
    state = {
        "operation": "assemble_storyboard",
        "spans": [s.model_dump() for s in sources],
        "slot_count": 2,
    }

    def timeline(spans):
        return SimpleNamespace(clips=[SimpleNamespace(span=s) for s in spans])

    check_whole_sources(timeline([sources[2], sources[0]]), state)
    for invalid in (
        [sources[0]],
        [sources[0], sources[0]],
        [sources[0], sources[1].model_copy(update={"in_pts": 40})],
    ):
        with pytest.raises(ValueError):
            check_whole_sources(timeline(invalid), state)


def test_storyboard_in_ordinary_brief_does_not_force_full_length():
    b = EditingBrief(theme="Make a short recap.\nShot 1: arrival\nShot 2: award")
    assert resolve_operation(b, 3) == "free_edit"
    structured = EditingBrief(theme="活动回顾", storyboard=["进场", "领奖"])
    assert resolve_operation(structured, 3) == "assemble_storyboard"
    with pytest.raises(ValueError):
        resolve_operation(structured, 1)


def test_dedup_only_when_complete_inline_storyboard_matches():
    brief = EditingBrief(theme="整段拼接，素材不重复。\n分镜1：开门\n分镜2：落座\n整片保留原声。")
    slots = storyboard_slots(brief)
    assert slots == ["开门", "落座\n整片保留原声。"]
    assert slots_in_theme(brief, slots)
    assert not slots_in_theme(brief, ["开门", "落座"])
    assert not slots_in_theme(brief, slots[::-1])
    assert not slots_in_theme(brief, [])
    assert not slots_in_theme(EditingBrief(theme="开门、落座"), ["开门", "落座"])


@pytest.mark.parametrize(
    ("theme", "expected"),
    [
        ("Remove two filler moments from an interview", True),
        ("剪掉采访中的语气词，保留其余片段", True),
        ("Do not remove any filler words", False),
        ("Assemble the whole interview in chronological order", False),
        ("Remove filler shots from the floor tour", False),
    ],
)
def test_speech_capability_check(theme, expected):
    assert needs_speech_analysis(EditingBrief(theme=theme)) is expected
