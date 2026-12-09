from autoedit.relay import brief_from


def test_brief_duration_order():
    a = brief_from("目标 75 秒，允许 60–90 秒")
    b = brief_from("允许 60–90 秒，目标 75 秒，成片开头0–8秒放运动员准备")
    assert (
        (a.target_seconds, a.min_seconds, a.max_seconds)
        == (b.target_seconds, b.min_seconds, b.max_seconds)
        == (75, 60, 90)
    )


def test_no_match_can_end_search_and_keep_identity():
    from autoedit.agents import action_schema

    state = {
        "seen": [],
        "verified": {},
        "trace": [{"action": {"tool": "search_captions"}, "result": []}],
    }
    schema = action_schema(state)
    empty = schema.model_validate(
        {
            "action": {
                "tool": "finish_retrieval",
                "memory_ids": [],
                "reason": "No source observation matched",
            }
        }
    )
    assert empty.action.memory_ids == []
