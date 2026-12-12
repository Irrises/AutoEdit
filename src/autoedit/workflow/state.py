"""Serializable state shared by LangGraph stages."""

from typing import TypedDict


class State(TypedDict, total=False):
    run_id: str
    status: str
    operation: str
    slot_count: int
    effective_brief: dict
    assets: list[dict]
    spans: list[dict]
    library: str
    story: dict
    packages: list[dict]
    patch: dict
    timeline_version: int
    artifact: dict
    feedback: str
    story_round: int
    edit_errors: int
    repairs: int
    review: dict
    blocked_edits: dict[str, int]
    route: str
