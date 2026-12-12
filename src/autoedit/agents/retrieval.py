"""Bounded search, frame inspection and candidate selection."""

from pathlib import Path
from typing import Literal, TypedDict, Union

from langgraph.graph import END, START, StateGraph
from pydantic import Field, create_model, model_validator

from ..media.selection import select_frames
from ..project import validate_span
from ..schemas import (
    Candidate,
    CandidatePackage,
    Contract,
    Observation,
    RetrievalTask,
    SourceSpan,
)
from ..util import canonical, write_json
from .memory import compact


class RetrievalAction(Contract):
    tool: Literal[
        "search_captions",
        "browse_assets",
        "inspect_clip",
        "expand_span",
        "read_timeline_context",
        "finish_retrieval",
    ]
    query: str
    memory_ids: list[str] = Field(max_length=3)
    reason: str

    @model_validator(mode="after")
    def arguments_match_tool(self):
        if self.tool in ("inspect_clip", "expand_span") and len(self.memory_ids) != 1:
            raise ValueError("inspect_clip/expand_span require exactly one ID in memory_ids")
        if self.tool == "search_captions" and not self.query.strip():
            raise ValueError("search_captions requires a nonempty query")
        if len(set(self.memory_ids)) != len(self.memory_ids):
            raise ValueError("memory_ids must be unique")
        return self


class Inspection(Contract):
    observation: Observation
    relevant: bool
    reason: str


def action_schema(state):
    """Constrain the decoder to tools whose evidence preconditions currently hold."""
    search = create_model(
        "SearchCaptions",
        __base__=Contract,
        tool=(Literal["search_captions"], ...),
        query=(str, Field(min_length=1, max_length=300)),
        reason=(str, Field(max_length=300)),
    )
    browse = create_model(
        "BrowseContext",
        __base__=Contract,
        tool=(Literal["browse_assets", "read_timeline_context"], ...),
        reason=(str, Field(max_length=300)),
    )
    choices = [search, browse]
    if state["seen"]:
        ids = Literal[tuple(state["seen"])]
        inspect = create_model(
            "InspectSource",
            __base__=Contract,
            tool=(Literal["inspect_clip", "expand_span"], ...),
            memory_ids=(list[ids], Field(min_length=1, max_length=1)),
            reason=(str, Field(max_length=300)),
        )
        choices.append(inspect)
    if state["verified"]:
        ids = Literal[tuple(state["verified"])]
        finish = create_model(
            "FinishVerified",
            __base__=Contract,
            tool=(Literal["finish_retrieval"], ...),
            memory_ids=(list[ids], Field(min_length=1, max_length=3)),
            reason=(str, Field(max_length=300)),
        )
        choices.append(finish)
    elif state["seen"] or any(
        item["action"]["tool"] == "search_captions" for item in state.get("trace", [])
    ):
        unavailable = create_model(
            "NoQualifiedCandidate",
            __base__=Contract,
            tool=(Literal["finish_retrieval"], ...),
            memory_ids=(list[str], Field(max_length=0)),
            reason=(str, Field(min_length=1, max_length=300)),
        )
        choices.append(unavailable)
    return create_model("RetrievalDecision", __base__=Contract, action=(Union[tuple(choices)], ...))


class RetrievalState(TypedDict, total=False):
    task: dict
    calls: int
    trace: list[dict]
    seen: list[str]
    verified: dict
    exclusions: list[str]
    action: dict
    done: bool
    selected: list[str]


def retrieve(
    config, store, model, run_id, task: RetrievalTask, memories, allowed_spans, directory, timeline
):
    by_id = {m.memory_id: m for m in memories}
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    allowed = {s.asset_id: s for s in allowed_spans}

    def decide(state):
        history = []
        for entry in state["trace"][-4:]:
            result = entry["result"]
            if isinstance(result, list):
                summary = [
                    {
                        "memory_id": m["memory_id"],
                        "span": m["span"],
                        "description": m["description"][:250],
                    }
                    for m in result[:5]
                ]
            elif "inspection" in result:
                summary = {
                    "memory_id": result["memory_id"],
                    "accepted": result["accepted"],
                    "observation": result["inspection"]["observation"]["description"][:400],
                    "reason": result["inspection"]["reason"][:300],
                }
            else:
                summary = {k: v for k, v in result.items() if k != "timeline"}
            history.append({"tool": entry["action"]["tool"], "result": summary})
        verified = {
            mid: {
                "span": c["span"],
                "reason": c["reason"][:300],
                "evidence_count": len(c["evidence"]),
            }
            for mid, c in state["verified"].items()
        }
        prompt = (
            "Choose ONE next retrieval tool, wrapped in the action field. Protocol is structured_json_action. "
            "Only tools enabled by the current response schema are legal. search_captions takes query; "
            "inspect_clip, expand_span and finish_retrieval take memory_ids. Do not put search words in IDs. "
            "Search first; inspect promising sources before recommending. Reject observations that do not support the beat. "
            "If no matches, browse_assets or revise the query. expand_span observes one second around a known memory. "
            "All tools use ONE consistent ID argument: memory_ids. For inspect_clip or expand_span set memory_ids=[one ID]. "
            "Once 1–3 useful candidates are verified, finish_retrieval with memory_ids=[their IDs]. "
            "Never accept a candidate only from its caption. Finish with no candidates when the evidence is insufficient. "
            "Prefer unused source ranges and avoid reusing overlapping footage across beats.\nTask="
            + canonical(task)
            + "\nRemaining tool calls="
            + str(task.max_tool_calls - state["calls"])
            + "\nHistory="
            + canonical(history)
            + "\nVerified="
            + canonical(verified)
        )
        decision = model.ask("retrieval", prompt, action_schema(state))
        action = RetrievalAction.model_validate(
            {"query": "", "memory_ids": [], **decision.action.model_dump()}
        )
        return {"action": action.model_dump()}

    def act(state):
        action = RetrievalAction.model_validate(state["action"])
        store.consume(run_id, "tool", config.budgets)
        calls = state["calls"] + 1
        seen = set(state["seen"])
        verified = dict(state["verified"])
        exclusions = list(state["exclusions"])
        selected = []
        done = False
        if action.tool == "search_captions":
            matches = store.search(task.library_version, action.query or task.beat.query, limit=5)
            seen.update(m.memory_id for m in matches)
            result = [compact(m) for m in matches]
        elif action.tool == "browse_assets":
            matches = sorted(memories, key=lambda m: (m.span.asset_id, m.span.in_pts))
            unseen = [m for m in matches if m.memory_id not in seen][:8]
            seen.update(m.memory_id for m in unseen)
            result = [compact(m) for m in unseen]
        elif action.tool == "read_timeline_context":
            result = {
                "timeline": timeline.model_dump(),
                "used_spans": [s.model_dump() for s in task.used_spans],
            }
        elif action.tool in ("inspect_clip", "expand_span"):
            memory_id = action.memory_ids[0]
            if memory_id not in seen or memory_id not in by_id:
                result = {"error": "Search/browse a known memory_id before inspection"}
            else:
                memory = by_id[memory_id]
                span = memory.span.model_copy()
                asset = store.asset(span.asset_id)
                if action.tool == "expand_span":
                    step = int(1 / asset.fps.value / asset.time_base.value)
                    delta = int(asset.fps.value) * step
                    bounds = allowed[span.asset_id]
                    span = SourceSpan(
                        asset_id=span.asset_id,
                        in_pts=max(bounds.in_pts, span.in_pts - delta),
                        out_pts=min(bounds.out_pts, span.out_pts + delta),
                    )
                validate_span(asset, span)
                evidence = select_frames(
                    config, asset, span, directory / "evidence", task.beat.query, long_edge=512
                )
                inspected = model.ask(
                    "retrieval_observe",
                    "Inspect the ordered source frames for this need: "
                    + canonical(task.beat)
                    + ". State visible evidence and uncertainty. relevant=true only if the frames directly support the needed event; "
                    "captions can be wrong. Do not assert contact/posture from camera angle. time_base="
                    + canonical(asset.time_base)
                    + "; requested interval="
                    + canonical(span),
                    Inspection,
                    evidence,
                    capability="observe",
                )
                overlap = any(
                    s.asset_id == span.asset_id
                    and max(s.in_pts, span.in_pts) < min(s.out_pts, span.out_pts)
                    for s in task.used_spans
                )
                accepted = inspected.relevant and not overlap
                result = {
                    "memory_id": memory.memory_id,
                    "span": span.model_dump(),
                    "inspection": inspected.model_dump(),
                    "accepted": accepted,
                    "overlap_with_previous_beat": overlap,
                }
                if accepted:
                    verified[memory.memory_id] = Candidate(
                        memory_id=memory.memory_id,
                        span=span,
                        evidence=evidence,
                        reason=inspected.reason,
                        uncertainties=inspected.observation.uncertainties,
                    ).model_dump()
                else:
                    exclusions.append(
                        memory.memory_id
                        + ": "
                        + ("overlaps previously selected span" if overlap else inspected.reason)
                    )
                    verified.pop(memory.memory_id, None)
        else:
            submitted = action.memory_ids
            selected = [mid for mid in submitted if mid in verified]
            if len(selected) != len(set(submitted)):
                result = {"error": "Only inspected and accepted candidate IDs may be returned"}
            else:
                done = True
                result = {"selected": selected, "reason": action.reason}
        trace = state["trace"] + [
            {"number": calls, "action": action.model_dump(), "result": result}
        ]
        write_json(directory / "trace.json", trace)
        return {
            "calls": calls,
            "trace": trace,
            "seen": sorted(seen),
            "verified": verified,
            "exclusions": exclusions,
            "done": done,
            "selected": selected,
        }

    graph = StateGraph(RetrievalState)
    graph.add_node("decide", decide)
    graph.add_node("execute_tool", act)
    graph.add_edge(START, "decide")
    graph.add_edge("decide", "execute_tool")
    graph.add_conditional_edges(
        "execute_tool",
        lambda s: END if s["done"] or s["calls"] >= task.max_tool_calls else "decide",
    )
    result = graph.compile().invoke(
        {
            "task": task.model_dump(),
            "calls": 0,
            "trace": [],
            "seen": [],
            "verified": {},
            "exclusions": [],
            "done": False,
            "selected": [],
        },
        {"recursion_limit": 2 * task.max_tool_calls + 4},
    )
    # Exhaustion does not silently turn unsubmitted observations into final choices.
    candidates = [Candidate.model_validate(result["verified"][mid]) for mid in result["selected"]]
    status = (
        "complete" if candidates else ("insufficient" if result["done"] else "budget_exhausted")
    )
    package = CandidatePackage(
        beat_id=task.beat.beat_id,
        status=status,
        candidates=candidates,
        exclusions=result["exclusions"],
        gaps=[] if candidates else ["No inspected candidate was submitted within the tool budget"],
        tool_calls=result["calls"],
    )
    write_json(directory / "package.json", package)
    return package
