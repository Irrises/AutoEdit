import json
from pathlib import Path
from types import SimpleNamespace
from typing import TypedDict

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from autoedit import agents
from autoedit.config import Budgets, Config
from autoedit.project import ProjectService
from autoedit.schemas import (
    Asset,
    BudgetExceeded,
    ClipMemory,
    EditingBrief,
    Evidence,
    Observation,
    OutputSpec,
    Rational,
    RetrievalTask,
    SourceSpan,
    StoryBeat,
    TimelinePatch,
)
from autoedit.store import Store


def asset():
    return Asset(
        asset_id="a",
        sha256="h",
        path="unused",
        time_base=Rational(num=1, den=30),
        fps=Rational(num=30, den=1),
        start_pts=0,
        end_pts=300,
        frame_count=300,
        width=320,
        height=180,
        has_audio=False,
        cfr_verified=True,
        probe_path="unused",
    )


def test_active_retrieval_rejects_then_requeries(tmp_path, monkeypatch):
    store = Store(tmp_path / "state.sqlite")
    store.register(asset())
    store.start_run("run")
    evidence = Evidence(path="fixture.jpg", sha256="test", requested_pts=10, actual_pts=10)
    memories = []
    for name, word, start in [("wrong", "flower", 0), ("good", "butterfly", 150)]:
        memory = ClipMemory(
            memory_id=name,
            span=SourceSpan(asset_id="a", in_pts=start, out_pts=start + 60),
            observation=Observation(description=word, visible_events=[word], uncertainties=[]),
            evidence=[evidence],
            model="contract-fixture",
            prompt_version="fixture",
        )
        store.put_memory("lib", memory)
        memories.append(memory)
    actions = iter(
        [
            {"tool": "search_captions", "query": "flower", "reason": "initial query"},
            {"tool": "inspect_clip", "memory_ids": ["wrong"], "reason": "check action"},
            {
                "tool": "search_captions",
                "query": "butterfly",
                "reason": "first evidence does not match",
            },
            {"tool": "inspect_clip", "memory_ids": ["good"], "reason": "verify new candidate"},
            {
                "tool": "finish_retrieval",
                "memory_ids": ["good"],
                "reason": "observed relevant action",
            },
        ]
    )
    observations = iter([False, True])

    class ContractFixture:
        def ask(self, role, prompt, schema, *args, **kwargs):
            if role == "retrieval":
                return schema.model_validate({"action": next(actions)})
            match = next(observations)
            return schema.model_validate(
                {
                    "observation": {
                        "description": "fixture evidence",
                        "visible_events": [],
                        "uncertainties": [],
                    },
                    "relevant": match,
                    "reason": "match" if match else "flower only; no butterfly",
                }
            )

    monkeypatch.setattr(
        "autoedit.agents.retrieval.select_frames", lambda *args, **kwargs: [evidence]
    )
    service = ProjectService(store)
    service.create(
        "p",
        EditingBrief(theme="butterfly", target_seconds=3, min_seconds=1, max_seconds=5),
        OutputSpec(),
    )
    cfg = SimpleNamespace(budgets=Budgets())
    task = RetrievalTask(
        beat=StoryBeat(
            beat_id="b", purpose="butterfly flight", query="flower", min_seconds=1, max_seconds=3
        ),
        library_version="lib",
        timeline_version=0,
    )
    result = agents.retrieve(
        cfg,
        store,
        ContractFixture(),
        "run",
        task,
        memories,
        [SourceSpan(asset_id="a", in_pts=0, out_pts=300)],
        tmp_path / "retrieval",
        service.current("p"),
    )
    assert result.status == "complete" and result.candidates[0].memory_id == "good"
    assert result.tool_calls == 5 and "flower only" in result.exclusions[0]
    assert len(json.loads((tmp_path / "retrieval/trace.json").read_text())) == 5
    store.close()


def test_retrieval_action_rejects_missing_inspection_target():
    with pytest.raises(ValueError, match="exactly one"):
        agents.RetrievalAction(tool="inspect_clip", query="", memory_ids=[], reason="invalid")
    with pytest.raises(ValueError):
        agents.RetrievalAction(
            tool="finish_retrieval", candidate_ids=["ambiguous_old_field"], reason="invalid"
        )
    schema = agents.action_schema({"seen": ["a"], "verified": {}})
    with pytest.raises(ValueError):
        schema.model_validate(
            {
                "action": {
                    "tool": "finish_retrieval",
                    "memory_ids": ["a"],
                    "reason": "caption is not evidence",
                }
            }
        )
    schema.model_validate(
        {"action": {"tool": "inspect_clip", "memory_ids": ["a"], "reason": "check source"}}
    )
    with pytest.raises(ValueError):
        schema.model_validate(
            {"action": {"tool": "inspect_clip", "memory_ids": ["unknown"], "reason": "invalid ID"}}
        )


def test_persistent_budget_cannot_reset_on_reopen(tmp_path):
    budget = Budgets(max_model_calls_per_run=1)
    store = Store(tmp_path / "state.sqlite")
    store.start_run("r")
    store.consume("r", "model", budget)
    store.close()
    store = Store(tmp_path / "state.sqlite")
    store.start_run("r")
    with pytest.raises(BudgetExceeded):
        store.consume("r", "model", budget)
    assert store.stats("r")["model_calls"] == 1
    store.close()


def test_restart_after_external_commit_before_checkpoint(tmp_path):
    store = Store(tmp_path / "state.sqlite")
    store.register(asset())
    svc = ProjectService(store)
    svc.create(
        "p",
        EditingBrief(theme="test", target_seconds=2, min_seconds=1, max_seconds=3),
        OutputSpec(),
    )
    patch = TimelinePatch(
        base_version=0,
        operation_id="stable",
        operations=[
            {
                "kind": "insert",
                "index": 0,
                "clip": {"clip_id": "c", "span": {"asset_id": "a", "in_pts": 0, "out_pts": 60}},
            }
        ],
    )

    class S(TypedDict):
        version: int

    marker = tmp_path / "external_commit_done"

    def node(state):
        result = svc.commit("p", patch)
        if not marker.exists():
            marker.touch()
            raise RuntimeError("Injected crash after commit, before graph checkpoint")
        return {"version": result.version}

    def compile_graph(saver):
        graph = StateGraph(S)
        graph.add_node("commit", node)
        graph.add_edge(START, "commit")
        graph.add_edge("commit", END)
        return graph.compile(checkpointer=saver)

    invoke_config = {"configurable": {"thread_id": "restart"}}
    with SqliteSaver.from_conn_string(str(tmp_path / "checkpoints.sqlite")) as saver:
        with pytest.raises(RuntimeError, match="Injected"):
            compile_graph(saver).invoke({"version": 0}, invoke_config)
    store.close()
    store = Store(tmp_path / "state.sqlite")
    svc = ProjectService(store)
    with SqliteSaver.from_conn_string(str(tmp_path / "checkpoints.sqlite")) as saver:
        result = compile_graph(saver).invoke(None, invoke_config)
    assert result["version"] == 1 and svc.current("p").version == 1
    assert store.db.execute("SELECT count(*) FROM operations").fetchone()[0] == 1
    store.close()


def test_local_profile_rejects_remote_endpoint(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    cfg = Config(root / "configs/experiment.yaml", "local")
    monkeypatch.setenv("AUTOEDIT_LOCAL_BASE_URL", "https://example.com/v1")
    with pytest.raises(ValueError, match="loopback"):
        cfg.backend("reason")


def test_model_failure_is_bounded_and_never_falls_back(tmp_path, monkeypatch):
    import httpx

    import autoedit.models as module

    root = Path(__file__).resolve().parents[1]
    cfg = Config(root / "configs/experiment.yaml", "local")
    store = Store(tmp_path / "state.sqlite")
    store.start_run("r")

    class Unavailable:
        def __init__(self, **kwargs):
            assert kwargs["trust_env"] is False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def post(self, url, **kwargs):
            assert url.startswith("http://127.0.0.1:8000/")
            raise httpx.ConnectError("controlled service unavailable")

    monkeypatch.setattr(module.httpx, "Client", Unavailable)
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    with pytest.raises(httpx.ConnectError):
        module.ModelClient(cfg, store, "r", tmp_path / "calls").ask(
            "test", "visible facts", Observation
        )
    assert store.stats("r")["model_calls"] == 3
    assert [r[0] for r in store.db.execute("SELECT DISTINCT backend FROM calls")] == ["local"]
    assert len(list((tmp_path / "calls").glob("*.json"))) == 3
    store.close()


def test_director_repairs_infeasible_duration_without_reprompting():
    class PlanningFixture:
        config = SimpleNamespace(budgets=Budgets())
        calls = 0

        def ask(self, role, prompt, schema):
            self.calls += 1
            minimum = 10 if self.calls == 1 else 2
            return schema.model_validate(
                {
                    "rationale": "fixture",
                    "beats": [
                        {
                            "beat_id": str(i),
                            "purpose": "visible action",
                            "query": "rabbit",
                            "min_seconds": minimum,
                            "max_seconds": minimum + 2,
                        }
                        for i in range(3)
                    ],
                }
            )

    fixture = PlanningFixture()
    result = agents.direct(
        fixture, EditingBrief(theme="test", target_seconds=10, min_seconds=8, max_seconds=12), []
    )
    assert fixture.calls == 1
    assert (
        sum(b.min_seconds for b in result.beats) <= 10 <= sum(b.max_seconds for b in result.beats)
    )
    assert [b.beat_id for b in result.beats] == ["0", "1", "2"]
