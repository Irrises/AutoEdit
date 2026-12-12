"""Topology, node budgets and checkpoint boundaries."""

from dataclasses import replace
from pathlib import Path

from langgraph.graph import END, START, StateGraph

from ..models import ModelClient
from ..project import ProjectService
from ..schemas import EditingBrief
from ..util import write_json
from .context import RunContext
from .stages.editing import commit, editor
from .stages.planning import director, retrieval
from .stages.preprocessing import preprocess
from .stages.rendering import render_preview
from .stages.review import deliver, reviewer
from .stages.understanding import understand
from .state import State


def build_graph(config, store, run_id, directory, manifest, checkpointer=None, stop_after=""):
    directory = Path(directory)
    ctx = RunContext(
        config,
        store,
        run_id,
        directory,
        manifest,
        EditingBrief.model_validate(manifest["brief"]),
        ProjectService(store),
        ModelClient(config, store, run_id, directory / "model_calls"),
    )

    def guarded(node):
        def run_node(state: State):
            store.check_time(run_id, config.budgets)
            write_json(
                directory / "progress.json",
                {
                    "stage": node.__name__,
                    "run_id": run_id,
                    "operation": state.get("operation", ctx.brief.operation),
                    "stats": store.stats(run_id),
                },
            )
            print(f"[{run_id}] {node.__name__}", flush=True)
            if node is not preprocess and "effective_brief" in state:
                brief = EditingBrief.model_validate(state["effective_brief"])
                return node(replace(ctx, brief=brief), state)
            return node(ctx, state)

        return run_node

    def stop(state):
        return {"status": "needs_review"}

    def after_preprocess(state):
        if state.get("status") == "needs_review":
            return "stop"
        return "editor" if state.get("operation") == "remove_freezes" else "understand"

    graph = StateGraph(State)
    for name, func in {
        "preprocess": preprocess,
        "understand": understand,
        "director": director,
        "retrieval": retrieval,
        "editor": editor,
        "commit": commit,
        "render": render_preview,
        "reviewer": reviewer,
        "deliver": deliver,
    }.items():
        graph.add_node(name, guarded(func))
    graph.add_node("stop", stop)
    for left, right in [
        (START, "preprocess"),
        ("commit", "render"),
        ("render", "reviewer"),
        ("deliver", END),
        ("stop", END),
    ]:
        graph.add_edge(left, right)
    graph.add_conditional_edges(
        "preprocess",
        after_preprocess,
        ["stop", "understand", "editor"],
    )
    graph.add_conditional_edges(
        "understand",
        lambda state: "editor"
        if state.get("operation") in {"order_sources", "assemble_storyboard"}
        else "director",
        ["director", "editor"],
    )
    for node, targets in [
        ("director", ["retrieval", "stop"]),
        ("retrieval", ["director", "editor", "stop"]),
        ("editor", ["editor", "commit", "stop"]),
        ("reviewer", ["director", "editor", "deliver", "stop"]),
    ]:
        graph.add_conditional_edges(node, lambda state: state["route"], {t: t for t in targets})
    if stop_after and stop_after not in graph.nodes:
        raise ValueError("Unknown --stop-after stage")
    return graph.compile(
        checkpointer=checkpointer, interrupt_after=[stop_after] if stop_after else None
    )
