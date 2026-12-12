"""Start and resume a bounded edit with persistent checkpoints."""

import json
import re
import traceback
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from .schemas import (
    BudgetExceeded,
    EditingBrief,
)
from .store import Store
from .util import digest, file_hash, write_json
from .workflow.graph import build_graph
from .workflow.operations import needs_speech_analysis, resolve_operation
from .workflow.state import State

__all__ = ["State", "build_graph", "execute"]


def execute(
    config,
    run_id,
    brief_path=None,
    inputs=None,
    start=0,
    end=0,
    stop_after="",
    resume=False,
    from_stage="",
):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", run_id):
        raise ValueError("run_id must be a safe identifier")
    directory = config.path_for("run_root") / run_id
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "run_manifest.json"
    if resume:
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("workflow_version") != 3:
            revision = "ce1e01c" if manifest.get("workflow_version") == 2 else "e9fd4bb"
            raise ValueError(
                f"Legacy checkpoint: use AutoEdit {revision} to resume it, or start a new run ID"
            )
        snapshot = config.snapshot(resolve_agents=not manifest.get("model_free", False))
        if manifest["config_digest"] != digest(snapshot):
            # Pre-routing snapshots did not record all models. Compare the fields
            # they actually persisted, including any recorded provider overrides.
            original = json.loads((directory / "config.json").read_text())
            if manifest.get("resolved_routes") or digest(original) != manifest["config_digest"]:
                raise ValueError("Configuration changed since run; use the original profile/config")
            keys = original.get("resolved_agents", {})
            if keys:
                snapshot["resolved_agents"] = {k: snapshot["resolved_agents"].get(k) for k in keys}
            else:
                snapshot.pop("resolved_agents", None)
        if manifest["config_digest"] != digest(snapshot):
            raise ValueError(
                "Configuration changed since run; resume requires the original profile/config"
            )
    else:
        if manifest_path.exists():
            raise ValueError("Run already exists; use resume")
        brief = EditingBrief.model_validate_json(Path(brief_path).read_text())
        paths = [str(Path(p).resolve(strict=True)) for p in inputs]
        model_free = (
            needs_speech_analysis(brief) or resolve_operation(brief, len(paths)) == "remove_freezes"
        )
        snapshot = config.snapshot(resolve_agents=not model_free)
        manifest = {
            "workflow_version": 3,
            "run_id": run_id,
            "brief": brief.model_dump(exclude_unset=True),
            "inputs": paths,
            "model_free": model_free,
            "resolved_routes": not model_free,
            "start": start,
            "end": end,
            "config_digest": digest(snapshot),
            "profile": config.profile,
        }
        write_json(manifest_path, manifest)
        write_json(directory / "config.json", snapshot)
    store = Store(config.path_for("project_database"))
    started = False
    result = {"run_id": run_id, "directory": str(directory)}
    try:
        with SqliteSaver.from_conn_string(
            str(config.path_for("checkpoint_database"))
        ) as checkpointer:
            graph = build_graph(
                config, store, run_id, directory, manifest, checkpointer, stop_after
            )
            (directory / "graph.mmd").write_text(graph.get_graph().draw_mermaid())
            invoke_config = {"configurable": {"thread_id": run_id}, "recursion_limit": 120}
            if resume:
                saved = graph.get_state(invoke_config)
                state = saved.values
                if not state:
                    raise ValueError("No checkpoint for this run")
                # Never fill a shared source cache from a replaced file under an old hash.
                pending = {from_stage} if from_stage else set(saved.next)
                if pending.intersection({"understand", "director", "retrieval", "editor"}):
                    for asset in state.get("assets", []):
                        if file_hash(asset["path"]) != asset["sha256"]:
                            raise ValueError(
                                "Source content changed since ingest. Use a new run ID"
                            )
            if from_stage:
                predecessors = {
                    "director": "understand",
                    "editor": "retrieval",
                    "render": "commit",
                    "reviewer": "render",
                }
                if not resume or from_stage not in predecessors:
                    raise ValueError(
                        "Explicit restart supports director/editor/render/reviewer on an existing run"
                    )
                required = {
                    "director": "library",
                    "editor": "packages",
                    "render": "timeline_version",
                    "reviewer": "artifact",
                }[from_stage]
                if state.get("operation") in {
                    "order_sources",
                    "assemble_storyboard",
                    "remove_freezes",
                }:
                    if from_stage == "director":
                        raise ValueError(
                            "This operation plans clips at the editor stage; restart from editor"
                        )
                    if from_stage == "editor":
                        ordering = state["operation"] in {"order_sources", "assemble_storyboard"}
                        predecessors["editor"] = "understand" if ordering else "preprocess"
                        required = "library" if ordering else "spans"
                if not state.get(required):
                    raise ValueError("Required previous-stage artifact is missing")
                reset = {
                    "status": "running",
                    "route": from_stage,
                    "edit_errors": 0,
                    "feedback": "",
                    "review": {},
                    "blocked_edits": {},
                }
                if from_stage != "reviewer":
                    reset["artifact"] = {}
                if from_stage in {"director", "editor"}:
                    reset.update(patch={}, timeline_version=0)
                if from_stage == "director":
                    reset.update(story={}, packages=[])
                graph.update_state(
                    invoke_config,
                    reset,
                    as_node=predecessors[from_stage],
                )
                write_json(
                    directory / "restart_receipt.json",
                    {"from_stage": from_stage, "budgets_reset": False, "library_reused": True},
                )
            store.start_run(run_id)
            started = True
            if resume:
                write_json(directory / "run_report.json", {**result, "status": "running"})
            state = graph.invoke(
                None
                if resume
                else {
                    "run_id": run_id,
                    "status": "running",
                    "repairs": 0,
                    "story_round": 0,
                    "edit_errors": 0,
                },
                invoke_config,
            )
            snapshot = graph.get_state(invoke_config)
            result.update(
                status="interrupted" if snapshot.next else state["status"],
                next_nodes=list(snapshot.next),
                operation=state.get("operation", "free_edit"),
                timeline_version=state.get("timeline_version", 0),
                artifact=state.get("artifact") or None,
                feedback=state.get("feedback", ""),
            )
            write_json(directory / "state_snapshot.json", state)
    except Exception as exc:
        result.update(
            status="needs_review" if isinstance(exc, BudgetExceeded) else "failed",
            error_type=type(exc).__name__,
            error=str(exc),
        )
        (directory / "error.log").write_text(traceback.format_exc())
    finally:
        if started or not resume:
            store.db.execute(
                "UPDATE runs SET status=? WHERE id=?", (result.get("status", "failed"), run_id)
            )
            result["usage"] = store.stats(run_id)
            result["usage"]["tokens"] = store.token_usage(run_id)
            write_json(directory / "run_report.json", result)
        store.close()
    return result
