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
from .util import digest, write_json
from .workflow.graph import build_graph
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
        if manifest["config_digest"] != digest(config.snapshot()):
            raise ValueError(
                "Configuration changed since run; resume requires the original profile/config"
            )
    else:
        if manifest_path.exists():
            raise ValueError("Run already exists; use resume")
        brief = EditingBrief.model_validate_json(Path(brief_path).read_text())
        manifest = {
            "workflow_version": 3,
            "run_id": run_id,
            "brief": brief.model_dump(),
            "inputs": [str(Path(p).resolve(strict=True)) for p in inputs],
            "start": start,
            "end": end,
            "config_digest": digest(config.snapshot()),
            "profile": config.profile,
        }
        write_json(manifest_path, manifest)
        write_json(directory / "config.json", config.snapshot())
    store = Store(config.path_for("project_database"))
    store.start_run(run_id)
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
            if resume and not graph.get_state(invoke_config).values:
                raise ValueError("No checkpoint for this run")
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
                state = graph.get_state(invoke_config).values
                required = {
                    "director": "library",
                    "editor": "packages",
                    "render": "timeline_version",
                    "reviewer": "artifact",
                }[from_stage]
                if required not in state:
                    raise ValueError("Required previous-stage artifact is missing")
                graph.update_state(
                    invoke_config,
                    {"status": "running", "route": from_stage, "edit_errors": 0},
                    as_node=predecessors[from_stage],
                )
                write_json(
                    directory / "restart_receipt.json",
                    {"from_stage": from_stage, "budgets_reset": False, "library_reused": True},
                )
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
                timeline_version=state.get("timeline_version", 0),
                artifact=state.get("artifact"),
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
        store.db.execute(
            "UPDATE runs SET status=? WHERE id=?", (result.get("status", "failed"), run_id)
        )
        result["usage"] = store.stats(run_id)
        write_json(directory / "run_report.json", result)
        store.close()
    return result
