import datetime
import json
import shutil
import uuid
from fractions import Fraction
from pathlib import Path

import typer

from .config import Config
from .media import ingest, render
from .project import ProjectService, span_seconds
from .schemas import Clip, EditingBrief, TimelinePatch
from .store import Store
from .util import write_json

app = typer.Typer(
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    help="Evidence-backed local video editing. All mutations use validated timeline patches.",
)


def new_id(prefix):
    return (
        prefix
        + "_"
        + datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S")
        + "_"
        + uuid.uuid4().hex[:6]
    )


def services(config):
    cfg = Config(config)
    store = Store(cfg.path_for("project_database"))
    return cfg, store, ProjectService(store)


@app.command()
def doctor(config: Path | None = None, check_model: bool = False):
    """Check local tools/configuration; optionally query configured model identity."""
    cfg, store, _ = services(config)
    result = {
        "profile": cfg.profile,
        "ffmpeg": shutil.which("ffmpeg"),
        "ffprobe": shutil.which("ffprobe"),
        "database": str(cfg.path_for("project_database")),
        "sqlite_fts5": True,
        "model_checked": False,
    }
    if check_model:
        import httpx

        backend = cfg.backend("reason")
        with httpx.Client(trust_env=backend["name"] != "local", timeout=10) as client:
            response = client.get(
                backend["base_url"] + "/models",
                headers={"Authorization": "Bearer " + backend["api_key"]}
                if backend["api_key"]
                else {},
            )
            response.raise_for_status()
            result["models"] = response.json()
            result["model_checked"] = True
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    store.close()


@app.command()
def replay(
    plan: Path = typer.Option(...),
    asset_map: Path = typer.Option(...),
    config: Path | None = None,
    max_shots: int = 0,
    clip_seconds: float = 0,
    project: str = "",
):
    """Replay legacy source intervals with the current renderer (no model calls)."""
    cfg, store, service = services(config)
    run_id = project or new_id("replay")
    directory = cfg.path_for("run_root") / run_id
    directory.mkdir(parents=True, exist_ok=True)
    original = json.loads(plan.read_text())
    mapping = json.loads(asset_map.read_text())["aliases"]
    shots = original["shots"][: max_shots or None]
    source_fps = Fraction(str(original["fps"]))
    assets = {}
    clips = []
    for i, shot in enumerate(shots):
        alias = shot["source_filename"]
        if alias not in mapping:
            raise ValueError(f"Missing explicit asset mapping: {alias}")
        path = Path(mapping[alias])
        path = path if path.is_absolute() else cfg.root / path
        if alias not in assets:
            assets[alias] = ingest(path, directory / "assets", store)
        asset = assets[alias]
        start = Fraction(shot["source_start_frame"], 1) / source_fps
        end = Fraction(shot["source_end_frame_exclusive"], 1) / source_fps
        if clip_seconds:
            end = min(end, start + Fraction(str(clip_seconds)))
        span = span_seconds(asset, float(start), float(end))
        clips.append(Clip(clip_id=f"legacy_{i + 1:03d}", span=span, beat_id=shot.get("beat", "")))
    duration = sum(
        float((c.span.out_pts - c.span.in_pts) * store.asset(c.span.asset_id).time_base.value)
        for c in clips
    )
    brief = EditingBrief(
        theme=original.get("theme", "Historical replay"),
        target_seconds=min(duration, 90),
        min_seconds=max(0.01, duration - 1),
        max_seconds=min(90, duration + 1),
    )
    service.create(run_id, brief, cfg.output, assets=assets.values())
    patch = TimelinePatch(
        base_version=0,
        operation_id="import-legacy-v1",
        operations=[{"kind": "insert", "index": i, "clip": c} for i, c in enumerate(clips)],
    )
    timeline = service.commit(run_id, patch)
    write_json(directory / "brief.json", brief)
    write_json(directory / "edit_plan.json", patch)
    write_json(directory / "timeline_v001.json", timeline)
    write_json(directory / "config.json", cfg.snapshot(resolve_agents=False))
    write_json(
        directory / "replay_import.json",
        {
            "source_plan": str(plan.resolve()),
            "asset_map": str(asset_map.resolve()),
            "mode": "renderer_only",
            "model_calls": 0,
            "legacy_fps": str(source_fps),
            "output_fps": f"{cfg.output.fps_num}/{cfg.output.fps_den}",
            "treatment": "Source intervals/order replayed; legacy fades/grade/loudnorm not replicated. Original audio with 15ms edges.",
        },
    )
    artifact = render(timeline, store, directory / "render_v001")
    typer.echo(json.dumps({"project": run_id, "artifact": artifact}, ensure_ascii=False, indent=2))
    store.close()


@app.command()
def revise(
    project: str = typer.Option(...),
    patch: Path = typer.Option(...),
    config: Path | None = None,
    render_video: bool = True,
):
    """Apply an explicit typed patch; untouched clip source ranges remain unchanged."""
    cfg, store, service = services(config)
    timeline = service.commit(project, TimelinePatch.model_validate_json(patch.read_text()))
    directory = cfg.path_for("run_root") / project
    write_json(directory / f"timeline_v{timeline.version:03d}.json", timeline)
    result = (
        render(timeline, store, directory / f"render_v{timeline.version:03d}")
        if render_video
        else timeline.model_dump()
    )
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    store.close()


@app.command()
def rollback(
    project: str = typer.Option(...),
    version: int = typer.Option(...),
    operation_id: str = typer.Option(...),
    config: Path | None = None,
):
    """Create a new version from historical content, preserving immutable history."""
    cfg, store, service = services(config)
    patch = service.rollback_patch(project, version, operation_id)
    timeline = service.commit(project, patch)
    directory = cfg.path_for("run_root") / project
    write_json(directory / f"timeline_v{timeline.version:03d}.json", timeline)
    typer.echo(timeline.model_dump_json(indent=2))
    store.close()


@app.command()
def export(project: str = typer.Option(...), config: Path | None = None, version: int = -1):
    """Render an immutable timeline version; export does not imply semantic approval."""
    cfg, store, service = services(config)
    timeline = service.current(project, None if version < 0 else version)
    result = render(
        timeline, store, cfg.path_for("run_root") / project / f"render_v{timeline.version:03d}"
    )
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    store.close()


@app.command()
def run(
    brief: Path = typer.Option(...),
    source: list[Path] = typer.Option(...),
    config: Path | None = None,
    profile: str = "local",
    start: float = 0,
    end: float = 0,
    run_id: str = "",
    stop_after: str = "",
):
    """Run the bounded six-stage graph; source range applies to a single-file pilot."""
    from .pipeline import execute

    result = execute(
        Config(config, profile),
        run_id or new_id("run"),
        brief,
        source,
        start,
        end,
        stop_after=stop_after,
    )
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] == "failed":
        raise typer.Exit(1)


@app.command()
def resume(
    run: str = typer.Option(...),
    config: Path | None = None,
    from_stage: str = "",
    stop_after: str = "",
    profile: str = "",
):
    """Resume persisted graph state, reconciling idempotent external writes."""
    from .pipeline import execute

    cfg = Config(config)
    if not profile:
        if Path(run).name != run or run in (".", ".."):
            raise typer.BadParameter("Invalid run ID")
        manifest = json.loads((cfg.path_for("run_root") / run / "run_manifest.json").read_text())
        profile = manifest["profile"]
    result = execute(
        Config(config, profile), run, resume=True, from_stage=from_stage, stop_after=stop_after
    )
    typer.echo(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] == "failed":
        raise typer.Exit(1)


@app.command()
def studio(
    port: int = typer.Option(8778, min=1, max=65535),
    config: Path | None = None,
    profile: str = "",
    media_dir: Path | None = typer.Option(None, exists=True, file_okay=False),
    env_file: Path | None = typer.Option(None, exists=True, dir_okay=False),
):
    """Open a local browser workbench for submitting briefs and reviewing finished edits."""
    try:
        import uvicorn

        from .studio.server import create_app
    except ModuleNotFoundError as exc:
        if exc.name not in {"starlette", "uvicorn"}:
            raise
        raise typer.BadParameter("Install the studio extra: pip install -e '.[studio]'") from exc
    if env_file:
        from dotenv import load_dotenv

        load_dotenv(env_file, override=False)
    app = create_app(Config(config, profile), media_dir=media_dir)
    typer.echo(f"AutoEdit Studio: http://127.0.0.1:{port}/")
    uvicorn.run(app, host="127.0.0.1", port=port)


@app.command("relay-trial", hidden=True)
def relay_trial(
    source: Path = typer.Option(...),
    request: str = typer.Option(...),
    output: Path = typer.Option(...),
    backend: str = "api",
):
    """Build and review a relay edit, inject an early cut, and locally repair it."""
    from .relay import run_graph

    typer.echo(json.dumps(run_graph(source, request, backend, output), ensure_ascii=False))
