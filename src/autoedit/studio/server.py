"""Single-user workbench. The browser submits a brief and source references to execute()."""

import asyncio
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from pydantic import Field
from starlette.applications import Starlette
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from ..pipeline import execute
from ..schemas import Contract, EditingBrief
from ..util import write_json
from ..workflow.operations import needs_speech_analysis, resolve_operation
from .jobs import job_detail, job_summary, media_file, read_record

STATIC = Path(__file__).with_name("static")
VIDEO = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi", ".ts", ".mts"}
MAX_UPLOAD = 2 * 1024**3


class JobRequest(Contract):
    brief: EditingBrief
    sources: list[str] = Field(min_length=1, max_length=20)


def listed_source(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() not in VIDEO or not path.is_file():
        raise HTTPException(400, "素材已移动或不可读取")
    return path


def create_app(config, media_dir=None):
    root = config.path_for("run_root")
    library = Path(media_dir).resolve() if media_dir else config.path_for("asset_root")
    uploads = root / ".studio" / "uploads"
    jobs = root / ".studio" / "jobs"
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="autoedit")
    active = set()

    @asynccontextmanager
    async def lifespan(app):
        yield
        pool.shutdown(wait=True)

    def resolve_source(ref):
        kind, _, name = ref.partition(":")
        if kind == "library":
            return listed_source(library, name)
        if kind == "upload" and re.fullmatch(r"[a-f0-9]{32}", name):
            receipt = uploads / name / "upload.json"
            if receipt.is_file():
                return listed_source(receipt.parent, json.loads(receipt.read_text())["filename"])
        raise HTTPException(400, "无效素材引用")

    async def preview_source(request):
        path = resolve_source(request.query_params.get("ref", ""))
        mime = {".ts": "video/mp2t", ".mts": "video/mp2t"}.get(path.suffix.lower())
        return FileResponse(path, media_type=mime, headers={"X-Content-Type-Options": "nosniff"})

    def model_info():
        try:
            routes = config.resolved_agents()
        except ValueError as exc:
            return {}, str(exc)
        return {
            role: {"model": route["model"], "provider": route["name"]}
            for role, route in routes.items()
        }, ""

    async def home(request):
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    def workspace(request):
        sources = sorted(
            str(p.relative_to(library))
            for p in library.rglob("*")
            if p.suffix.lower() in VIDEO and p.is_file() and p.resolve().is_relative_to(library)
        )
        routes, error = model_info()
        return JSONResponse(
            {
                "profile": config.profile,
                "model_error": error,
                "models": routes,
                "output": config.output.model_dump(),
                "library": sources,
            },
            headers={"Cache-Control": "no-store"},
        )

    def verify_post(request):
        # Browsers cannot send our custom header cross-origin without a CORS preflight.
        if request.headers.get("x-autoedit-studio") != "1":
            raise HTTPException(403, "请从本地工作台提交")
        origin = request.headers.get("origin")
        if origin and urlsplit(origin).netloc != request.headers.get("host"):
            raise HTTPException(403, "来源不匹配")

    async def upload(request):
        verify_post(request)
        name = request.query_params.get("name", "")
        if (
            not name
            or len(name.encode()) > 240
            or "/" in name
            or "\\" in name
            or any(ord(c) < 32 for c in name)
            or Path(name).suffix.lower() not in VIDEO
        ):
            raise HTTPException(400, "请选择视频文件")
        folder = uploads / uuid4().hex
        folder.mkdir(parents=True, mode=0o700)
        size = 0
        try:
            with (folder / name).open("xb") as dest:
                async for block in request.stream():
                    size += len(block)
                    if size > MAX_UPLOAD:
                        raise HTTPException(413, "单个文件上传上限为 2 GiB，可改用服务器素材目录")
                    dest.write(block)
            if not size:
                raise HTTPException(400, "上传文件为空")
            write_json(folder / "upload.json", {"filename": name})
        except BaseException:
            shutil.rmtree(folder)
            raise
        return JSONResponse({"source": "upload:" + folder.name}, status_code=201)

    def run(job_id, paths):
        folder = jobs / job_id
        try:
            write_json(folder / "status.json", {"status": "running"})
            result = execute(config, job_id, folder / "brief.json", paths)
            write_json(
                folder / "status.json",
                {
                    "status": result["status"],
                    "detail": result.get("error") or result.get("feedback", ""),
                },
            )
        except Exception as exc:
            write_json(folder / "status.json", {"status": "failed", "detail": str(exc)})

    async def submit(request):
        verify_post(request)
        try:
            spec = JobRequest.model_validate(await request.json())
        except ValueError as exc:
            raise HTTPException(422, "请检查素材、剪辑要求和时长范围") from exc
        if not spec.brief.theme.strip() or len(set(spec.sources)) != len(spec.sources):
            raise HTTPException(422, "请输入剪辑要求并移除重复素材")
        try:
            operation = resolve_operation(spec.brief, len(spec.sources))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if operation != "remove_freezes" and not needs_speech_analysis(spec.brief):
            _, issue = model_info()
            if issue:
                raise HTTPException(503, issue)
        paths = [resolve_source(ref) for ref in spec.sources]
        if len(set(paths)) != len(paths):
            raise HTTPException(422, "请移除重复素材")
        job_id = str(uuid4())
        folder = jobs / job_id
        folder.mkdir(parents=True, mode=0o700)
        write_json(folder / "brief.json", spec.brief.model_dump(exclude_unset=True))
        write_json(
            folder / "sources.json",
            {
                "items": [
                    {"name": path.name, "ref": ref}
                    for path, ref in zip(paths, spec.sources, strict=True)
                ]
            },
        )
        write_json(folder / "status.json", {"status": "queued"})
        # Keep the active index on the event loop. On restart, persisted unfinished jobs
        # become interrupted and can be resumed using the ordinary CLI checkpoint.
        active.add(job_id)
        future = asyncio.get_running_loop().run_in_executor(pool, run, job_id, paths)
        future.add_done_callback(lambda _: active.discard(job_id))
        return JSONResponse({"id": job_id}, status_code=202)

    def lookup(request):
        job_id = str(request.path_params["job"])
        folder = jobs / job_id
        if not (folder / "status.json").is_file():
            raise HTTPException(404, "未找到此任务")
        return job_id, folder, root / job_id

    def history(request):
        folders = [
            p.parent
            for p in jobs.glob("*/brief.json")
            if re.fullmatch(r"[a-f0-9-]{36}", p.parent.name)
            and (p.parent / "status.json").is_file()
        ]
        folders.sort(key=lambda p: (p / "brief.json").stat().st_mtime, reverse=True)
        recent = [job_summary(p, root / p.name, active) for p in folders[:30]]
        return JSONResponse({"jobs": recent}, headers={"Cache-Control": "no-store"})

    def status(request):
        _, folder, directory = lookup(request)
        return JSONResponse(
            job_detail(folder, directory, active), headers={"Cache-Control": "no-store"}
        )

    def video(request):
        _, _, directory = lookup(request)
        kind = request.path_params["kind"]
        path = media_file(directory, read_record(directory / "run_report.json"), kind)
        if not path:
            raise HTTPException(404, "没有可用的对应版本视频")
        return FileResponse(path, media_type="video/mp4", headers={"Cache-Control": "no-store"})

    async def error(request, exc):
        return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)

    return Starlette(
        routes=[
            Route("/", home),
            Route("/api/workspace", workspace),
            Route("/api/source", preview_source),
            Route("/api/uploads", upload, methods=["POST"]),
            Route("/api/jobs", history),
            Route("/api/jobs", submit, methods=["POST"]),
            Route("/api/jobs/{job:uuid}", status),
            Route("/api/jobs/{job:uuid}/{kind}", video),
            Mount("/static", app=StaticFiles(directory=STATIC)),
        ],
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])],
        lifespan=lifespan,
        exception_handlers={HTTPException: error},
    )
