"""Relay edit trial. Media evidence, edit propositions and evaluation are separate."""

import argparse
import json
import os
import re
import time
from argparse import Namespace
from pathlib import Path
from typing import Literal, TypedDict

from dotenv import dotenv_values
from langgraph.graph import END, START, StateGraph
from PIL import Image, ImageDraw

from ..config import Config
from ..media import ingest, render, sample
from ..models import ModelClient
from ..project import ProjectService, source_at_frame, span_seconds
from ..schemas import Contract, EditingBrief, Evidence, SourceSpan, TimelinePatch
from ..store import Store
from ..util import digest, file_hash, write_json


class Answer(Contract):
    answer: str


class Note(Contract):
    timestamp: float
    observation: str


class Notes(Contract):
    frames: list[Note]


class Need(Contract):
    need_id: str
    query: str
    criterion: str


class Needs(Contract):
    needs: list[Need]


class Shot(Contract):
    need_id: str
    start: float
    end: float
    reason: str


class Plan(Contract):
    shots: list[Shot]
    search_time: float


class Exchange(Contract):
    visible: bool
    before: float
    secured: float
    team_and_evidence: str


class Coverage(Contract):
    factual_summary: str
    missing_visual_requirements: list[str]


class Finding(Contract):
    status: Literal["repair", "pass", "uncertain"]
    clip_id: str
    evidence: str


def read(path):
    return json.loads(path.read_text())


def brief_from(text):
    target = re.search(r"目标\s*(\d+(?:\.\d+)?)\s*秒", text)
    limits = re.search(r"(\d+)\s*[-–—至]\s*(\d+)\s*秒", text)
    if not target or not limits:
        raise ValueError("Include a target and an allowed range in seconds")
    return EditingBrief(
        theme=text,
        target_seconds=float(target[1]),
        min_seconds=float(limits[1]),
        max_seconds=float(limits[2]),
    )


def configure(profile):
    cfg = Config(profile=profile)
    path = os.getenv("AUTOEDIT_PROVIDER_ENV")
    if path:
        provider = dotenv_values(path)
        for dest, key in [
            ("AUTOEDIT_API_KEY", "CRAYOTTER_API_KEY"),
            ("AUTOEDIT_API_MODEL", "CRAYOTTER_MODEL_NAME"),
            ("AUTOEDIT_API_BASE_URL", "CRAYOTTER_BASE_URL"),
            ("HTTPS_PROXY", "HTTPS_PROXY"),
        ]:
            if provider.get(key):
                os.environ[dest] = provider[key]
        os.environ["AUTOEDIT_API_PROTOCOL"] = "responses"
    return cfg


def read_frames(asset, seconds, folder, size):
    step = int(1 / asset.fps.value / asset.time_base.value)
    result = []
    folder.mkdir(parents=True, exist_ok=True)
    # Asset IDs protect against collisions between source and rendered versions.
    cache = Path(os.environ["AUTOEDIT_RELAY_CACHE"]) / asset.asset_id
    for second in seconds:
        pts = min(
            asset.end_pts - step,
            max(asset.start_pts, asset.start_pts + round(second * float(asset.fps.value)) * step),
        )
        span = SourceSpan(asset_id=asset.asset_id, in_pts=pts, out_pts=pts + step)
        key = digest([asset.sha256, pts, size, "sample-v1"])[:24]
        existed = (cache / (key + ".jpg")).exists()
        evidence = sample(asset, span, cache, 1, size)[0]
        result.append(evidence)
        with (folder / "requests.jsonl").open("a") as log:
            log.write(
                json.dumps(
                    dict(
                        pts=pts,
                        actual_pts=evidence.actual_pts,
                        asset=asset.asset_id,
                        cache_hit=existed,
                        path=evidence.path,
                    )
                )
                + "\n"
            )
    return result


def sheet(asset, frames, path, width=350, columns=4):
    height = width * 9 // 16
    canvas = Image.new(
        "RGB", (width * columns, (height + 24) * ((len(frames) + columns - 1) // columns))
    )
    draw = ImageDraw.Draw(canvas)
    for i, frame in enumerate(frames):
        x = i % columns * width
        y = i // columns * (height + 24)
        with Image.open(frame.path) as image:
            canvas.paste(image.resize((width, height)), (x, y))
        draw.text(
            (x + 4, y + height + 3),
            f"{float((frame.actual_pts - asset.start_pts) * asset.time_base.value):.3f} s",
            fill="white",
        )
    canvas.save(path, quality=89)
    write_json(path.with_suffix(".json"), [f.model_dump() for f in frames])
    return Evidence(
        path=str(path),
        requested_pts=frames[0].actual_pts,
        actual_pts=frames[0].actual_pts,
        sha256=file_hash(path),
    )


def build_notes(model, asset, root, store):
    lib = digest([asset.sha256, model.config.backend("library")["model"], "overview-r2", 5])
    folder = root / "library" / lib
    folder.mkdir(parents=True, exist_ok=True)
    for offset in range(0, int(float(asset.duration)) + 1, 80):
        times = list(range(offset, min(offset + 80, int(float(asset.duration)) + 1), 5))
        path = folder / f"notes_{offset}.json"
        if path.exists():
            continue
        frames = read_frames(asset, times, folder / "frames", 512)
        grid = sheet(asset, frames, folder / f"overview_{offset}.jpg")
        results = model.ask(
            "library",
            "Render a factual English lookup index, one entry for EVERY labelled time on the sheet. Describe what is visible, distinguish live race, replay, handoff/exchange, finish, opening animation, podium and team reactions. No invented contacts.",
            Notes,
            [grid],
            capability="library",
        )
        if not {round(n.timestamp, 2) for n in results.frames} == set(times):
            raise ValueError(f"Frame/time count mismatch at {offset}")
        write_json(path, results)
    notes = [n for p in sorted(folder.glob("notes_*.json")) for n in read(p)["frames"]]
    notes.sort(key=lambda n: n["timestamp"])
    store.db.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS relay_notes USING fts5(library UNINDEXED,seconds UNINDEXED,observation)"
    )
    with store.transaction():
        store.db.execute("DELETE FROM relay_notes WHERE library=?", (lib,))
        store.db.executemany(
            "INSERT INTO relay_notes VALUES(?,?,?)",
            [(lib, n["timestamp"], n["observation"]) for n in notes],
        )
    return lib, notes


def lookup(store, lib, query):
    terms = re.findall(r"[a-zA-Z]+", query)
    if not terms:
        return []
    expr = " OR ".join('"' + t + '"' for t in terms[:12])
    return [
        dict(x)
        for x in store.db.execute(
            "SELECT seconds,observation FROM relay_notes WHERE relay_notes MATCH ? AND library=? ORDER BY rank LIMIT 5",
            (expr, lib),
        )
    ]


def checked_exchange(model, asset, folder, times, role, size=500):
    frames = read_frames(asset, times, folder / "frames", 960)
    grids = [
        sheet(asset, frames[i : i + 12], folder / f"{role}_{i}.jpg", size, 3)
        for i in range(0, len(frames), 12)
    ]
    event = model.ask(
        role,
        "These sheets are chronological, labelled in source seconds. Find ONE visible baton exchange. Identify team, incoming/outgoing runner and baton color. before = a labelled frame just BEFORE transfer where the receiver does not yet own the baton. secured = a later labelled frame showing the SAME receiver independently carrying the baton after separation. If unsupported return visible=false. Use only labelled times.",
        Exchange,
        grids,
        capability="observe",
    )
    labels = {
        round(float((f.actual_pts - asset.start_pts) * asset.time_base.value), 3) for f in frames
    }
    if (
        not event.visible
        or event.before not in labels
        or event.secured not in labels
        or event.before >= event.secured
    ):
        write_json(
            folder / f"{role}_gap.json",
            {
                "need_id": "handoff",
                "status": "insufficient",
                "model_observation": event.model_dump(),
                "observed_times": sorted(labels),
            },
        )
        raise ValueError("Unconfirmed exchange: " + event.model_dump_json())
    return event


def save_render(engine, store, project, patch, folder):
    tl = engine.commit(project, patch)
    out = folder / f"v{tl.version}"
    write_json(out / "timeline.json", tl)
    record = render(tl, store, out)
    write_json(
        out / "cut_map.json",
        [
            source_at_frame(tl, store, f)
            for c in tl.clips[1:]
            for f in (c.output_start_frame - 1, c.output_start_frame)
        ],
    )
    return tl, record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=[
            "probe",
            "library",
            "plan",
            "draft",
            "initial-review",
            "fault",
            "review",
            "repair",
            "check",
        ],
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--request", required=True)
    parser.add_argument("--backend", choices=["api", "local", "hybrid"], default="api")
    execute_stage(parser.parse_args())


def execute_stage(args):
    started = time.time()
    try:
        return _execute(args)
    finally:
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / "stage_times.jsonl").open("a") as log:
            log.write(
                json.dumps(
                    dict(
                        stage=args.stage,
                        backend=args.backend,
                        started=started,
                        elapsed=time.time() - started,
                    )
                )
                + "\n"
            )


def _execute(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.environ["AUTOEDIT_RELAY_CACHE"] = str(root / "evidence")
    cfg = configure(args.backend)
    store = Store(root / "project.sqlite")
    run = "relay_" + args.backend
    store.start_run(run)
    model = ModelClient(cfg, store, run, root / "calls")
    asset = ingest(args.source, root / "assets", store)
    brief = brief_from(args.request)
    identity = {
        "source_sha256": asset.sha256,
        "source_time_base": asset.time_base.model_dump(),
        "source_fps": asset.fps.model_dump(),
        "request": args.request,
    }
    identity_path = root / "input.json"
    if identity_path.exists() and read(identity_path) != identity:
        raise ValueError("Output directory belongs to another source or request")
    write_json(identity_path, identity)
    engine = ProjectService(store)
    engine.create(run, brief, cfg.output)
    if args.stage == "probe":
        frames = read_frames(asset, [0, 60], root / "probe_frames", 384)
        text = model.ask("probe_text", "Return the result of 3+4 as a string.", Answer)
        vision = model.ask(
            "probe_visual",
            "Describe first then second image briefly.",
            Answer,
            frames,
            capability="observe",
        )
        write_json(
            root / f"probe_{args.backend}.json", {"text": text.answer, "images": vision.answer}
        )
        return
    if args.stage in ["library", "plan"]:
        lib, notes = build_notes(model, asset, root, store)
        if args.stage == "library":
            return
        story = model.ask(
            "director",
            brief.theme
            + " Define needs using EXACT ids start, handoff, finish. Give short English visual search keywords and visible success criteria for each. Overview: "
            + str(notes[::5]),
            Needs,
        )
        hits = {n.need_id: lookup(store, lib, n.query) for n in story.needs}
        write_json(root / "story.json", story)
        write_json(root / "retrieval.json", hits)
        plan = model.ask(
            "editor",
            brief.theme
            + " Pick 3 to 6 SOURCE intervals using the indexed observations below. Exactly one shot with id handoff. Use a clearly visible close-up exchange (replay is acceptable, put it AFTER the live finish as a distinct detail if needed). Place the handoff close to the END of its shot; include another shot afterwards for the cut. Build a coherent chronological live race and team story. search_time is your best source timestamp of that exchange for dense verification. Each ID must be unique. Total length ~75s. Evidence: "
            + str(hits)
            + "\nIndex: "
            + str(notes),
            Plan,
        )
        write_json(root / "plan.json", plan)
        return
    if args.stage == "draft":
        plan = Plan.model_validate(read(root / "plan.json"))
        hand = next(s for s in plan.shots if s.need_id == "handoff")
        folder = root / "verification_source"
        folder.mkdir(exist_ok=True)
        center = round(plan.search_time)
        rough = checked_exchange(
            model, asset, folder, [center + i * 0.5 for i in range(-14, 15)], "locate"
        )
        fine = checked_exchange(
            model,
            asset,
            folder,
            [
                round((rough.before - 0.4) + i * 0.08, 2)
                for i in range(min(40, round((rough.secured - rough.before + 0.96) / 0.08) + 1))
            ],
            "verify",
        )
        write_json(folder / "event.json", fine)
        hand.end = round(fine.secured + 1.2, 2)
        if not hand.start < fine.before:
            raise ValueError("handoff start after action")
        # Independently inspect the proposed material for the other beats before committing.
        others = [shot for shot in plan.shots if shot.need_id != "handoff"]
        grids = []
        for index, shot in enumerate(others):
            times = [
                shot.start + (shot.end - shot.start) * fraction
                for fraction in (0.015, 0.2, 0.4, 0.6, 0.8, 0.985)
            ]
            frames = read_frames(asset, times, folder / "context_frames", 640)
            grids.append(sheet(asset, frames, folder / f"context_{index}.jpg", 360, 3))
        coverage = model.ask(
            "inspect_candidates",
            brief.theme
            + " The handoff is verified separately. Inspect the proposed remaining source clips in order: "
            + str([s.need_id for s in others])
            + ". Describe whether opening is live, race and finish are supported, distinguish replay. Record any missing or uncertain visual requirements.",
            Coverage,
            grids,
            capability="observe",
        )
        write_json(folder / "context_review.json", coverage)
        ops = [
            dict(
                kind="insert",
                index=i,
                clip=dict(
                    clip_id=s.need_id, beat_id=s.need_id, span=span_seconds(asset, s.start, s.end)
                ),
            )
            for i, s in enumerate(plan.shots)
        ]
        save_render(
            engine,
            store,
            run,
            TimelinePatch(base_version=0, operation_id="auto-initial", operations=ops),
            root,
        )
        return
    if args.stage == "fault":
        good = engine.current(run, 1)
        event = Exchange.model_validate(read(root / "verification_source/event.json"))
        clip = next(c for c in good.clips if c.clip_id == "handoff")
        cut = span_seconds(asset, 0, event.before + 0.04).out_pts
        patch = TimelinePatch(
            base_version=1,
            operation_id="early-cut-drill",
            operations=[
                dict(kind="trim", clip_id=clip.clip_id, in_pts=clip.span.in_pts, out_pts=cut)
            ],
        )
        save_render(engine, store, run, patch, root)
        return
    if args.stage in ["initial-review", "review", "check"]:
        version = {"initial-review": 1, "review": 2, "check": 3}[args.stage]
        timeline = engine.current(run, version)
        folder = root / f"v{version}"
        art = read(folder / "render_manifest.json")
        preview = ingest(art["path"], folder / "probe", store)
        grids = []
        for i, clip in enumerate(timeline.clips):
            cut = clip.output_end_frame
            positions = sorted(
                set(
                    min(timeline.total_frames - 1, max(clip.output_start_frame, cut + off))
                    for off in [-55, -36, -24, -15, -8, -4, -1, 0, 3]
                )
            )
            frames = read_frames(
                preview, [f / 30 for f in positions], folder / "review_frames", 800
            )
            grids.append(sheet(preview, frames, folder / f"cut_{i + 1}.jpg", 400, 3))
        verdict = model.ask(
            "review_render",
            f"{brief.theme} Inspect these ACTUAL output frame sequences grouped by shot exit, in order {[c.clip_id for c in timeline.clips]}. Assess the visible sequence, including baton ownership before/after the exchange and its transition to the next shot. Decide pass, repair or uncertain from the images. For a defect identify the clip_id and output time, and describe what is visible in the last frames and the first frame of the next shot. Consider the wide shot and dedicated detail separately.",
            Finding,
            grids,
            capability="observe",
        )
        write_json(
            folder / "review.json",
            dict(**verdict.model_dump(), sha256=art["sha256"], audio_listened=False),
        )
        if args.stage == "check":
            # Re-examine the rendered live-race interval around a source observation of the finish.
            rows = store.db.execute(
                "SELECT seconds,observation FROM relay_notes ORDER BY CAST(seconds AS REAL)"
            ).fetchall()
            first = timeline.clips[0]
            valid = [
                (float(row[0]), row[1])
                for row in rows
                if first.span.in_pts
                <= asset.start_pts + float(row[0]) / float(asset.time_base.value)
                < first.span.out_pts
            ]
            if valid:
                anchor = model.ask(
                    "finish_locator",
                    "Select one exact listed source timestamp closest BEFORE runners cross the finish line; return it as the answer (numeric seconds only). "
                    + str(valid),
                    Answer,
                )
                timestamp = float(anchor.answer)
                if timestamp not in {t for t, _ in valid}:
                    raise ValueError("Finish anchor absent from index")
                out_time = (
                    first.output_start_frame / 30
                    + timestamp
                    - float((first.span.in_pts - asset.start_pts) * asset.time_base.value)
                )
                frames = read_frames(
                    preview,
                    [out_time - 0.4 + i * 0.24 for i in range(22)],
                    folder / "finish_frames",
                    800,
                )
                sheets = [
                    sheet(preview, frames[i : i + 12], folder / f"finish_{i}.jpg", 450, 3)
                    for i in range(0, len(frames), 12)
                ]
                finish = model.ask(
                    "finish_review",
                    "Verify real broadcast finish: cite labelled output times before and after crossing, identify finish line and visible leader. If uncertain report missing requirement.",
                    Coverage,
                    sheets,
                    capability="observe",
                )
                write_json(
                    folder / "finish_review.json", dict(**finish.model_dump(), sha256=art["sha256"])
                )
        if args.stage == "check" and verdict.status != "pass":
            adjudicate(model, preview, timeline, folder, art, store)

        return
    bad = engine.current(run, 2)
    finding = read(root / "v2/review.json")
    if finding["sha256"] != file_hash(root / "v2/preview_v002.mp4"):
        raise ValueError("Review belongs to another rendered video")
    if finding["status"] != "repair":
        raise ValueError("Reviewer has not established a cut defect")
    clip = next(c for c in bad.clips if c.clip_id == finding["clip_id"])
    center = float((clip.span.out_pts - asset.start_pts) * asset.time_base.value)
    folder = root / "repair_source"
    folder.mkdir(exist_ok=True)
    event = checked_exchange(
        model, asset, folder, [center - 0.6 + i * 0.2 for i in range(42)], "local_reinspection"
    )
    write_json(folder / "event.json", event)
    end = span_seconds(asset, 0, event.secured + 1.6).out_pts
    patch = TimelinePatch(
        base_version=2,
        operation_id="review-trim",
        operations=[dict(kind="trim", clip_id=clip.clip_id, in_pts=clip.span.in_pts, out_pts=end)],
    )
    write_json(folder / "patch.json", patch)
    save_render(engine, store, run, patch, root)


def adjudicate(model, preview, timeline, folder, artifact, store):
    """Recheck an ambiguous cut with a longer visual sequence at native preview size."""
    clip = next(c for c in timeline.clips if c.clip_id == "handoff")
    frames = [
        clip.output_start_frame + round((clip.duration_frames - 1) * f)
        for f in (0.12, 0.4, 0.56, 0.65, 0.72, 0.79, 0.9, 1)
    ]
    evidence = read_frames(preview, [f / 30 for f in frames], folder / "second_review_frames", 1280)
    mapped = [source_at_frame(timeline, store, f) for f in frames]
    source = store.asset(clip.span.asset_id)
    originals = read_frames(
        source, [m["source_seconds"] for m in mapped], folder / "aligned_originals", 960
    )
    sheet(source, originals, folder / "aligned_originals.jpg", 520, 2)
    sheet(preview, evidence, folder / "exchange_sequence.jpg", 520, 2)
    stamps = [round(f / 30, 3) for f in frames]
    result = model.ask(
        "review_exchange_sequence",
        "Review this actual rendered shot as a motion sequence. Frames are in order at output seconds "
        + str(stamps)
        + ". Identify names by bib. Track each runner from the start. Follow the green baton and the forearm attached to the hand gripping it across successive frames, especially as bodies overlap in projection. Which runner initially holds it, which one finally holds it, and which visible change distinguishes them? Decide pass if the receiver is visibly carrying it as he runs away, repair if the sequence cuts while sender retains possession, uncertain if you cannot tell. Cite observations in earlier and later images.",
        Finding,
        evidence,
        capability="observe",
    )
    write_json(
        folder / "second_review.json",
        dict(**result.model_dump(), sha256=artifact["sha256"], mapped_frames=mapped),
    )
    if result.status != "pass":
        raise ValueError("Second review unresolved: " + result.evidence)


class RelayState(TypedDict):
    completed: list[str]


def run_graph(source, request, backend, output):
    """Sequential stages; model receipts, media and timeline patches support replay."""
    graph = StateGraph(RelayState)
    previous = START
    for stage in ("plan", "draft", "initial-review", "fault", "review", "repair", "check"):

        def node(state, selected=stage):
            execute_stage(
                Namespace(
                    stage=selected, source=source, request=request, output=output, backend=backend
                )
            )
            return {"completed": state["completed"] + [selected]}

        graph.add_node(stage, node)
        graph.add_edge(previous, stage)
        previous = stage
    graph.add_edge(previous, END)
    return graph.compile().invoke({"completed": []})


if __name__ == "__main__":
    main()
