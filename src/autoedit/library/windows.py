"""Topic-independent visual indexing and retrieval for long raw footage."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from ..config import service_endpoint
from ..media.sampling import SAMPLE_VERSION, sample, source_frames
from ..models import PROMPT_VERSION, SYSTEM
from ..schemas import (
    ClipMemory,
    Contract,
    Evidence,
    Observation,
)
from ..util import canonical, digest, file_hash, write_json
from .shots import ShotDetector, shot_windows

BANK_VERSION = "shot-windows-v5"
BANK_EDGE = 480
CAPTION_PROMPT = (
    "Create a reusable factual footage index. One row per source window. Use the short row label shown on the image as window_id. "
    "Compare first and last positions and apparent size. Record subject facing and travel direction separately "
    "from camera movement, shot size and angle when visible. Describe actions, reactions, setting, visible text. "
    "Distinguish title cards, credits, replay, interruptions or uncertainty. "
    "Write one concise English description per row. Required rows: "
)


class WindowNote(Contract):
    window_id: str
    description: str


class PageNotes(Contract):
    windows: list[WindowNote]


def contact_sheet(
    rows, folder, width=320, *, output_frames=False, annotations=None, index_offset=0
):
    """Rows contain (window/shot ID, asset, source frames), not model-generated times."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    frames = [frame for _, _, group in rows for frame in group]
    identity = [
        [name, asset.asset_id, [(f.sha256, f.actual_pts) for f in group]]
        for name, asset, group in rows
    ] + [width, output_frames]
    if index_offset:
        identity.append(index_offset)
    height = width * 9 // 16
    cols = max(len(group) for _, _, group in rows)
    canvas = Image.new("RGB", (cols * width, (height + 22) * len(rows)))
    draw = ImageDraw.Draw(canvas)
    labels = []
    for row, (name, asset, group) in enumerate(rows):
        for index, frame in enumerate(group):
            x, y = index * width, row * (height + 22)
            with Image.open(frame.path) as im:
                canvas.paste(ImageOps.contain(im, (width, height)), (x, y))
            sec = float((frame.actual_pts - asset.start_pts) * asset.time_base.value)
            label = f"#{index_offset + index} | {sec:.3f}s"
            item = dict(
                row=name,
                asset_id=asset.asset_id,
                index=index,
                source_index=index_offset + index,
                seconds=sec,
                **frame.model_dump(),
            )
            if output_frames:
                label = f"frame {round(sec * asset.fps.value)} | {sec:.3f}s"
            if annotations is not None:
                extra = annotations[name, frame.actual_pts]
                item.update(extra)
                label = extra["label"]
                identity.append(extra)
            draw.text((x + 4, y + height + 3), f"{name} | {label}", fill="white")
            labels.append(item)
    path = folder / (digest(identity)[:20] + ".jpg")
    canvas.save(path, quality=88)
    write_json(path.with_suffix(".json"), labels)
    return Evidence(
        path=str(path),
        sha256=file_hash(path),
        actual_pts=frames[0].actual_pts,
        requested_pts=frames[0].requested_pts,
    )


def _caption_page(model, rows, folder):
    # Window IDs in the bank are stable. Short labels on the grid are page-local.
    labels = [str(i) for i in range(1, len(rows) + 1)]
    grid = contact_sheet(
        [(label, asset, frames) for label, (_, asset, frames) in zip(labels, rows, strict=True)],
        folder,
    )

    def valid_rows(answer):
        ids = [note.window_id for note in answer.windows]
        if any(not note.description.strip() for note in answer.windows):
            raise ValueError("Every source row needs a nonempty description")
        if len(ids) != len(labels) or set(ids) != set(labels):
            raise ValueError(f"Return exactly one description for each row: {labels}")

    notes = model.ask(
        "caption",
        CAPTION_PROMPT + canonical(labels),
        PageNotes,
        [grid],
        capability="library",
        validate=valid_rows,
    )
    descriptions = {n.window_id: n.description for n in notes.windows}
    return [descriptions[label] for label in labels]


def _bank_profile(provider, cfg, detector, max_seconds):
    service = cfg.get("caption_service_id")
    endpoint = service_endpoint(provider["base_url"], service, "caption_service_id")
    return digest(
        [
            BANK_VERSION,
            BANK_EDGE,
            SAMPLE_VERSION,
            detector.identity,
            max_seconds,
            provider.get("name"),
            endpoint,
            service,
            provider["model"],
            provider["protocol"],
            provider.get("max_tokens"),
            provider.get("extras", {}),
            SYSTEM,
            PROMPT_VERSION,
            CAPTION_PROMPT,
            PageNotes.model_json_schema(),
        ]
    )


def _page_key(profile, asset, region, rows):
    # The model sees a whole page jointly. Include row order, scope and actual image content.
    return digest(
        [
            profile,
            asset.sha256,
            region.model_dump(),
            [
                [window.model_dump(), [(f.requested_pts, f.actual_pts, f.sha256) for f in frames]]
                for window, _, frames in rows
            ],
        ]
    )


def _read_page(store, key, rows, model_name):
    try:
        cached = {m.memory_id: m for m in store.memories(key)}
    except ValueError:
        return []
    if len(cached) != len(rows):
        return []
    page = []
    for window, _, frames in rows:
        memory = cached.get("w" + digest(window)[:10])
        if (
            not memory
            or memory.span != window
            or memory.evidence != frames
            or memory.model != model_name
            or memory.prompt_version != BANK_VERSION
            or not memory.observation.description.strip()
        ):
            return []
        page.append(memory)
    return page


def build_bank(config, store, model, assets, spans, directory):
    cfg = config.data["understanding"]
    if cfg.get("asr", {}).get("enabled"):
        raise NotImplementedError("Speech recognition has not been implemented")
    detector = ShotDetector(cfg, config.root)
    max_seconds = cfg.get("max_window_seconds", 16)
    provider = config.backend("library", "library")
    profile = _bank_profile(provider, cfg, detector, max_seconds)
    root = config.path_for("run_root")
    frames_dir = source_frames(config, directory / "frames")
    segmentation, memories, pages = [], [], []
    frame_stats = {"reused": 0, "extracted": 0}
    reused = 0
    for asset, region in zip(assets, spans, strict=True):
        cuts, windows = shot_windows(
            asset, region, detector.source_cuts(asset, root / "shot_cache"), max_seconds
        )
        segmentation.append(
            {
                "source_span": region.model_dump(),
                "cut_pts": cuts,
                "windows": [w.model_dump() for w in windows],
            }
        )
        for start in range(0, len(windows), 5):
            rows = [
                (
                    window,
                    asset,
                    sample(
                        asset, window, frames_dir, count=4, long_edge=BANK_EDGE, stats=frame_stats
                    ),
                )
                for window in windows[start : start + 5]
            ]
            key = _page_key(profile, asset, region, rows)
            page = _read_page(store, key, rows, provider["model"])
            if page:
                reused += 1
            else:
                descriptions = _caption_page(model, rows, directory / "pages")
                page = [
                    ClipMemory(
                        memory_id="w" + digest(window)[:10],
                        span=window,
                        evidence=frames,
                        model=provider["model"],
                        prompt_version=BANK_VERSION,
                        observation=Observation(
                            description=text, visible_events=[], uncertainties=[]
                        ),
                    )
                    for (window, _, frames), text in zip(rows, descriptions, strict=True)
                ]
                store.put_page(key, page)
            pages.append(key)
            memories.extend(page)
    manifest = {
        "detector": detector.name,
        "detector_identity": detector.identity,
        "max_window_seconds": max_seconds,
        "assets": segmentation,
    }
    write_json(directory / "segmentation.json", manifest)
    library = digest([profile, pages])
    store.link_pages(library, pages)
    write_json(
        directory / "asset_summaries.json",
        {
            "library": library,
            "windows": [m.model_dump() for m in memories],
            "caption_pages": {"total": len(pages), "reused": reused, "new": len(pages) - reused},
            "source_frames": frame_stats,
        },
    )
    return library
