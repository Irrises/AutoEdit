"""Topic-independent visual indexing and retrieval for long raw footage."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from ..media import sample
from ..schemas import (
    ClipMemory,
    Contract,
    Evidence,
    Observation,
)
from ..util import canonical, digest, file_hash, write_json
from .shots import ShotDetector, shot_windows

BANK_VERSION = "shot-windows-v3"


class WindowNote(Contract):
    window_id: str
    description: str


class PageNotes(Contract):
    windows: list[WindowNote]


def contact_sheet(rows, folder, width=320):
    """Rows contain (window/shot ID, asset, source frames), not model-generated times."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    frames = [frame for _, _, group in rows for frame in group]
    key = digest(
        [[name, asset.asset_id, [f.sha256 for f in group]] for name, asset, group in rows] + [width]
    )
    path = folder / (key[:20] + ".jpg")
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
            draw.text((x + 4, y + height + 3), f"{name} | #{index} | {sec:.3f}s", fill="white")
            labels.append(dict(row=name, index=index, seconds=sec, **frame.model_dump()))
    canvas.save(path, quality=88)
    write_json(path.with_suffix(".json"), labels)
    return Evidence(
        path=str(path),
        sha256=file_hash(path),
        actual_pts=frames[0].actual_pts,
        requested_pts=frames[0].requested_pts,
    )


def build_bank(config, store, model, assets, spans, directory):
    cfg = config.data["understanding"]
    if cfg.get("asr", {}).get("enabled"):
        raise NotImplementedError("Speech recognition has not been implemented")
    detector = ShotDetector(cfg, config.root)
    max_seconds = cfg.get("max_window_seconds", 16)
    cache_dir = config.path_for("run_root") / "shot_cache"
    partitions = []
    segmentation = []
    for asset, region in zip(assets, spans, strict=True):
        cuts, windows = shot_windows(
            asset, region, detector.source_cuts(asset, cache_dir), max_seconds
        )
        partitions.append(windows)
        segmentation.append(
            {
                "source_span": region.model_dump(),
                "cut_pts": cuts,
                "windows": [w.model_dump() for w in windows],
            }
        )
    manifest = {
        "detector": detector.name,
        "detector_identity": detector.identity,
        "max_window_seconds": max_seconds,
        "assets": segmentation,
    }
    write_json(directory / "segmentation.json", manifest)
    provider = config.backend("library", "library")
    library = digest(
        [
            BANK_VERSION,
            provider["model"],
            provider["base_url"],
            provider["protocol"],
            [a.sha256 for a in assets],
            manifest,
        ]
    )
    existing = {m.memory_id: m for m in store.memories(library)}
    root = config.path_for("run_root") / "visual_bank" / library
    memories = []
    for asset, windows in zip(assets, partitions, strict=True):
        for page in range(0, len(windows), 5):
            pending = {}
            for window in windows[page : page + 5]:
                mid = "w" + digest(window)[:10]
                if mid in existing:
                    memories.append(existing[mid])
                else:
                    pending[mid] = window
            if not pending:
                continue
            rows = [
                (mid, asset, sample(asset, window, root / "frames", count=4, long_edge=480))
                for mid, window in pending.items()
            ]
            grid = contact_sheet(rows, root / "pages")
            notes = model.ask(
                "caption",
                "Create a reusable factual footage index. One row per source window. Copy the window ID exactly. "
                "Compare first and last positions and apparent size. Record subject facing and travel direction separately "
                "from camera movement, shot size and angle when visible. Describe actions, reactions, setting, visible text. "
                "Distinguish title cards, credits, replay, interruptions or uncertainty. "
                "Write one concise English description per row. Required rows: "
                + canonical(list(pending)),
                PageNotes,
                [grid],
                capability="library",
            )
            descriptions = {n.window_id: n.description for n in notes.windows}
            if set(descriptions) != set(pending):
                raise ValueError("Library response did not describe the supplied source rows")
            for mid, _, frames in rows:
                memory = ClipMemory(
                    memory_id=mid,
                    span=pending[mid],
                    evidence=frames,
                    model=provider["model"],
                    prompt_version=BANK_VERSION,
                    observation=Observation(
                        description=descriptions[mid], visible_events=[], uncertainties=[]
                    ),
                )
                store.put_memory(library, memory)
                memories.append(memory)
    write_json(
        directory / "asset_summaries.json",
        {"library": library, "windows": [m.model_dump() for m in memories]},
    )
    return library
