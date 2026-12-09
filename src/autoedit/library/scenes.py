import math
from pathlib import Path

from scenedetect import SceneManager, open_video
from scenedetect.detectors import AdaptiveDetector

from ..media import make_proxy, sample
from ..models import PROMPT_VERSION
from ..project import span_seconds
from ..schemas import ClipMemory, Observation
from ..util import canonical, digest, write_json


def build_library(config, store, model, run_id, assets, spans, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if config.data["understanding"]["asr"]["enabled"]:
        raise NotImplementedError(
            "ASR integration is not implemented; speech-centric tasks cannot proceed"
        )
    cfg = config.data["understanding"]
    provider = config.backend("library", "library")
    library = digest(
        [
            [a.sha256 for a in assets],
            [s.model_dump() for s in spans],
            cfg,
            provider["name"],
            provider["model"],
            provider["base_url"],
            PROMPT_VERSION,
        ]
    )[:24]
    existing = {m.memory_id: m for m in store.memories(library)}
    segmentation = []
    memories = []
    for asset, span in zip(assets, spans):
        proxy = make_proxy(asset, span, directory / "proxies")
        video = open_video(proxy["path"])
        manager = SceneManager()
        manager.add_detector(AdaptiveDetector())
        manager.detect_scenes(video=video, show_progress=False)
        scenes = manager.get_scene_list(start_in_scene=True)
        duration = float((span.out_pts - span.in_pts) * asset.time_base.value)
        ranges = [(float(a.get_seconds()), float(b.get_seconds())) for a, b in scenes] or [
            (0, duration)
        ]
        source_origin = float((span.in_pts - asset.start_pts) * asset.time_base.value)
        segmentation.append(
            {
                "asset_id": asset.asset_id,
                "proxy": proxy,
                "visual_cuts_seconds": ranges,
                "note": "AdaptiveDetector boundaries on 15fps proxy; not precise semantic action boundaries",
            }
        )
        windows = []
        for left, right in ranges:
            left = max(0, left)
            right = min(duration, right)
            cursor = left
            while right - cursor > 1 / float(asset.fps.value):
                end = min(cursor + cfg["coarse_window_seconds"], right)
                windows.append(span_seconds(asset, source_origin + cursor, source_origin + end))
                if end >= right - 0.001:
                    break
                cursor += cfg["coarse_stride_seconds"]
        for window in windows:
            mid = "m_" + digest([asset.sha256, window.model_dump(), PROMPT_VERSION])[:20]
            if mid in existing:
                memories.append(existing[mid])
                continue
            store.check_time(run_id, config.budgets)
            seconds = float((window.out_pts - window.in_pts) * asset.time_base.value)
            evidence = sample(
                asset,
                window,
                directory / "evidence",
                count=min(8, max(1, math.ceil(seconds * cfg["coarse_fps"]))),
                long_edge=cfg["image_long_edge"],
            )
            observation = model.ask(
                "caption",
                "Describe only visible characters, actions, setting and changes in these ordered frames. "
                "Record uncertain posture/contact/action boundaries in uncertainties. Do not recommend story uses. "
                f"Source time_base={asset.time_base.num}/{asset.time_base.den}; requested span={canonical(window)}.",
                Observation,
                evidence,
                capability="library",
            )
            memory = ClipMemory(
                memory_id=mid,
                span=window,
                observation=observation,
                evidence=evidence,
                model=config.backend("library", "library")["model"],
                prompt_version=PROMPT_VERSION,
            )
            store.put_memory(library, memory)
            memories.append(memory)
    write_json(directory / "segmentation.json", segmentation)
    (directory / "clip_memory.jsonl").write_text("".join(canonical(m) + "\n" for m in memories))
    overview = [
        {
            "memory_id": m.memory_id,
            "span": m.span.model_dump(),
            "description": m.observation.description,
            "uncertainties": m.observation.uncertainties,
        }
        for m in memories
    ]
    write_json(
        directory / "asset_summaries.json",
        {
            "library_version": library,
            "windows": overview,
            "summary_method": "window observations with provenance; no transcript/audio supplied",
        },
    )
    return library
