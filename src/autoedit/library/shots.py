"""Detect source cuts once and partition a requested CFR interval on its frame grid."""

import json
from functools import cached_property
from importlib.metadata import version
from itertools import pairwise
from math import isfinite

import numpy as np
from scenedetect import SceneManager, open_video
from scenedetect.detectors import AdaptiveDetector

from ..project import validate_span
from ..schemas import SourceSpan
from ..util import digest, file_hash, write_json


def adaptive_cuts(asset):
    video = open_video(asset.path, backend="opencv")
    manager = SceneManager()
    manager.add_detector(AdaptiveDetector())
    frames_read = manager.detect_scenes(video=video, show_progress=False)
    if frames_read != asset.frame_count:
        raise ValueError(
            f"Shot detection decoded {frames_read} of {asset.frame_count} source frames"
        )
    scenes = manager.get_scene_list(start_in_scene=True)
    return [start.frame_num for start, _ in scenes[1:]]


class ShotDetector:
    def __init__(self, settings, root):
        self.name = settings.get("detector", "adaptive")
        if self.name == "adaptive":
            self.identity = [self.name, version("scenedetect"), version("opencv-python")]
        elif self.name == "transnetv2":
            weights = settings.get("transnetv2_weights")
            if not weights or not (root / weights / "saved_model.pb").is_file():
                raise ValueError(
                    "Set understanding.transnetv2_weights to a local SavedModel directory"
                )
            self.weights = root / weights
            self.identity = [
                self.name,
                digest(
                    [
                        [p.relative_to(self.weights).as_posix(), file_hash(p)]
                        for p in sorted(self.weights.rglob("*"))
                        if p.is_file()
                    ]
                ),
            ]
        elif self.name == "none":
            self.identity = [self.name]
        else:
            raise ValueError(
                f"Unknown shot detector {self.name!r}. Choose adaptive, transnetv2 or none."
            )

    @cached_property
    def neural_model(self):
        try:
            from transnetv2.transnetv2 import TransNetV2
        except ImportError as exc:
            raise RuntimeError(
                "TransNetV2 needs the upstream transnetv2 package and TensorFlow"
            ) from exc
        return TransNetV2(model_dir=str(self.weights))

    def source_cuts(self, asset, cache_dir):
        if self.name == "none":
            return []
        key = digest(["source-cuts-v1", self.identity, asset.sha256])
        path = cache_dir / f"{key}.json"
        try:
            cuts = json.loads(path.read_bytes())
        except (FileNotFoundError, ValueError):
            cuts = None
        if (
            isinstance(cuts, list)
            and all(type(c) is int and 0 < c < asset.frame_count for c in cuts)
            and all(left < right for left, right in pairwise(cuts))
        ):
            return cuts
        if self.name == "adaptive":
            cuts = adaptive_cuts(asset)
        else:
            _, scores, _ = self.neural_model.predict_video(asset.path)
            if len(scores) != asset.frame_count or not np.isfinite(scores).all():
                raise ValueError("Invalid TransNetV2 scores for the registered source frame grid")
            # Use the next shot's first stable frame for a gradual transition. Every frame is kept.
            scenes = self.neural_model.predictions_to_scenes(scores, threshold=0.5)
            cuts = [int(start) for start, _ in scenes[1:]]
        write_json(path, cuts)
        return cuts


def shot_windows(asset, region, cut_frames, max_seconds):
    validate_span(asset, region)
    if not isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("understanding.max_window_seconds must be positive and finite")
    step = int(1 / asset.fps.value / asset.time_base.value)
    width = max(1, round(max_seconds * asset.fps.value)) * step
    pts = (asset.start_pts + frame * step for frame in cut_frames)
    cuts = [p for p in pts if region.in_pts < p < region.out_pts]
    windows = [
        SourceSpan(asset_id=asset.asset_id, in_pts=p, out_pts=min(p + width, end))
        for start, end in pairwise([region.in_pts, *cuts, region.out_pts])
        for p in range(start, end, width)
    ]
    return cuts, windows
