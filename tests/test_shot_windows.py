from types import SimpleNamespace

import numpy as np
import pytest

from autoedit.library import shots
from autoedit.media import ingest
from autoedit.schemas import Asset, Rational, SourceSpan
from autoedit.store import Store
from autoedit.util import command


def test_scoped_windows_use_native_pts_and_keep_single_frame_shots():
    # 29.97 fps, a nonzero first PTS, and a requested interval covering frames [3, 38).
    asset = Asset(
        asset_id="a",
        sha256="abc",
        path="",
        time_base=Rational(num=1, den=30000),
        fps=Rational(num=30000, den=1001),
        start_pts=700,
        end_pts=700 + 50 * 1001,
        frame_count=50,
        width=32,
        height=32,
        has_audio=False,
        cfr_verified=True,
        probe_path="",
    )

    def pts(frame):
        return 700 + frame * 1001

    region = SourceSpan(asset_id="a", in_pts=pts(3), out_pts=pts(38))
    cuts, windows = shots.shot_windows(asset, region, [1, 3, 4, 38, 46], 1)
    assert cuts == [pts(4)]
    assert [(w.in_pts, w.out_pts) for w in windows] == [
        (pts(3), pts(4)),
        (pts(4), pts(34)),
        (pts(34), pts(38)),
    ]
    with pytest.raises(ValueError, match="max_window_seconds"):
        shots.shot_windows(asset, region, [], 0)


def test_known_cut_fixed_window_ablation_and_cache(tmp_path, monkeypatch):
    video = tmp_path / "cut.mp4"
    command(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=black:s=160x90:r=30:d=1[one];color=white:s=160x90:r=30:d=1[two];"
            "[one][two]concat=n=2:v=1:a=0",
            "-c:v",
            "libx264",
            video,
        ]
    )
    store = Store(tmp_path / "projects.sqlite")
    try:
        asset = ingest(video, tmp_path / "probe", store)
    finally:
        store.close()
    region = SourceSpan(asset_id=asset.asset_id, in_pts=asset.start_pts, out_pts=asset.end_pts)
    cache_dir = tmp_path / "cache"
    detector = shots.ShotDetector({"detector": "adaptive"}, tmp_path)
    cuts = detector.source_cuts(asset, cache_dir)
    assert cuts == [30]
    mid = asset.start_pts + (asset.end_pts - asset.start_pts) // 2
    _, windows = shots.shot_windows(asset, region, cuts, 16)
    assert [(w.in_pts, w.out_pts) for w in windows] == [(region.in_pts, mid), (mid, region.out_pts)]
    marker = next(cache_dir.glob("*.json"))
    for broken in ("{", "[30, 30]", "[55, 3]", "[true]", "[1000]"):
        marker.write_text(broken)
        assert detector.source_cuts(asset, cache_dir) == cuts
    monkeypatch.setattr(shots, "adaptive_cuts", lambda _: pytest.fail("unexpected second decode"))
    assert detector.source_cuts(asset, cache_dir) == cuts
    fixed = shots.ShotDetector({"detector": "none"}, tmp_path)
    assert shots.shot_windows(asset, region, fixed.source_cuts(asset, cache_dir), 16) == (
        [],
        [region],
    )
    with pytest.raises(ValueError, match="Unknown shot detector"):
        shots.ShotDetector({"detector": "typo"}, tmp_path)


def test_transnet_adapter_preserves_transition_frames_and_keys_weights(tmp_path):
    cfg = {"detector": "transnetv2", "transnetv2_weights": "weights"}
    with pytest.raises(ValueError, match="SavedModel"):
        shots.ShotDetector(cfg, tmp_path)
    weights = tmp_path / "weights" / "saved_model.pb"
    weights.parent.mkdir()
    weights.write_bytes(b"fixture")
    detector = shots.ShotDetector(cfg, tmp_path)
    asset = SimpleNamespace(frame_count=9, path="fixture.mp4", sha256="abc")
    scores = np.zeros(9)
    detector.neural_model = SimpleNamespace(
        predict_video=lambda path: (None, scores, None),
        predictions_to_scenes=lambda scores, threshold: np.array([[0, 2], [5, 8]]),
    )
    assert detector.source_cuts(asset, tmp_path / "cache") == [5]
    weights.write_bytes(b"replacement")
    other = shots.ShotDetector(cfg, tmp_path)
    assert other.identity != detector.identity
    other.neural_model = SimpleNamespace(predict_video=lambda path: (None, scores[:-1], None))
    with pytest.raises(ValueError, match="frame grid"):
        other.source_cuts(asset, tmp_path / "cache")
