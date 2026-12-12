import json

import pytest

from autoedit.media import ingest
from autoedit.media.freezes import executed_freeze_cuts, freeze_keep_clips, requires_freeze_removal
from autoedit.schemas import Asset, Clip, EditingBrief, SourceSpan
from autoedit.store import Store
from autoedit.util import command


@pytest.mark.parametrize(
    ("prompt", "matches"),
    [
        ("Remove sustained duplicated frames. Keep the original sound and order.", True),
        ("Find the frozen stretches and cut them out cleanly.", True),
        ("保留原声，删除画面中卡住的片段。", True),
        ("不要删除重复帧。", False),
        ("Report the frozen stretches and their timestamps.", False),
        ("Add a freeze-frame, then cut to the next shot.", False),
        ("Cut to a close-up of the frozen frame.", False),
        ("Remove the opening credits before the frozen stretch.", False),
        ("Remove repeated frames and add subtitles.", False),
        ("Keep the intentional freeze frames. Remove frozen stretches elsewhere.", False),
    ],
)
def test_only_explicit_freeze_removal_is_routed(prompt, matches):
    assert requires_freeze_removal(EditingBrief(theme=prompt)) is matches


def test_executed_gaps_use_absolute_source_frames_with_scoped_nonzero_pts():
    asset = Asset(
        asset_id="src",
        sha256="hash",
        path="",
        time_base={"num": 1, "den": 30000},
        fps={"num": 30000, "den": 1001},
        start_pts=700,
        end_pts=700 + 20 * 1001,
        frame_count=20,
        width=160,
        height=90,
        has_audio=False,
        cfr_verified=True,
        probe_path="",
    )

    def interval(start, end):
        return SourceSpan(
            asset_id=asset.asset_id, in_pts=700 + start * 1001, out_pts=700 + end * 1001
        )

    scoped = interval(2, 12)
    clips = [
        Clip(clip_id=str(start), span=interval(start, end))
        for start, end in [(3, 5), (5, 6), (8, 10)]
    ]
    cuts = executed_freeze_cuts(asset, scoped, clips)
    assert cuts["glitches"] == [
        {"type": "duplicated", "start_frame": a, "end_frame": b}
        for a, b in [(2, 3), (6, 8), (10, 12)]
    ]
    assert executed_freeze_cuts(asset, scoped, [Clip(clip_id="all", span=scoped)]) == {
        "glitches": []
    }
    for invalid in [
        clips[::-1],
        [clips[0], clips[0]],
        [Clip(clip_id="outside", span=interval(3, 15))],
    ]:
        with pytest.raises(ValueError, match="ordered, nonoverlapping"):
            executed_freeze_cuts(asset, scoped, invalid)
    with pytest.raises(ValueError, match="registered asset"):
        bad = interval(3, 5).model_copy(update={"asset_id": "other"})
        executed_freeze_cuts(asset, scoped, [Clip(clip_id="wrong-source", span=bad)])


def test_local_hold_keeps_anchor_and_exports_measured_deletion(tmp_path):
    source = tmp_path / "moving-then-hold.mp4"
    command(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x90:rate=25:duration=1",
            "-vf",
            "tpad=stop_mode=clone:stop_duration=0.8",
            "-c:v",
            "libx264",
            source,
        ]
    )
    store = Store(tmp_path / "project.db")
    try:
        asset = ingest(source, tmp_path / "assets", store)
    finally:
        store.close()
    full = SourceSpan(asset_id=asset.asset_id, in_pts=asset.start_pts, out_pts=asset.end_pts)
    clips = freeze_keep_clips(asset, full, tmp_path / "detection")
    assert all(clip.edge_fade_ms == 0 for clip in clips)
    cut = executed_freeze_cuts(asset, full, clips)
    assert cut == {"glitches": [{"type": "duplicated", "start_frame": 25, "end_frame": 45}]}
    detection = json.loads((tmp_path / "detection/freeze_ranges.json").read_text())
    assert detection["removed"] == [[25, 45]]
