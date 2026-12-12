import pytest

from autoedit.project import ProjectService
from autoedit.schemas import Asset, EditingBrief, OutputSpec, Rational, TimelinePatch
from autoedit.store import Store


@pytest.fixture
def setup(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    store.register(
        Asset(
            asset_id="a",
            sha256="h",
            path="/unused",
            time_base=Rational(num=1, den=60000),
            fps=Rational(num=60, den=1),
            start_pts=5000,
            end_pts=605000,
            frame_count=600,
            width=1920,
            height=1080,
            has_audio=True,
            cfr_verified=True,
            probe_path="unused",
        )
    )
    svc = ProjectService(store)
    svc.create(
        "p",
        EditingBrief(theme="test", target_seconds=3, min_seconds=0.01, max_seconds=10),
        OutputSpec(),
    )
    yield store, svc
    store.close()


def insert(operation="first", end=65000):
    return TimelinePatch(
        base_version=0,
        operation_id=operation,
        operations=[
            {
                "kind": "insert",
                "index": 0,
                "clip": {
                    "clip_id": "one",
                    "span": {"asset_id": "a", "in_pts": 5000, "out_pts": end},
                },
            },
            {
                "kind": "insert",
                "index": 1,
                "clip": {
                    "clip_id": "two",
                    "span": {"asset_id": "a", "in_pts": 125000, "out_pts": 245000},
                },
            },
        ],
    )


def test_mapping_quantization_idempotence_and_conflict(setup):
    store, svc = setup
    first = svc.commit("p", insert(end=66000))
    assert first.total_frames == 91 and first.clips[1].output_start_frame == 31
    assert abs(first.clips[0].quantization_error_seconds - 1 / 60) < 1e-8
    assert svc.commit("p", insert(end=66000)) == first
    with pytest.raises(ValueError, match="reused"):
        svc.commit("p", insert())
    with pytest.raises(ValueError, match="Stale"):
        svc.commit("p", insert(operation="other"))


@pytest.mark.parametrize("start,end", [(4000, 65000), (5000, 606000), (5000, 5001), (65000, 5000)])
def test_invalid_intervals_are_atomic(setup, start, end):
    store, svc = setup
    data = insert().model_dump()
    data["operations"][0]["clip"]["span"].update(in_pts=start, out_pts=end)
    with pytest.raises(ValueError):
        svc.commit("p", TimelinePatch.model_validate(data))
    assert svc.current("p").version == 0
    assert store.db.execute("SELECT count(*) FROM operations").fetchone()[0] == 0


def test_trim_only_changes_target_and_locks_and_rollback(setup):
    store, svc = setup
    first = svc.commit("p", insert())
    second = svc.commit(
        "p",
        TimelinePatch(
            base_version=1,
            operation_id="trim",
            operations=[{"kind": "trim", "clip_id": "one", "in_pts": 5000, "out_pts": 35000}],
        ),
    )
    assert second.clips[1].span == first.clips[1].span
    assert second.clips[1].output_start_frame == 15
    restored = svc.commit("p", svc.rollback_patch("p", 1, "restore"))
    assert restored.version == 3 and restored.clips == first.clips
    assert svc.commit("p", svc.rollback_patch("p", 1, "restore")) == restored
    svc.commit(
        "p",
        TimelinePatch(
            base_version=3,
            operation_id="lock",
            operations=[{"kind": "lock", "clip_id": "one", "locked": True}],
        ),
    )
    with pytest.raises(ValueError, match="Locked"):
        svc.commit(
            "p",
            TimelinePatch(
                base_version=4,
                operation_id="bad",
                operations=[{"kind": "remove", "clip_id": "one"}],
            ),
        )
    assert svc.current("p").version == 4


def test_database_reopen_deduplicates_committed_patch(tmp_path):
    store = Store(tmp_path / "state.sqlite")
    store.start_run("run")
    store.close()
    store = Store(tmp_path / "state.sqlite")
    assert store.stats("run")["model_calls"] == 0
    store.close()


def test_extended_brief_keeps_default_duration_and_validates_the_range():
    default = EditingBrief(theme="short cut")
    assert (default.target_seconds, default.max_seconds) == (60, 90)
    extended = EditingBrief(
        theme="extended cut", min_seconds=150, target_seconds=205, max_seconds=280
    )
    assert extended.target_seconds == 205
    with pytest.raises(ValueError, match="min <= target <= max"):
        EditingBrief(theme="invalid", min_seconds=150, target_seconds=300, max_seconds=280)


def test_relay_lookup_and_render_queue(setup):
    from autoedit.project import source_at_frame

    store, svc = setup
    tl = svc.commit("p", insert())
    assert source_at_frame(tl, store, 29)["clip_id"] == "one"
    assert source_at_frame(tl, store, 30)["source_pts"] == 125000
    with pytest.raises(ValueError):
        source_at_frame(tl, store, tl.total_frames)
    svc.commit("p", insert())
    assert (
        store.db.execute(
            "select count(*) from render_queue where project='p' and state='pending'"
        ).fetchone()[0]
        == 1
    )


@pytest.mark.parametrize(
    ("policy", "expected"), [("fixed", (1280, 720)), ("match_selected_sources", (1920, 1080))]
)
def test_output_canvas_depends_on_selected_clips_and_declared_policy(setup, policy, expected):
    store, svc = setup
    alternative = store.asset("a").model_copy(
        update={"asset_id": "unused", "sha256": "other", "width": 1200, "height": 720}
    )
    store.register(alternative)
    svc.create(
        policy,
        EditingBrief(theme="Select clips", min_seconds=1, target_seconds=3, max_seconds=6),
        OutputSpec(canvas_policy=policy),
    )
    tl = svc.commit(policy, insert())
    assert (tl.output.width, tl.output.height) == expected
    patch = TimelinePatch(
        base_version=1,
        operation_id="mixed",
        operations=[
            {
                "kind": "replace",
                "clip_id": "one",
                "span": {"asset_id": "unused", "in_pts": 5000, "out_pts": 65000},
            }
        ],
    )
    mixed = svc.commit(policy, patch)
    assert (mixed.output.width, mixed.output.height) == (1280, 720)
