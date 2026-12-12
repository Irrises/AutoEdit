"""Regression tests for page identity, evidence integrity and editor context."""

import json
from importlib import import_module
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from autoedit.agents.editor import choose_editor_frames, editor_sheets
from autoedit.config import Config
from autoedit.library import windows
from autoedit.media import ingest, sampling
from autoedit.media.sampling import EvidenceError
from autoedit.media.selection import select_frames
from autoedit.schemas import Candidate, Evidence, SourceSpan
from autoedit.store import Store
from autoedit.util import command, file_hash, write_json


def candidate(evidence, required, start=0, end=100):
    return Candidate(
        memory_id="w1234567890",
        span=SourceSpan(asset_id="a", in_pts=start, out_pts=end),
        evidence=evidence,
        required_pts=required,
        reason="fixture",
        uncertainties=[],
    )


def test_editor_shows_every_anchor_in_the_same_four_cells():
    frames = [Evidence(path="f", sha256="sha", actual_pts=i, requested_pts=i) for i in range(8)]
    for n in range(1, 4):
        for anchors in combinations(range(8), n):
            shown = [f.actual_pts for f in choose_editor_frames(candidate(frames, anchors))]
            assert set(anchors) <= set(shown)
            assert shown == sorted(set(shown)) and len(shown) == 4
    assert choose_editor_frames(candidate(frames[:1] * 2, [0])) == frames[:1]
    for invalid in ([8], [0, 1, 2, 3, 4]):
        with pytest.raises(EvidenceError):
            choose_editor_frames(candidate(frames, invalid))
    with pytest.raises(EvidenceError, match="outside"):
        choose_editor_frames(candidate(frames, [1], end=7))


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = Config()
    cfg.data["understanding"]["detector"] = "none"
    store = Store(tmp_path / "project.sqlite")
    try:
        yield cfg, store
    finally:
        store.close()


def source(store, root, color):
    path = root / f"{color}.mp4"
    command(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color={color}:size=96x54:rate=12:duration=1",
            "-threads",
            "1",
            "-c:v",
            "libx264",
            str(path),
        ]
    )
    return ingest(path, root / "assets", store)


def test_token_summary_includes_retries_and_marks_unreported_fields(workspace):
    _, store = workspace
    rows = [
        ("a", {"input_tokens": 20, "output_tokens": 3}, "truncated"),
        (
            "a",
            {
                "prompt_tokens": 30,
                "completion_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 12},
            },
            "",
        ),
        (
            "a",
            {"input_tokens": 40, "output_tokens": 8, "input_tokens_details": {"cached_tokens": 0}},
            "",
        ),
        ("a", {}, "timeout"),
        ("a", {"input_tokens": "?", "output_tokens": 1}, ""),
        ("b", {"prompt_tokens": 100, "completion_tokens": 10}, ""),
    ]
    store.db.executemany(
        "INSERT INTO calls (run,usage,error) VALUES (?,?,?)",
        [(run, json.dumps(usage), err) for run, usage, err in rows],
    )
    assert store.token_usage("a") == {
        "requests": 5,
        "metered_requests": 3,
        "cache_reporting_requests": 2,
        "input": 90,
        "output": 16,
        "cached_input": 12,
    }
    assert store.token_usage("b")["cached_input"] is None
    assert store.token_usage("c")["requests"] == 0


def full(asset):
    return SourceSpan(asset_id=asset.asset_id, in_pts=asset.start_pts, out_pts=asset.end_pts)


def test_probe_reuse_checks_content_and_keeps_this_runs_paths(workspace, tmp_path, monkeypatch):
    _, store = workspace
    source_file = Path(source(store, tmp_path, "blue").path)
    cache = tmp_path / "shared"
    original = ingest(source_file, tmp_path / "a", store, cache_dir=cache)
    renamed = source_file.rename(tmp_path / "renamed.mp4")
    module = import_module("autoedit.media.ingest")
    with monkeypatch.context() as m:
        m.setattr(module, "ffprobe", lambda *_: pytest.fail("probe cache miss"))
        warmed = ingest(renamed, tmp_path / "b", store, cache_dir=cache)
    assert warmed.asset_id == original.asset_id and warmed.path == str(renamed)
    assert Path(warmed.probe_path).parent == tmp_path / "b"
    assert str(source_file) not in Path(warmed.probe_path).read_text()
    marker = next(cache.glob("*.json"))
    data = json.loads(marker.read_text())
    data["asset"]["width"] = 1000
    write_json(marker, data)
    assert ingest(renamed, tmp_path / "c", store, cache_dir=cache).width == original.width
    renamed.write_bytes(Path(source(store, tmp_path, "red").path).read_bytes())
    assert ingest(renamed, tmp_path / "d", store, cache_dir=cache).asset_id != original.asset_id


def describe(role, prompt, schema, evidence, capability, validate):
    assert role == "caption" and capability == "library"
    ids = json.loads(prompt.split("Required rows: ")[1])
    answer = schema(windows=[{"window_id": i, "description": "pattern " + i} for i in ids])
    validate(answer)
    return answer


def test_reordered_and_extended_libraries_share_pages_but_isolate_search(
    workspace, tmp_path, monkeypatch
):
    cfg, store = workspace
    a, b, c = (source(store, tmp_path, name) for name in ("red", "blue", "green"))
    model = SimpleNamespace(ask=describe)

    def index(label, assets, new, spans=None):
        location = tmp_path / label
        key = windows.build_bank(
            cfg, store, model, assets, spans or list(map(full, assets)), location
        )
        summary = json.loads((location / "asset_summaries.json").read_text())
        assert summary["caption_pages"] == dict(
            new=new, reused=len(assets) - new, total=len(assets)
        )
        assert [m["span"]["asset_id"] for m in summary["windows"]] == [a.asset_id for a in assets]
        assert {m.span.asset_id for m in store.search(key, "pattern")} == {
            a.asset_id for a in assets
        }
        return key

    original = index("AB", [a, b], 2)
    assert index("same", [a, b], 0) == original
    assert index("BA", [b, a], 0) != original
    index("ABC", [a, b, c], 1)
    index("A", [a], 0)
    assert store.db.execute("SELECT count(*) FROM captions").fetchone()[0] == 3
    assert len(store.memories(original)) == 2

    scoped = full(a).model_copy(update={"out_pts": a.end_pts // 2})
    index("scoped", [a], 1, [scoped])
    monkeypatch.setenv("AUTOEDIT_LOCAL_BASE_URL", "http://localhost:18001/v1")
    index("provider", [a], 1)
    cfg.data["understanding"]["caption_service_id"] = "fixture-relay"
    relay = index("relay", [a], 1)
    monkeypatch.setenv("AUTOEDIT_LOCAL_BASE_URL", "http://localhost:18002/v1")
    assert index("port", [a], 0) == relay
    monkeypatch.setenv("AUTOEDIT_LOCAL_BASE_URL", "http://localhost:18002/other")
    assert index("route", [a], 1) != relay
    monkeypatch.setenv("AUTOEDIT_LOCAL_SERVED_MODEL", "new-model")
    index("model", [a], 1)
    cfg.data["understanding"]["max_window_seconds"] = 2
    index("policy", [a], 1)
    monkeypatch.setattr(windows, "CAPTION_PROMPT", "Changed. Required rows: ")
    index("prompt", [a], 1)
    assert len(store.memories(original)) == 2


def test_page_recovery_after_interruption(workspace, tmp_path):
    cfg, store = workspace
    cfg.data["understanding"]["max_window_seconds"] = 1 / 6
    asset = source(store, tmp_path, "blue")
    calls = []

    def stop_once(*args, **kwargs):
        calls.append(args[1])
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return describe(*args, **kwargs)

    args = (cfg, store, SimpleNamespace(ask=stop_once), [asset], [full(asset)])
    with pytest.raises(RuntimeError, match="interrupted"):
        windows.build_bank(*args, tmp_path / "partial")
    key = windows.build_bank(*args, tmp_path / "resumed")
    assert len(calls) == 3 and calls[1] == calls[2]
    assert len(store.memories(key)) == 6
    assert len(store.search(key, "pattern", limit=10)) == 6
    assert store.db.execute("SELECT count(*) FROM captions").fetchone()[0] == 6


def test_corrupt_page_is_replaced_as_one_unit(workspace, tmp_path):
    cfg, store = workspace
    asset = source(store, tmp_path, "blue")
    args = (cfg, store, SimpleNamespace(ask=describe), [asset], [full(asset)])
    library = windows.build_bank(*args, tmp_path / "index")
    (memory,) = store.memories(library)
    page = store.db.execute(
        "SELECT page FROM library_pages WHERE library=?", (library,)
    ).fetchone()[0]
    store.put_memory(page, memory.model_copy(update={"memory_id": "wrong"}))
    assert len(store.memories(library)) == 2
    assert windows.build_bank(*args, tmp_path / "second") == library
    assert store.memories(library) == store.search(library, "pattern") == [memory]
    assert store.db.execute("SELECT count(*) FROM captions").fetchone()[0] == 1


def test_selections_share_validated_frames_and_keep_their_own_receipts(
    workspace, tmp_path, monkeypatch
):
    cfg, store = workspace
    asset = source(store, tmp_path, "blue")
    cfg.data["retrieval"]["frame_selection"] = {"strategy": "uniform"}
    args = (cfg, store, SimpleNamespace(ask=describe), [asset], [full(asset)])
    key = windows.build_bank(*args, tmp_path / "bank")
    frames = store.memories(key)[0].evidence
    calls = []
    original = sampling.command

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(sampling, "command", counted)

    def run(folder, edge):
        return select_frames(
            cfg, asset, full(asset), tmp_path / folder, folder, count=4, long_edge=edge
        )

    assert run("editor", 480) == frames
    assert not calls
    assert run("large", 800) != frames and len(calls) == 4
    (receipt,) = (tmp_path / "editor").glob("selection_*.json")
    assert json.loads(receipt.read_text())["source_frames"] == {"reused": 4, "extracted": 0}
    assert not list(Path(frames[0].path).parent.glob("selection_*.json"))
    path = Path(frames[0].path)
    write_json(path.with_suffix(".json"), dict(frames[0].model_dump(), actual_pts=asset.end_pts))
    assert run("repeat", 480) == frames and len(calls) == 5
    assert file_hash(path) == frames[0].sha256
    old = path.read_bytes()

    def fail(args, **kwargs):
        Path(args[-1]).write_bytes(b"incomplete")
        raise RuntimeError("interrupted FFmpeg")

    monkeypatch.setattr(sampling, "command", fail)
    path.with_suffix(".json").write_text("broken")
    with pytest.raises(RuntimeError, match="interrupted"):
        run("fail", 480)
    assert path.read_bytes() == old and not list(path.parent.glob(".*.jpg"))


def test_learned_selectors_reuse_the_pool_but_rerank_for_each_query(
    workspace, tmp_path, monkeypatch
):
    cfg, store = workspace
    asset = source(store, tmp_path, "blue")
    requests = []

    def respond(client, url, json):
        requests.append((json["strategy"], json["query"], json["images"]))
        indices = [0, 1] if json["query"] == "opening" else [2, 3]
        return httpx.Response(200, json={"indices": indices}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.Client, "post", respond)
    choices = []
    for i, (strategy, query) in enumerate(
        [("clip_topk", "opening"), ("tspo", "ending"), ("tspo", "opening")]
    ):
        cfg.data["retrieval"]["frame_selection"] = {
            "strategy": strategy,
            "endpoint": "http://localhost/select",
            "candidate_count": 4,
        }
        directory = tmp_path / str(i)
        picked = select_frames(cfg, asset, full(asset), directory, query, count=2, long_edge=800)
        choices.append([frame.actual_pts for frame in picked])
        (marker,) = directory.glob("selection_*.json")
        receipt = json.loads(marker.read_text())
        assert receipt["source_frames"]["extracted"] == (0 if i else 4)
        assert receipt["selected_pts"] == choices[-1]
    assert [r[:2] for r in requests] == [
        ("clip_topk", "opening"),
        ("tspo", "ending"),
        ("tspo", "opening"),
    ]
    assert requests[0][2] == requests[1][2] == requests[2][2]
    assert choices[0] == choices[2] and choices[0] != choices[1]


def test_editor_rebuilds_a_missing_frame_and_preserves_index_and_offset(workspace, tmp_path):
    cfg, store = workspace
    asset = source(store, tmp_path, "green")
    step = (asset.end_pts - asset.start_pts) // asset.frame_count
    span = full(asset).model_copy(update={"in_pts": asset.start_pts + 2 * step})
    evidence = select_frames(cfg, asset, span, tmp_path / "inspect", "green", long_edge=800)
    required = [evidence[i].actual_pts for i in (1, 3, 7)]
    clip = candidate(evidence, required)
    clip.span = span
    path = Path(evidence[3].path)
    path.unlink()

    def sheet():
        return editor_sheets(
            cfg,
            [SimpleNamespace(beat_id="start", candidates=[clip])],
            {asset.asset_id: asset},
            tmp_path / "sheets",
        )[0]

    grid = sheet()
    assert path.exists() and file_hash(path) == evidence[3].sha256
    labels = json.loads(Path(grid.path).with_suffix(".json").read_text())
    assert len(labels) == 4
    assert [i["source_index"] for i in labels if i["required"]] == [1, 3, 7]
    for i in labels:
        assert i["beat_id"] == "start" and i["memory_id"] == clip.memory_id
        assert i["asset_id"] == asset.asset_id
        assert i["offset_seconds"] == pytest.approx(
            (i["actual_pts"] - span.in_pts) * asset.time_base.value
        )
    with Image.open(grid.path) as image:
        assert image.width == 4 * 320
    clip.evidence[1].sha256 = "stale"
    with pytest.raises(EvidenceError, match="changed"):
        sheet()
    path.unlink()
    Path(asset.path).write_bytes(b"changed since ingest")
    with pytest.raises(EvidenceError, match="Source content changed"):
        sampling.restore_frame(asset, evidence[3], path.parent, 800)
    assert not path.exists()
