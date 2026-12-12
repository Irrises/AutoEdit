"""Content-addressed visual judgments and explicit cold-run isolation."""

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import httpx
import pytest

from autoedit.agents import review, review_cache
from autoedit.config import Config
from autoedit.models import ModelClient
from autoedit.schemas import EditingBrief, Evidence, OutputSpec, TimelineVersion
from autoedit.store import Store
from autoedit.util import canonical, digest, file_hash


def finding(at=5):
    return {
        "start_frame": at,
        "end_frame": at,
        "severity": "blocking",
        "category": "content",
        "description": "Unwanted title",
        "suggested_action": "Remove title",
        "explicit_requirement_violated": True,
    }


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = Config()
    config.budgets.max_transient_retries = 0
    calls, stores = [], {}
    answer = {"summary": "reviewed", "findings": [finding()]}

    def reply(self, url, json, headers):
        calls.append(url)
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"choices": [{"message": {"content": canonical(answer)}}]},
        )

    monkeypatch.setattr(httpx.Client, "post", reply)

    def run(
        name="a",
        *,
        preview="preview-1",
        caption="Avoid titles",
        image=b"photo",
        pts=10,
        offset=0,
        project="default",
        declared_hash=None,
    ):
        directory = tmp_path / name
        if project not in stores:
            stores[project] = Store(tmp_path / f"{project}.sqlite")
        store = stores[project]
        store.start_run(name)
        client = ModelClient(config, store, name, directory / "model_calls")
        path = directory / "evidence.jpg"
        path.write_bytes(image)
        frame = Evidence(
            path=str(path),
            actual_pts=pts,
            requested_pts=pts,
            sha256=declared_hash or file_hash(path),
        )
        timeline = TimelineVersion(
            project_id=name,
            version=1 + offset,
            operation_id=f"{name}-{offset}",
            clips=[],
            total_frames=10,
            output=OutputSpec(),
        )
        receipt = {}
        result = review(
            client,
            EditingBrief(theme=caption),
            timeline,
            {"sampled_output_frames": [5]},
            [frame],
            preview_sha256=preview,
            receipt=receipt,
        )
        return result, receipt

    try:
        yield run, config, calls, stores, answer
    finally:
        for store in stores.values():
            store.close()


def test_reuse_is_content_based_and_does_not_spend_budget(workspace, tmp_path):
    run, _, calls, stores, answer = workspace
    first, miss = run()
    answer["findings"] = []
    second, hit = run("b", offset=1)
    assert first == second and second.findings[0].end_frame == 6
    assert miss["status"] == "miss" and hit == {**miss, "status": "hit"}
    assert stores["default"].stats("b")["model_calls"] == 0
    assert not list((tmp_path / "b/model_calls").glob("*.json"))
    assert not run("b", preview="new-bytes")[0].findings
    assert not run("b", caption="Allow titles")[0].findings
    assert not run("b", image=b"different")[0].findings
    assert not run("b", pts=11)[0].findings
    assert not run("b", project="isolated")[0].findings
    with pytest.raises(ValueError, match="evidence changed"):
        run("b", image=b"tampered", declared_hash="invalid")
    assert len(calls) == 6


def test_model_service_and_policy_changes_require_new_review(workspace, monkeypatch):
    run, cfg, calls, _, _ = workspace
    run()
    monkeypatch.setenv("AUTOEDIT_LOCAL_BASE_URL", "http://127.0.0.1:9911/v1")
    assert run()[1]["status"] == "miss"
    cfg.data["review_cache"] = {"database": "shared/reviews.sqlite", "service_id": "relay-v1"}
    assert run()[1]["status"] == "miss"
    monkeypatch.setenv("AUTOEDIT_LOCAL_BASE_URL", "http://127.0.0.1:9912/v1")
    assert run(project="other")[1]["status"] == "hit"
    monkeypatch.setenv("AUTOEDIT_LOCAL_SERVED_MODEL", "model-b")
    assert run()[1]["status"] == "miss"
    monkeypatch.setenv("AUTOEDIT_LOCAL_BASE_URL", "http://127.0.0.1:9912/v2")
    assert run()[1]["status"] == "miss"
    monkeypatch.setattr(review_cache, "REVIEW_POLICY", "different")
    assert run()[1]["status"] == "miss"
    cfg.data["models"]["local"]["max_output_tokens"] += 10
    assert run()[1]["status"] == "miss"
    cfg.data["review_cache"]["service_id"] = "relay-v2"
    assert run()[1]["status"] == "miss"
    cfg.data["models"]["local"]["weights_id"] = "new-weights"
    assert run()[1]["status"] == "miss"
    assert len(calls) == 9


def test_disabled_means_each_invocation_even_in_same_run(workspace):
    run, cfg, calls, _, answer = workspace
    run()
    cfg.data["review_cache"] = {"enabled": False}
    answer["findings"] = []
    assert not run()[0].findings and run()[1] == {"status": "disabled"}
    cfg.data["review_cache"]["enabled"] = True
    assert run()[0].findings and len(calls) == 3


def test_corrupt_or_unobserved_findings_cannot_pass_from_cache(workspace):
    run, _, calls, stores, answer = workspace
    answer["findings"] = [finding(3)]
    with pytest.raises(ValueError, match="output frame"):
        run()
    db = stores["default"].db
    assert db.execute("SELECT count(*) FROM review_cache").fetchone()[0] == 0
    answer["findings"] = []
    _, miss = run()
    assert miss["status"] == "miss"
    db.execute("UPDATE review_cache SET body='truncated'")
    assert run()[1]["status"] == "miss"
    bad = {"summary": "invalid", "findings": [finding(3)]}
    db.execute(
        "UPDATE review_cache SET body=?",
        (canonical({"result": bad, "checksum": digest([miss["key"], bad])}),),
    )
    assert not run()[0].findings
    record = json.loads(db.execute("SELECT body FROM review_cache").fetchone()[0])
    assert record["result"] == answer and len(calls) == 4


def test_two_concurrent_misses_keep_one_valid_judgment(workspace, monkeypatch):
    run, cfg, _, _, _ = workspace
    cfg.data["review_cache"] = {"database": "shared.sqlite"}
    barrier = Barrier(2, timeout=10)

    def simultaneous(self, role, prompt, schema, evidence, capability, validate):
        barrier.wait()
        return schema(summary=self.run_id, findings=[finding()] if self.run_id == "a" else [])

    monkeypatch.setattr(ModelClient, "ask", simultaneous)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda name: run(name, project=name), ("a", "b")))
    assert {r["status"] for _, r in results} == {"miss", "concurrent"}
    assert results[0][0] == results[1][0] == run("c")[0]
