"""Reuse validated findings, never an export decision or evidence paths."""

import json
import sqlite3
from contextlib import closing, nullcontext

from ..config import service_endpoint
from ..models import PROMPT_VERSION, SYSTEM, structured_prompt
from ..protocols import build_request
from ..util import canonical, digest, file_hash

REVIEW_POLICY = "visual-review-v1"


def _database(model, settings):
    # An independent experiment can share reviews without sharing projects or budgets.
    if "database" not in settings:
        return nullcontext(model.store.db)
    name = settings["database"]
    if not isinstance(name, str) or not name.strip():
        raise ValueError("review_cache.database must be a nonempty path")
    path = (model.config.root / name).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return closing(sqlite3.connect(path, timeout=30, isolation_level=None))


def _read(db, key, schema, validate):
    row = db.execute("SELECT body FROM review_cache WHERE key=?", (key,)).fetchone()
    if not row:
        return None
    try:
        record = json.loads(row[0])
        body = record["result"]
        if record["checksum"] != digest([key, body]):
            raise ValueError("Invalid cached review")
        result = schema.model_validate(body)
        validate(result)
        return result
    except (TypeError, KeyError, ValueError):
        # Do not delete another worker's replacement for a corrupt record.
        db.execute("DELETE FROM review_cache WHERE key=? AND body=?", (key, row[0]))
        return None


def reviewed_once(model, preview, prompt, schema, evidence, validate, evaluate, receipt):
    settings = model.config.data.get("review_cache", {})
    if not isinstance(settings, dict) or type(settings.get("enabled", True)) is not bool:
        raise ValueError("review_cache must be a mapping with a boolean enabled flag")
    if any(file_hash(frame.path) != frame.sha256 for frame in evidence):
        raise ValueError("Review evidence changed after sampling")
    if not settings.get("enabled", True):
        receipt.update(status="disabled")
        return evaluate()

    backend = model.config.backend("observe", "reviewer")
    provider = model.config.data["models"][backend["name"]]
    service = settings.get("service_id")
    endpoint = service_endpoint(backend["base_url"], service, "review_cache.service_id")
    # Hash exactly what the model sees, including frame bytes, their labels and order.
    # No credentials, run IDs or absolute evidence paths are stored in the cache.
    route, payload = build_request(
        backend, SYSTEM, structured_prompt(prompt, schema), schema, evidence, backend["max_tokens"]
    )
    key = digest(
        [
            REVIEW_POLICY,
            PROMPT_VERSION,
            preview,
            backend["name"],
            endpoint,
            service,
            backend["protocol"],
            route,
            payload,
            provider.get("weights_id"),
            provider.get("retry_output_tokens"),
        ]
    )
    receipt.update(key=key, policy=REVIEW_POLICY)
    with _database(model, settings) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS review_cache(key TEXT PRIMARY KEY, body TEXT NOT NULL)"
        )
        result = _read(db, key, schema, validate)
        if result is not None:
            receipt.update(status="hit")
            return result

        # No database write lock during inference. On concurrent misses, the first
        # validated decision wins and all callers use it, including blocking findings.
        result = evaluate()
        validate(result)
        body = result.model_dump(mode="json")
        entry = canonical({"result": body, "checksum": digest([key, body])})
        if db.execute("INSERT OR IGNORE INTO review_cache VALUES (?,?)", (key, entry)).rowcount:
            receipt.update(status="miss")
            return result
        result = _read(db, key, schema, validate)
        if result is None:
            raise ValueError("Conflicting review record failed validation")
        receipt.update(status="concurrent")
        return result
