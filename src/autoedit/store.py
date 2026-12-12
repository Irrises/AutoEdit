"""SQLite authority for assets, timelines, operations, libraries and budgets."""

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

import jieba

from .schemas import Asset, BudgetExceeded, ClipMemory
from .util import canonical


def tokenize(text):
    return " ".join(t.lower() for t in jieba.cut(text) if t.strip() and any(c.isalnum() for c in t))


class Store:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Sequential graph nodes may execute on a LangGraph worker thread.
        # The supported runtime is one process/one active graph per Store.
        self.db = sqlite3.connect(
            str(path), timeout=30, isolation_level=None, check_same_thread=False
        )
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
        PRAGMA journal_mode=WAL;
        PRAGMA foreign_keys=ON;
        CREATE TABLE IF NOT EXISTS assets(id TEXT PRIMARY KEY, body TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS projects(id TEXT PRIMARY KEY, brief TEXT NOT NULL,
          output TEXT NOT NULL, current_version INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS project_assets(project TEXT, id TEXT, body TEXT NOT NULL,
          PRIMARY KEY(project,id), FOREIGN KEY(project) REFERENCES projects(id));
        CREATE TABLE IF NOT EXISTS timelines(project TEXT, version INTEGER, body TEXT NOT NULL,
          PRIMARY KEY(project,version), FOREIGN KEY(project) REFERENCES projects(id));
        CREATE TABLE IF NOT EXISTS operations(project TEXT, id TEXT, digest TEXT, version INTEGER,
          PRIMARY KEY(project,id));
        CREATE TABLE IF NOT EXISTS render_queue(project TEXT, version INTEGER, state TEXT DEFAULT 'pending',
          PRIMARY KEY(project,version));
        CREATE TABLE IF NOT EXISTS rollback_patches(project TEXT,id TEXT,target_version INTEGER,body TEXT,
          PRIMARY KEY(project,id));
        CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, started REAL NOT NULL,
          model_calls INTEGER NOT NULL DEFAULT 0, tool_calls INTEGER NOT NULL DEFAULT 0,
          status TEXT NOT NULL DEFAULT 'running');
        CREATE TABLE IF NOT EXISTS memories(library TEXT, id TEXT, body TEXT,
          PRIMARY KEY(library,id));
        CREATE TABLE IF NOT EXISTS library_pages(library TEXT, page TEXT,
          PRIMARY KEY(library,page));
        CREATE VIRTUAL TABLE IF NOT EXISTS captions USING fts5(library UNINDEXED,id UNINDEXED,tokens);
        CREATE TABLE IF NOT EXISTS model_cache(key TEXT PRIMARY KEY, body TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS calls(id INTEGER PRIMARY KEY,run TEXT,role TEXT,backend TEXT,
          model TEXT,protocol TEXT,seconds REAL,usage TEXT,error TEXT);
        """)

    def close(self):
        self.db.close()

    @contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.db.rollback()
            raise
        else:
            self.db.commit()

    def register(self, asset: Asset):
        self.db.execute(
            "INSERT INTO assets VALUES (?,?) ON CONFLICT(id) DO UPDATE SET body=excluded.body",
            (asset.asset_id, canonical(asset)),
        )

    def asset(self, asset_id, project=None):
        # The content registry can point to a newer copy. Keep this project's original path.
        row = self.db.execute(
            "SELECT COALESCE((SELECT body FROM project_assets WHERE project=? AND id=?), "
            "(SELECT body FROM assets WHERE id=?))",
            (project, asset_id, asset_id),
        ).fetchone()
        if row[0] is None:
            raise ValueError(f"Unknown asset: {asset_id}")
        return Asset.model_validate_json(row[0])

    def start_run(self, run_id):
        self.db.execute(
            "INSERT OR IGNORE INTO runs(id,started) VALUES (?,?)", (run_id, time.time())
        )
        self.db.execute("UPDATE runs SET status='running' WHERE id=?", (run_id,))

    def consume(self, run_id, kind, budgets):
        column = {"model": "model_calls", "tool": "tool_calls"}[kind]
        limit = (
            budgets.max_model_calls_per_run
            if kind == "model"
            else budgets.max_business_tool_calls_per_run
        )
        with self.transaction():
            row = self.db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if (
                not row
                or time.time() - row["started"] > budgets.wall_time_seconds
                or row[column] >= limit
            ):
                raise BudgetExceeded(f"Run {run_id}: {kind}/wall-time budget exhausted")
            self.db.execute(f"UPDATE runs SET {column}={column}+1 WHERE id=?", (run_id,))

    def check_time(self, run_id, budgets):
        row = self.db.execute("SELECT started FROM runs WHERE id=?", (run_id,)).fetchone()
        if row and time.time() - row[0] > budgets.wall_time_seconds:
            raise BudgetExceeded("Run wall-time budget exhausted")

    def put_memory(self, library, memory: ClipMemory):
        self._write_memories(library, [memory], replace_page=False)

    def put_page(self, library, memories):
        """Commit all rows of a caption request together, including the search index."""
        self._write_memories(library, memories, replace_page=True)

    def _write_memories(self, library, memories, *, replace_page):
        rows = [(library, m.memory_id, canonical(m)) for m in memories]
        captions = [
            (
                library,
                m.memory_id,
                tokenize(" ".join([m.observation.description, *m.observation.visible_events])),
            )
            for m in memories
        ]
        with self.transaction():
            if replace_page:
                self.db.execute("DELETE FROM memories WHERE library=?", (library,))
                self.db.execute("DELETE FROM captions WHERE library=?", (library,))
            else:
                self.db.execute("DELETE FROM captions WHERE library=? AND id=?", rows[0][:2])
            self.db.executemany("INSERT OR REPLACE INTO memories VALUES (?,?,?)", rows)
            self.db.executemany("INSERT INTO captions VALUES (?,?,?)", captions)

    def link_pages(self, library, pages):
        """An ordered project has its own ID. Rows and FTS entries live on reusable pages."""
        with self.transaction():
            self.db.executemany(
                "INSERT OR IGNORE INTO library_pages VALUES (?,?)",
                [(library, page) for page in pages],
            )

    # Direct ownership keeps legacy projects and individual pages readable.
    _SCOPE = "(SELECT ?1 UNION ALL SELECT page FROM library_pages WHERE library=?1)"

    def memories(self, library):
        return [
            ClipMemory.model_validate_json(r[0])
            for r in self.db.execute(
                f"SELECT body FROM memories WHERE library IN {self._SCOPE} ORDER BY id", (library,)
            )
        ]

    def search(self, library, query, limit=5):
        tokens = tokenize(query).split()[:24]
        if not tokens:
            return []
        expression = " OR ".join('"' + x.replace('"', '""') + '"' for x in tokens)
        rows = self.db.execute(
            "SELECT m.body FROM captions c JOIN memories m ON m.library=c.library AND m.id=c.id "
            f"WHERE c.library IN {self._SCOPE} AND captions MATCH ?2 ORDER BY c.rank, c.id LIMIT ?3",
            (library, expression, limit),
        )
        return [ClipMemory.model_validate_json(r[0]) for r in rows]

    def stats(self, run_id):
        row = self.db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        return dict(row) if row else {}

    def token_usage(self, run_id):
        """Count metered attempts, including retries. Omitted cache fields stay unknown."""
        rows = self.db.execute("SELECT usage FROM calls WHERE run=?", (run_id,)).fetchall()
        inputs, outputs, hits = [], [], []
        for row in rows:
            try:
                usage = json.loads(row["usage"])
            except (TypeError, ValueError):
                continue
            if not isinstance(usage, dict):
                continue
            src, dst = ("prompt", "completion") if "prompt_tokens" in usage else ("input", "output")
            incoming, outgoing = usage.get(src + "_tokens"), usage.get(dst + "_tokens")
            if any(type(n) is not int or n < 0 for n in (incoming, outgoing)):
                continue
            inputs.append(incoming)
            outputs.append(outgoing)
            details = usage.get(src + "_tokens_details")
            cached = details.get("cached_tokens") if isinstance(details, dict) else None
            if type(cached) is int and 0 <= cached <= incoming:
                hits.append(cached)
        return {
            "requests": len(rows),
            "metered_requests": len(inputs),
            "input": sum(inputs) if inputs else None,
            "output": sum(outputs) if outputs else None,
            "cache_reporting_requests": len(hits),
            "cached_input": sum(hits) if hits else None,
        }
