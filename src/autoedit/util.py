import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from uuid import uuid4


def canonical(value):
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def cached_record(path):
    """Treat missing or malformed *rebuildable* JSON as a miss. Never use for project state."""
    try:
        record = json.loads(Path(path).read_bytes())
    except (FileNotFoundError, ValueError):
        return {}
    return record if isinstance(record, dict) else {}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        tmp.write_text(
            json.dumps(json.loads(canonical(value)), ensure_ascii=False, indent=2) + "\n"
        )
        for attempt in range(6):
            try:
                os.replace(tmp, path)
                break
            except PermissionError as exc:
                # Windows readers can briefly hold the destination without FILE_SHARE_DELETE.
                if getattr(exc, "winerror", None) not in (5, 32) or attempt == 5:
                    raise
                time.sleep(0.01 * 2**attempt)
    finally:
        tmp.unlink(missing_ok=True)
    return str(path)


def command(args, log=None, timeout=900):
    """Only engineering-owned argv lists; never invoke a shell."""
    result = subprocess.run([str(a) for a in args], capture_output=True, text=True, timeout=timeout)
    if log:
        Path(log).parent.mkdir(parents=True, exist_ok=True)
        Path(log).write_text(canonical(args) + "\n" + result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(f"{args[0]} exited {result.returncode}: {result.stderr[-3000:]}")
    return result
