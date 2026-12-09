"""Run-scoped dependencies kept outside the checkpointed graph state."""

from dataclasses import dataclass
from pathlib import Path

from ..config import Config
from ..models import ModelClient
from ..project import ProjectService
from ..schemas import EditingBrief
from ..store import Store


@dataclass(frozen=True)
class RunContext:
    config: Config
    store: Store
    run_id: str
    directory: Path
    manifest: dict
    brief: EditingBrief
    service: ProjectService
    model: ModelClient
