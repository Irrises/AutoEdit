"""Window-bank API retained for existing imports."""

from .agents.window_retrieval import retrieve
from .library.windows import BANK_VERSION, build_bank, contact_sheet

__all__ = ["BANK_VERSION", "build_bank", "contact_sheet", "retrieve"]
