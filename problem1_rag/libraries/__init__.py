"""Live Multi-Library Arabic RAG (Shamela + Turath) — phases 2–3.

Provider layer (phase 2) + unified live search (phase 3). Live-only:
no book corpus is downloaded, mirrored, or persisted; search
responses live in a short-lived in-memory cache at most (TTL
``LIBRARY_CACHE_TTL``). See docs/libraries-phase2-3.md.
"""
from __future__ import annotations

from .config import LibrarySettings, get_settings
from .providers import LibraryProvider
from .schema import BookInfo, LibraryResult
from .service import UnifiedLibrarySearch, build_service
from .shamela import ShamelaProvider
from .turath import TurathProvider

__all__ = [
    "BookInfo",
    "LibraryProvider",
    "LibraryResult",
    "LibrarySettings",
    "ShamelaProvider",
    "TurathProvider",
    "UnifiedLibrarySearch",
    "build_service",
    "get_settings",
]
