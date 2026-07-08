"""
agentic_cpu/memory/registry.py -- select + cache the active MemoryStore.

`get_store()` returns the store chosen by `CPU_AGENT_MEMORY_PROVIDER` (default
`file`). The store is cached and rebuilt only when the relevant config changes, so
env overrides in tests/deploys take effect. Unknown providers (e.g. `cognee`
before it is wired in Phase 2) fall back to the file store with a warning --
memory is always failure-safe and never blocks a draft.
"""

from __future__ import annotations

import logging
import threading
from typing import Optional, Tuple

from .. import config
from .base import MemoryStore
from .file_store import FileMemoryStore

log = logging.getLogger("safelens-vision-worker.agentic.memory")

_LOCK = threading.RLock()
_STORE: Optional[MemoryStore] = None
_KEY: Optional[Tuple[str, str, int]] = None
_warned_provider = {"v": ""}


def _build(provider: str, path: str, maxlen: int) -> MemoryStore:
    primary = FileMemoryStore(path=path or None, maxlen=maxlen)
    if provider == "file":
        return primary
    if provider == "cognee":
        # Stage 0 (shadow): file store stays authoritative; Cognee is dual-written
        # and shadow-queried for observation only -- no draft output changes.
        from .cognee_store import CogneeMemoryStore
        from .shadow_store import ShadowMemoryStore
        return ShadowMemoryStore(primary, CogneeMemoryStore(), shadow_name="cognee")
    if _warned_provider["v"] != provider:
        log.warning("memory provider %r not available; using file store", provider)
        _warned_provider["v"] = provider
    return primary


def active_provider() -> str:
    """The provider that actually SERVES recall (authoritative). In Stage 0 shadow
    this stays `file` even when CPU_AGENT_MEMORY_PROVIDER=cognee, so draft
    provenance never over-claims that Cognee shaped a draft."""
    try:
        return getattr(get_store(), "provider_name", config.memory_provider())
    except Exception:  # noqa: BLE001
        return config.memory_provider()


def get_store() -> MemoryStore:
    """Return the active MemoryStore (rebuilt if provider/file/max changed)."""
    global _STORE, _KEY
    key = (config.memory_provider(), config.memory_file(), config.memory_max())
    with _LOCK:
        if _STORE is None or _KEY != key:
            _STORE = _build(*key)
            _KEY = key
        return _STORE


def reset_store() -> None:
    """Clear the active store and drop the singleton (next get_store rebuilds)."""
    global _STORE, _KEY
    with _LOCK:
        if _STORE is not None:
            try:
                _STORE.reset()
            except Exception:  # noqa: BLE001
                pass
        _STORE = None
        _KEY = None
