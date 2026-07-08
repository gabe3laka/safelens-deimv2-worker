"""
agentic_cpu/memory/ -- pluggable retrieval memory for the CPU agents.

`approved_examples` is the stable API (store/recall human-approved examples) that
the pipeline calls; it delegates to the active `MemoryStore` chosen by
`CPU_AGENT_MEMORY_PROVIDER` (default `file`). This is the seam a `CogneeMemoryStore`
(Phase 2) drops into with zero pipeline changes.

Only HUMAN-APPROVED actions are stored, and only their structured free-text (no
imagery -- drafts carry none). The `file` store is the MVP default and is durable
only when pointed at a mounted volume via `CPU_AGENT_MEMORY_FILE`.
"""

from __future__ import annotations

from . import approved_examples
from .base import MemoryStore
from .registry import active_provider, get_store, reset_store

__all__ = ["approved_examples", "MemoryStore", "get_store", "reset_store", "active_provider"]
