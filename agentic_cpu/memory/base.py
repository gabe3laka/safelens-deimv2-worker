"""
agentic_cpu/memory/base.py -- the pluggable memory seam.

`MemoryStore` is the tiny interface the agentic pipeline talks to. The default
implementation is `FileMemoryStore` (in-process, optional JSON persistence); a
`CogneeMemoryStore` can be dropped in later (Phase 2) behind the SAME interface
with ZERO changes to the pipeline -- it just makes `record_approved` / `recall`
smarter (graph+vector) instead of flat lookup.

Selected by `CPU_AGENT_MEMORY_PROVIDER` (default `file`) via `memory.get_store()`.

Data model (plain dicts, no GPU deps):
  * an *example* is a stored, human-approved draft's free-text + tags:
      {example_id, action_type, hazard_type, industry, site_type, company,
       title, free_text, approved_by, stored_at_ms, recall_score?}
  * a *query* is the recall filter:
      {action_type?, hazard_type?, industry?, site_type?, company?}
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol, runtime_checkable


@runtime_checkable
class MemoryStore(Protocol):
    """Advisor-only memory: informs free-text drafting, never the risk logic."""

    def record_approved(self, action: Dict[str, Any],
                        context: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        """Store a HUMAN-APPROVED action as an example. No-op unless approved.
        Returns the stored example (or None). Must never raise."""
        ...

    def recall(self, query: Dict[str, Any], k: int = 3) -> List[Dict[str, Any]]:
        """Return up to k relevant approved examples (each with a recall_score),
        most relevant first. Must never raise (returns [] on any failure)."""
        ...

    def health(self) -> bool:
        """True if the store is usable. Used to decide fallback."""
        ...

    def count(self) -> int:
        ...

    def reset(self) -> None:
        """Clear the store (test/ops helper)."""
        ...
