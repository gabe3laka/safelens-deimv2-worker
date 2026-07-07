"""
agentic_cpu/memory/approved_examples.py -- stable API over the active MemoryStore.

This is the surface the pipeline already calls (`store_from_action`, `retrieve`,
`count`, `reset`). It now delegates to the pluggable store from `registry.get_store()`
so Cognee (or any MemoryStore) can be dropped in later with zero call-site changes.

Only HUMAN-APPROVED actions are ever stored (enforced in the store), and only
their structured free-text (no imagery -- drafts carry none).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .registry import get_store, reset_store


def store_from_action(action: Optional[Dict[str, Any]],
                      context: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Store an approved action as an example (no-op unless approved). Never raises."""
    return get_store().record_approved(action, context)


def retrieve(*, action_type: Optional[str] = None, hazard_type: Optional[str] = None,
             industry: Optional[str] = None, site_type: Optional[str] = None,
             company: Optional[str] = None, limit: int = 3) -> List[Dict[str, Any]]:
    """Recall up to `limit` approved examples matching the given filters (each with
    a recall_score), most relevant first. A None filter matches anything."""
    query = {"action_type": action_type, "hazard_type": hazard_type,
             "industry": industry, "site_type": site_type, "company": company}
    return get_store().recall(query, k=limit)


def count() -> int:
    return get_store().count()


def reset() -> None:
    reset_store()
