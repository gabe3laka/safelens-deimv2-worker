"""
agentic_cpu/observability.py -- structured, auditable draft telemetry.

The #1 lesson from the memory research: a bad recall you can't debug is worse than
no memory. So every draft emits a structured event answering "did memory/Qwen help
or hurt?" and carries an auditable `memory_context` provenance block:

  * action id + type
  * whether Qwen ran, and which free-text fields it changed
  * which approved examples were recalled (by id + relevance score + source action)
  * the reviewer verdict (ok + which checks failed) and any restored protected fields

`memory_context` is attached to the draft so the human approver can see exactly what
influenced it before signing off; when memory did not contribute (mock, store down,
or no relevant recall) it records `used: false` with an empty item list.

Pure CPU/stdlib, never raises (telemetry must not break a draft).
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from . import config

log = logging.getLogger("safelens-vision-worker.agentic.observability")


def _recall_items(context_pack: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    examples = (context_pack or {}).get("approved_examples") or []
    items: List[Dict[str, Any]] = []
    for e in examples:
        if not isinstance(e, dict):
            continue
        items.append({
            "memory_id": e.get("example_id"),
            "type": "approved_example",
            "score": e.get("recall_score"),
            "source_action_id": e.get("source_action_id"),
        })
    return items


def _recall_provider() -> str:
    """The provider that actually served recall (authoritative). Stays `file` in
    Stage 0 shadow so provenance never over-claims Cognee shaped the draft."""
    try:
        from .memory import registry
        return registry.active_provider()
    except Exception:  # noqa: BLE001
        return config.memory_provider()


def memory_context(context_pack: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The auditable provenance block: which memory items informed this draft."""
    items = _recall_items(context_pack)
    return {"provider": _recall_provider(), "used": bool(items), "items": items}


def draft_observation(action: Dict[str, Any],
                      context_pack: Optional[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return (structured_event, memory_context) for a completed draft."""
    action = action or {}
    rewrite = action.get("llm_rewrite") or {}
    review = action.get("review") or {}
    mc = memory_context(context_pack)
    event = {
        "event": "agent_draft",
        "action_id": action.get("action_id"),
        "action_type": action.get("action_type"),
        "llm_provider": config.llm_provider(),
        "qwen_ran": bool(rewrite),
        "rewritten_fields": rewrite.get("applied_fields", []),
        "memory_provider": mc["provider"],
        "memory_used": mc["used"],
        "memory_recalled": [i["memory_id"] for i in mc["items"]],
        "memory_scores": {i["memory_id"]: i["score"] for i in mc["items"]},
        "review_ok": review.get("ok"),
        "review_issues": [i.get("check") for i in review.get("issues", [])],
        "restored_protected_fields": review.get("restored_protected_fields", []),
    }
    return event, mc


def observe_draft(action: Dict[str, Any],
                  context_pack: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Log the draft event and return the memory_context block to attach to the
    action. Never raises."""
    try:
        event, mc = draft_observation(action, context_pack)
        log.info("agent_draft %s", json.dumps(event, default=str))
        return mc
    except Exception as exc:  # noqa: BLE001 -- telemetry must never break a draft
        log.warning("observability.observe_draft failed: %s", exc)
        return {"provider": _recall_provider(), "used": False, "items": []}
