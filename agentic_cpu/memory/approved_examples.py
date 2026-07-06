"""
agentic_cpu/memory/approved_examples.py -- store/retrieve approved examples.

Only HUMAN-APPROVED (executed) actions are stored here, and only their structured
free-text (no imagery -- drafts carry none). Retrieval is by action_type +
hazard_type + industry + site_type + company, scored so the most specific matches
come first. These examples are injected into the Qwen context pack so drafts
imitate wording a competent person has already accepted.

Backend: bounded in-process store (MVP default, NOT durable across restarts).
Persist externally for production (documented hook, mirrors action_log).
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional

log = logging.getLogger("safelens-vision-worker.agentic.examples")

_LOCK = threading.RLock()
_MEM: Deque[Dict[str, Any]] = deque(maxlen=500)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _norm(v: Any) -> Optional[str]:
    if v is None:
        return None
    s = str(v).strip().lower()
    return s or None


def _derive_tags(action: Dict[str, Any]) -> Dict[str, Any]:
    """Best-effort tags if the action was not stamped with example_tags."""
    tags = dict(action.get("example_tags") or {})
    payload = action.get("payload") or {}
    company = payload.get("company") or {}
    tags.setdefault("action_type", action.get("action_type"))
    tags.setdefault("company", company.get("name"))
    tags.setdefault("industry", company.get("industry"))
    tags.setdefault("site_type", company.get("site_type"))
    if "hazard_type" not in tags:
        hazards = payload.get("hazards") or []
        rows = payload.get("rows") or []
        if hazards:
            tags["hazard_type"] = hazards[0].get("hazard_type")
        elif rows:
            tags["hazard_type"] = rows[0].get("hazard_type")
    return tags


def _extract_free_text(action: Dict[str, Any]) -> Dict[str, Any]:
    """Pull only the approved free-text wording (never numbers/imagery)."""
    preview = action.get("preview") or {}
    payload = action.get("payload") or {}
    out: Dict[str, Any] = {}
    if preview.get("summary"):
        out["summary"] = preview["summary"]
    for key in ("narrative", "summary", "notes"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            out[f"payload_{key}"] = val
    findings = payload.get("findings") or []
    descs = [f.get("description") for f in findings if isinstance(f.get("description"), str)]
    if descs:
        out["finding_descriptions"] = descs[:3]
    return out


def store_from_action(action: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Store an APPROVED action as an example. No-op unless it was executed/approved.
    Never raises."""
    try:
        if not action or not isinstance(action, dict):
            return None
        status = str(action.get("status", ""))
        if status != "executed" and not action.get("approved_by"):
            return None                       # only human-approved examples
        tags = _derive_tags(action)
        example = {
            "example_id": "ex_" + str(action.get("action_id", _now_ms())),
            "action_type": tags.get("action_type") or action.get("action_type"),
            "hazard_type": tags.get("hazard_type"),
            "industry": tags.get("industry"),
            "site_type": tags.get("site_type"),
            "company": tags.get("company"),
            "title": (action.get("preview") or {}).get("title"),
            "free_text": _extract_free_text(action),
            "approved_by": action.get("approved_by"),
            "stored_at_ms": _now_ms(),
        }
        with _LOCK:
            _MEM.append(example)
        return example
    except Exception as exc:  # noqa: BLE001 -- memory must never break approval
        log.warning("approved_examples.store_from_action failed: %s", exc)
        return None


def _matches(ex: Dict[str, Any], field: str, want: Optional[str]) -> bool:
    if want is None:
        return True
    return _norm(ex.get(field)) == _norm(want)


def retrieve(*, action_type: Optional[str] = None, hazard_type: Optional[str] = None,
             industry: Optional[str] = None, site_type: Optional[str] = None,
             company: Optional[str] = None, limit: int = 3) -> List[Dict[str, Any]]:
    """Return up to `limit` approved examples matching the given filters, most
    specific (then most recent) first. A None filter matches anything."""
    with _LOCK:
        items = list(_MEM)
    criteria = {"action_type": action_type, "hazard_type": hazard_type,
                "industry": industry, "site_type": site_type, "company": company}
    scored: List[Dict[str, Any]] = []
    for ex in items:
        if not all(_matches(ex, f, w) for f, w in criteria.items()):
            continue
        # specificity score: how many *provided* filters this example matches on a
        # non-empty field (all provided filters already matched above).
        score = sum(1 for f, w in criteria.items() if w is not None and ex.get(f))
        scored.append({"_score": score, "_ts": ex.get("stored_at_ms", 0), "ex": ex})
    scored.sort(key=lambda s: (s["_score"], s["_ts"]), reverse=True)
    return [s["ex"] for s in scored[: max(0, int(limit))]]


def count() -> int:
    with _LOCK:
        return len(_MEM)


def reset() -> None:
    with _LOCK:
        _MEM.clear()
