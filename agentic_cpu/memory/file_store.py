"""
agentic_cpu/memory/file_store.py -- default MemoryStore (in-process + optional JSON).

Stores ONLY human-approved actions' free-text + tags (no imagery -- drafts carry
none). Retrieval is by action_type + hazard_type + industry + site_type + company,
scored so the most specific (then most recent) matches come first; each recalled
example carries a `recall_score`.

Persistence is OPTIONAL: with a `path` (env `CPU_AGENT_MEMORY_FILE`, best pointed
at a mounted volume) the store loads on init and writes atomically on each change;
without a path it is in-process only (MVP default, not durable across restarts).
All file I/O is best-effort -- an I/O error degrades to in-memory, never raises.
"""

from __future__ import annotations

import copy
import json
import logging
import os
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional

log = logging.getLogger("safelens-vision-worker.agentic.memory.file")


def _now_ms() -> int:
    return int(time.time() * 1000)


def _norm(v: Any) -> Optional[str]:
    if v is None:
        return None
    s = str(v).strip().lower()
    return s or None


def derive_tags(action: Dict[str, Any]) -> Dict[str, Any]:
    """Best-effort retrieval tags if the action was not stamped with example_tags."""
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


def extract_free_text(action: Dict[str, Any]) -> Dict[str, Any]:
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


class FileMemoryStore:
    """Default MemoryStore: in-process deque + optional atomic JSON persistence."""

    provider_name = "file"  # identifies which provider actually serves recall

    def __init__(self, path: Optional[str] = None, maxlen: int = 500):
        self._path = path or None
        self._maxlen = max(1, int(maxlen))
        self._lock = threading.RLock()
        self._mem: Deque[Dict[str, Any]] = deque(maxlen=self._maxlen)
        self._load()

    # -- persistence (best-effort) --------------------------------------------

    def _load(self) -> None:
        if not self._path:
            return
        try:
            if os.path.exists(self._path):
                with open(self._path, "r", encoding="utf-8") as fh:
                    data = json.load(fh) or []
                if isinstance(data, list):
                    with self._lock:
                        self._mem = deque(data[-self._maxlen:], maxlen=self._maxlen)
        except Exception as exc:  # noqa: BLE001 -- degrade to in-memory
            log.warning("file_store: load failed for %s (%s); using in-memory", self._path, exc)

    def _save(self) -> None:
        if not self._path:
            return
        try:
            with self._lock:
                items = list(self._mem)
            tmp = f"{self._path}.tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(items, fh)
            os.replace(tmp, self._path)
        except Exception as exc:  # noqa: BLE001 -- persistence must never break a request
            log.warning("file_store: save failed for %s (%s)", self._path, exc)

    # -- MemoryStore API ------------------------------------------------------

    def record_approved(self, action: Optional[Dict[str, Any]],
                        context: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        try:
            if not action or not isinstance(action, dict):
                return None
            status = str(action.get("status", ""))
            if status != "executed" and not action.get("approved_by"):
                return None                       # only human-approved examples
            tags = derive_tags(action)
            example = {
                "example_id": "ex_" + str(action.get("action_id", _now_ms())),
                "source_action_id": action.get("action_id"),
                "action_type": tags.get("action_type") or action.get("action_type"),
                "hazard_type": tags.get("hazard_type"),
                "industry": tags.get("industry"),
                "site_type": tags.get("site_type"),
                "company": tags.get("company"),
                "title": (action.get("preview") or {}).get("title"),
                "free_text": extract_free_text(action),
                "approved_by": action.get("approved_by"),
                "stored_at_ms": _now_ms(),
            }
            with self._lock:
                self._mem.append(example)
            self._save()
            return example
        except Exception as exc:  # noqa: BLE001 -- memory must never break approval
            log.warning("file_store.record_approved failed: %s", exc)
            return None

    def recall(self, query: Optional[Dict[str, Any]], k: int = 3) -> List[Dict[str, Any]]:
        try:
            query = query or {}
            with self._lock:
                items = list(self._mem)
            criteria = {f: query.get(f) for f in
                        ("action_type", "hazard_type", "industry", "site_type", "company")}
            provided = [f for f, w in criteria.items() if w is not None]
            scored: List[Dict[str, Any]] = []
            for ex in items:
                if not all(_norm(ex.get(f)) == _norm(w) for f, w in criteria.items() if w is not None):
                    continue
                match = sum(1 for f in provided if ex.get(f))
                # normalize to 0..1 over the number of provided filters
                score = round(match / len(provided), 4) if provided else 0.0
                out = copy.deepcopy(ex)
                out["recall_score"] = score
                scored.append({"_score": match, "_ts": ex.get("stored_at_ms", 0), "ex": out})
            scored.sort(key=lambda s: (s["_score"], s["_ts"]), reverse=True)
            return [s["ex"] for s in scored[: max(0, int(k))]]
        except Exception as exc:  # noqa: BLE001 -- recall must never break drafting
            log.warning("file_store.recall failed: %s", exc)
            return []

    def health(self) -> bool:
        return True

    def count(self) -> int:
        with self._lock:
            return len(self._mem)

    def reset(self) -> None:
        with self._lock:
            self._mem.clear()
        self._save()
