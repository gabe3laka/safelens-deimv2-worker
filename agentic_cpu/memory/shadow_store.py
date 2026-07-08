"""
agentic_cpu/memory/shadow_store.py -- Stage 0 shadow wrapper (read-only overlay).

Wraps a PRIMARY store (authoritative -- the file store) and a SHADOW store (e.g.
Cognee). The primary ALONE determines everything the pipeline sees:

  * recall() returns the PRIMARY's results verbatim; the shadow is queried only to
    LOG what it *would* have recalled (ids + scores) for offline comparison.
  * record_approved() writes to the PRIMARY (authoritative) and ALSO dual-writes to
    the shadow, best-effort.

So enabling the shadow changes NO draft output. Every shadow interaction is
best-effort and logged; a shadow failure can never affect the primary result or
raise into a draft. This is the Stage 0 ("shadow / read-only") rollout step: pure
observation before any recall is ever served from the new backend.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

log = logging.getLogger("safelens-vision-worker.agentic.memory.shadow")


def _safe_health(store: Any) -> bool:
    try:
        return bool(store.health())
    except Exception:  # noqa: BLE001
        return False


class ShadowMemoryStore:
    """Primary-authoritative store with a passive shadow overlay."""

    def __init__(self, primary: Any, shadow: Any, *, shadow_name: str = "cognee"):
        self._primary = primary
        self._shadow = shadow
        self.shadow_name = shadow_name
        # recall is served by the primary, so provenance reports the primary.
        self.provider_name = getattr(primary, "provider_name", "file")

    def record_approved(self, action: Optional[Dict[str, Any]],
                        context: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        result = self._primary.record_approved(action, context)  # authoritative
        try:
            shadow_ex = self._shadow.record_approved(action, context)
            if shadow_ex is not None:
                log.info("shadow_write provider=%s example_id=%s source_action_id=%s",
                         self.shadow_name, shadow_ex.get("example_id"),
                         shadow_ex.get("source_action_id"))
        except Exception as exc:  # noqa: BLE001 -- shadow must never affect primary
            log.warning("shadow_write failed (%s); primary write unaffected", exc)
        return result

    def recall(self, query: Optional[Dict[str, Any]], k: int = 3) -> List[Dict[str, Any]]:
        primary = self._primary.recall(query, k)  # AUTHORITATIVE -- what the draft sees
        try:
            shadow = self._shadow.recall(query, k)
            log.info("shadow_recall %s", json.dumps({
                "provider": self.shadow_name,
                "query": {kk: vv for kk, vv in (query or {}).items() if vv is not None},
                "primary_ids": [e.get("example_id") for e in primary],
                "shadow_ids": [e.get("example_id") for e in (shadow or [])],
                "shadow_scores": {e.get("example_id"): e.get("recall_score")
                                  for e in (shadow or [])},
                "shadow_healthy": _safe_health(self._shadow),
            }, default=str))
        except Exception as exc:  # noqa: BLE001 -- shadow must never affect primary
            log.warning("shadow_recall failed (%s); primary recall unaffected", exc)
        return primary  # never the shadow's results (Stage 0)

    def health(self) -> bool:
        return self._primary.health()

    def count(self) -> int:
        return self._primary.count()

    def reset(self) -> None:
        try:
            self._primary.reset()
        finally:
            try:
                self._shadow.reset()
            except Exception:  # noqa: BLE001
                pass
