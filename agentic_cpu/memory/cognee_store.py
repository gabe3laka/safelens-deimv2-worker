"""
agentic_cpu/memory/cognee_store.py -- Cognee-backed MemoryStore (Phase 2).

STAGE 0 = SHADOW. This store is only ever consulted as the *shadow* side of a
`ShadowMemoryStore` (see shadow_store.py): the file store stays authoritative and
NO draft output changes. It is wired to Cognee's LOCAL stack -- relational
(SQLite), vector (LanceDB), graph (Kuzu), and local models via Ollama -- so there
is NO cloud and NO network dependency.

Safety properties (all enforced here, independently of the shadow wrapper):
  * LAZY import -- `import cognee` happens on first use, so the whole agentic suite
    runs with Cognee absent (default deploys don't ship it).
  * FAILURE-SAFE -- Cognee missing / down / slow / erroring => health()=False,
    recall()=[], record_approved() no-ops. No method ever raises into a draft.
  * BOUNDED -- every Cognee call runs under a hard timeout so it can never delay a
    draft past the existing budget.
  * ONLY-APPROVED writes -- mirrors the file store: nothing pending/rejected is
    ever stored.

No GPU deps; imports nothing heavy at module load.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, List, Optional

from .. import config
from .file_store import _now_ms, derive_tags, extract_free_text

log = logging.getLogger("safelens-vision-worker.agentic.memory.cognee")

_UNSET = object()          # _run() sentinel: call did not complete
_NOTLOADED = object()      # _cognee() sentinel: import not attempted yet


def _os_default(key: str, value: Optional[str]) -> None:
    """Set an env var for Cognee/litellm unless the deployer already set it."""
    if value:
        os.environ.setdefault(key, str(value))


def _example_document(example: Dict[str, Any], tags: Dict[str, Any]) -> str:
    """Flatten an approved example into a plain-text document for Cognee to ingest.
    Only approved free-text + retrieval tags -- never risk numbers or imagery."""
    lines = [f"Approved HSE {example.get('action_type') or 'draft'} example."]
    for key in ("hazard_type", "industry", "site_type", "company"):
        val = tags.get(key)
        if val:
            lines.append(f"{key}: {val}")
    free_text = example.get("free_text") or {}
    if isinstance(free_text, dict):
        for k, v in free_text.items():
            if isinstance(v, str) and v.strip():
                lines.append(f"{k}: {v}")
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, str) and item.strip():
                        lines.append(f"{k}: {item}")
    elif isinstance(free_text, str):
        lines.append(free_text)
    return "\n".join(lines)


def _query_text(query: Dict[str, Any]) -> str:
    parts = [str(v) for v in (
        query.get("hazard_type"), query.get("action_type"),
        query.get("industry"), query.get("site_type"), query.get("company"),
    ) if v]
    return " ".join(parts) or "approved HSE draft"


def _search_type(cognee: Any) -> Any:
    """Resolve a Cognee SearchType defensively (name varies across versions)."""
    st = getattr(cognee, "SearchType", None)
    if st is None:
        return None
    for name in ("SUMMARIES", "CHUNKS", "INSIGHTS", "GRAPH_COMPLETION"):
        if hasattr(st, name):
            return getattr(st, name)
    return None


def _to_examples(results: Any, k: int) -> List[Dict[str, Any]]:
    """Map Cognee search results into the store's example dict shape."""
    out: List[Dict[str, Any]] = []
    seq = results if isinstance(results, list) else [results]
    for i, r in enumerate(seq[:k]):
        text = r if isinstance(r, str) else (
            (r.get("text") or r.get("content") or r.get("summary")) if isinstance(r, dict) else str(r))
        score = None
        if isinstance(r, dict):
            score = r.get("score") or r.get("recall_score")
        out.append({
            "example_id": (isinstance(r, dict) and r.get("id")) or f"cog_result_{i}",
            "source_action_id": isinstance(r, dict) and r.get("source_action_id") or None,
            "free_text": {"summary": text} if text else {},
            "recall_score": score,
            "provider": "cognee",
        })
    return out


class CogneeMemoryStore:
    """MemoryStore backed by a fully-local Cognee. Inert + failure-safe when Cognee
    is absent, which is the default in Stage 0 (shadow)."""

    provider_name = "cognee"

    def __init__(self, dataset: Optional[str] = None, *, timeout_s: Optional[float] = None):
        self._dataset = dataset or config.cognee_dataset()
        self._timeout = timeout_s if timeout_s is not None else config.cognee_timeout_s()
        self._mod: Any = _NOTLOADED  # _NOTLOADED | None (unavailable) | module

    # -- lazy, fully-local Cognee handle --------------------------------------

    def _cognee(self) -> Any:
        if self._mod is _NOTLOADED:
            self._mod = self._load()
        return self._mod

    def _load(self) -> Any:
        try:
            import cognee  # noqa: PLC0415 -- lazy; absent in default deploys
        except Exception as exc:  # noqa: BLE001 -- absent Cognee is normal
            log.info("cognee unavailable (%s); shadow store inert", exc)
            return None
        try:
            self._configure_local(cognee)
        except Exception as exc:  # noqa: BLE001
            log.warning("cognee local config failed (%s); shadow store inert", exc)
            return None
        return cognee

    def _configure_local(self, cognee: Any) -> None:
        """Point Cognee at local stores + local Ollama models. No cloud, no key."""
        data_dir = config.cognee_data_dir()
        if data_dir:
            for setter in ("data_root_directory", "system_root_directory"):
                fn = getattr(getattr(cognee, "config", None), setter, None)
                if callable(fn):
                    try:
                        fn(data_dir)
                    except Exception:  # noqa: BLE001
                        pass
        # local LLM + embeddings via Ollama (OpenAI-compatible); litellm reads env.
        _os_default("LLM_PROVIDER", config.cognee_llm_provider())
        _os_default("LLM_MODEL", config.cognee_llm_model())
        _os_default("LLM_ENDPOINT", config.cognee_ollama_url())
        _os_default("LLM_API_KEY", "ollama")
        _os_default("EMBEDDING_PROVIDER", config.cognee_embedding_provider())
        _os_default("EMBEDDING_MODEL", config.cognee_embedding_model())
        _os_default("EMBEDDING_ENDPOINT", config.cognee_ollama_url())
        _os_default("EMBEDDING_API_KEY", "ollama")

    def _run(self, make_coro: Callable[[Any], Any]) -> Any:
        """Run a Cognee coroutine to completion under a hard timeout. Returns the
        result, or `_UNSET` on any failure/timeout. Never raises."""
        cognee = self._cognee()
        if cognee is None:
            return _UNSET
        import asyncio  # noqa: PLC0415
        loop = None
        try:
            loop = asyncio.new_event_loop()
            return loop.run_until_complete(asyncio.wait_for(make_coro(cognee), self._timeout))
        except Exception as exc:  # noqa: BLE001 -- shadow must never raise/delay
            log.warning("cognee call failed/timed out (%s)", exc)
            return _UNSET
        finally:
            if loop is not None:
                try:
                    loop.close()
                except Exception:  # noqa: BLE001
                    pass

    # -- MemoryStore API ------------------------------------------------------

    def health(self) -> bool:
        return self._cognee() is not None

    def record_approved(self, action: Optional[Dict[str, Any]],
                        context: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        try:
            if not action or not isinstance(action, dict):
                return None
            status = str(action.get("status", ""))
            if status != "executed" and not action.get("approved_by"):
                return None  # only human-approved examples (mirror file store)
            free_text = extract_free_text(action)
            if not free_text:
                return None
            tags = derive_tags(action)
            example = {
                "example_id": "cog_" + str(action.get("action_id", _now_ms())),
                "source_action_id": action.get("action_id"),
                "action_type": tags.get("action_type") or action.get("action_type"),
                "hazard_type": tags.get("hazard_type"),
                "free_text": free_text,
            }
            document = _example_document(example, tags)
            if self._run(lambda c: c.add(document, dataset_name=self._dataset)) is _UNSET:
                return None
            # best-effort make it searchable; ignore failure/timeout (shadow only)
            self._run(lambda c: c.cognify(datasets=[self._dataset]))
            return example
        except Exception as exc:  # noqa: BLE001 -- memory must never break approval
            log.warning("cognee record_approved failed: %s", exc)
            return None

    def recall(self, query: Optional[Dict[str, Any]], k: int = 3) -> List[Dict[str, Any]]:
        try:
            cognee = self._cognee()
            if cognee is None:
                return []
            text = _query_text(query or {})
            search_type = _search_type(cognee)
            kwargs: Dict[str, Any] = {"query_text": text}
            if search_type is not None:
                kwargs["query_type"] = search_type
            results = self._run(lambda c: c.search(**kwargs))
            if results is _UNSET or not results:
                return []
            return _to_examples(results, k)
        except Exception as exc:  # noqa: BLE001 -- recall must never raise
            log.warning("cognee recall failed: %s", exc)
            return []

    def count(self) -> int:
        return 0  # Stage 0 shadow: not authoritative for counts

    def reset(self) -> None:
        # best-effort local prune; no-op when Cognee is absent
        self._run(lambda c: c.prune.prune_data())
        self._run(lambda c: c.prune.prune_system(metadata=True))
