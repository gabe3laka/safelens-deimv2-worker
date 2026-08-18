"""
risk/vlm_reasoner.py -- event-driven vision reasoning adapter for POST /reason
and the non-blocking /detect trigger.

Design / safety rules (hard):
  * The deterministic engine is the safety signal. The VLM only explains /
    verifies / drafts AFTER a deterministic candidate exists. Its output is an
    AI DRAFT: produced_by="vlm_reasoner", requires_human_review=True,
    should_alert=False (enforced by reason_schema, not trusted from the model).
  * NEVER per-frame. /detect uses maybe_trigger(): rate-limited
    (REASONER_MIN_INTERVAL_MS), triggered only at/above REASONER_TRIGGER_LEVEL,
    run on a bounded background executor, and it NEVER blocks the live loop --
    /detect attaches the most recent cached draft (if any) + a reasoner_status
    and returns immediately.
  * Privacy: when PRIVACY_BLUR_ENABLED, the frame is blurred (persons) before it
    is ever passed to the model. No un-blurred frame reaches the VLM.

Modes (REASONER_MODE): gemini (default) | cosmos | mock | disabled.
`cosmos` targets an NVIDIA Cosmos Reason model on a SEPARATE OpenAI-compatible
vLLM endpoint (risk/cosmos_reasoner.py) -- same box-decision prompt/schema and
pipeline as Gemini, flipped by env only. `mock` lets the app integrate the full
contract on CPU with no weights. `qwen_vl` and `deepseek_vl2` are no longer
supported; they degrade to reasoner_status="unavailable" with a clear error
message -- no transformers or weights are ever loaded for these modes.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

from pydantic import ValidationError

from . import controls, cosmos_reasoner, gemini_reasoner, primary_risk_focus, privacy, semantic_memory
from .gemini_reasoner import GeminiBoxDecisionResponse
from .reason_schema import ReasonRequest, ReasonResponse, VlmRisk

log = logging.getLogger("safelens-vision-worker.vlm")

_LEVEL = {"GREEN": 0, "YELLOW": 1, "ORANGE": 2, "RED": 3}


# -- flags / config -----------------------------------------------------------

def enabled() -> bool:
    return os.getenv("VLM_REASONER_ENABLED", "false").strip().lower() in ("1", "true", "yes", "on")


def mode() -> str:
    return os.getenv("REASONER_MODE", "gemini").strip().lower()


def _model_id() -> str:
    m = mode()
    if m == "gemini":
        return gemini_reasoner.model_id()
    if m == "cosmos":
        return cosmos_reasoner.model_id()
    if m == "mock":
        return "mock"
    if m == "disabled":
        return "disabled"
    return "unknown"


def shadow_mode() -> str:
    """REASONER_SHADOW: "" (off, the default) or "cosmos".

    When set to "cosmos" while REASONER_MODE=gemini, every live Gemini reason
    also fires a fire-and-forget Cosmos run on the SAME request; the results,
    latencies, and a scene_risks diff are logged (reasoner_shadow_compare) and
    the live path returns ONLY the Gemini result. Used to validate Cosmos hazard
    recall on real frames before flipping REASONER_MODE."""
    return os.getenv("REASONER_SHADOW", "").strip().lower()


def trigger_level() -> str:
    return os.getenv("REASONER_TRIGGER_LEVEL", "YELLOW").strip().upper()


def _min_interval_ms(m: Optional[str] = None) -> int:
    """Per-session trigger throttle, mode-aware. Cosmos is slower (~1-3s), so it
    gets its own pacing knob (COSMOS_REASONER_MIN_INTERVAL_MS, default 3500) and
    never queues requests faster than they complete; every other mode keeps
    REASONER_MIN_INTERVAL_MS with its historical 1500 default."""
    if (m if m is not None else mode()) == "cosmos":
        try:
            return int(os.getenv("COSMOS_REASONER_MIN_INTERVAL_MS", "3500"))
        except (TypeError, ValueError):
            return 3500
    try:
        return int(os.getenv("REASONER_MIN_INTERVAL_MS", "1500"))
    except (TypeError, ValueError):
        return 1500


def _timeout_ms(m: Optional[str] = None) -> int:
    """Hard reasoner budget, mode-aware. Cosmos uses COSMOS_REASONER_TIMEOUT_MS
    (default 4000, expected 1-3s generations); every other mode keeps
    REASONER_TIMEOUT_MS with its historical 2500 default."""
    if (m if m is not None else mode()) == "cosmos":
        try:
            return int(os.getenv("COSMOS_REASONER_TIMEOUT_MS", "4000"))
        except (TypeError, ValueError):
            return 4000
    try:
        return int(os.getenv("REASONER_TIMEOUT_MS", "2500"))
    except (TypeError, ValueError):
        return 2500


def _cache_ttl_ms() -> int:
    try:
        return int(os.getenv("REASONER_CACHE_TTL_MS", "10000"))
    except (TypeError, ValueError):
        return 10000


def _error_backoff_ms() -> int:
    """Minimum wait after a Gemini 503 / error / json_parse_error before retrying."""
    try:
        return max(0, int(os.getenv("REASONER_ERROR_BACKOFF_MS", "15000")))
    except (TypeError, ValueError):
        return 15000


def _max_sessions() -> int:
    try:
        return int(os.getenv("REASONER_MAX_SESSIONS", "64"))
    except (TypeError, ValueError):
        return 64


def _max_image_side() -> int:
    try:
        return int(os.getenv("REASONER_MAX_IMAGE_SIDE", "512"))
    except (TypeError, ValueError):
        return 512


def _now_ms() -> int:
    return int(time.time() * 1000)


# -- per-session cache + non-blocking executor --------------------------------

_LOCK = threading.RLock()
_CACHE: Dict[str, Dict[str, Any]] = {}      # session -> {"response": dict, "ts": ms}
_LAST_RUN_MS: Dict[str, int] = {}
_LAST_ERROR_MS: Dict[str, int] = {}         # session -> last failure timestamp (ms)
_INFLIGHT: set = set()
_LAST_STATUS: Dict[str, Any] = {"status": "idle", "ts": 0}
_EXECUTOR: Optional[ThreadPoolExecutor] = None
_ADAPTER_STATE: Dict[str, Any] = {}         # mode -> built adapter dict
# Shadow-compare state: single-flight + cosmos-paced, so a slow shadow endpoint
# can never pile up threads. `thread` is kept only so tests can join it.
_SHADOW_STATE: Dict[str, Any] = {
    "inflight": False, "last_ms": 0, "runs": 0, "failures": 0,
    "last": {}, "thread": None,
}

# Failure statuses that should not overwrite a previously successful cached result.
_TERMINAL_FAILURES: frozenset = frozenset(
    {"schema_error", "json_parse_error", "error", "timeout", "unavailable"}
)


def _executor() -> ThreadPoolExecutor:
    global _EXECUTOR
    if _EXECUTOR is None:
        workers = 1
        try:
            workers = max(1, int(os.getenv("REASONER_MAX_WORKERS", "1")))
        except (TypeError, ValueError):
            workers = 1
        _EXECUTOR = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="vlm-reasoner")
    return _EXECUTOR


def _sweep(now_ms: int) -> None:
    ttl = max(_cache_ttl_ms(), _min_interval_ms()) * 4
    for sid in [s for s, v in list(_CACHE.items()) if now_ms - v.get("ts", now_ms) > ttl]:
        _CACHE.pop(sid, None)
        _LAST_RUN_MS.pop(sid, None)
        _LAST_ERROR_MS.pop(sid, None)
    # bound active sessions
    while len(_CACHE) > _max_sessions():
        oldest = min(_CACHE.items(), key=lambda kv: kv[1].get("ts", 0))[0]
        _CACHE.pop(oldest, None)
        _LAST_RUN_MS.pop(oldest, None)
        _LAST_ERROR_MS.pop(oldest, None)


def get_cached_draft(session_id: Optional[str], max_age_ms: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """Return the freshest cached ReasonResponse for a session, or None."""
    sid = session_id or "__default__"
    horizon = max_age_ms if max_age_ms is not None else _cache_ttl_ms()
    with _LOCK:
        entry = _CACHE.get(sid)
        if entry and (_now_ms() - entry["ts"]) <= horizon:
            return dict(entry["response"])
    return None


def reset() -> None:
    """Clear caches + state (tests / shutdown)."""
    with _LOCK:
        _CACHE.clear()
        _LAST_RUN_MS.clear()
        _LAST_ERROR_MS.clear()
        _INFLIGHT.clear()
        _LAST_STATUS.update(status="idle", ts=0)
        _SHADOW_STATE.update(inflight=False, last_ms=0, runs=0, failures=0,
                             last={}, thread=None)
    global _ADAPTER_STATE
    _ADAPTER_STATE = {}
    try:
        cosmos_reasoner.reset_probe_cache()
    except Exception:  # noqa: BLE001 -- reset must never raise
        pass


# -- public: non-blocking trigger used by /detect -----------------------------

def maybe_trigger(session_id: Optional[str], *, frame_b64: Optional[str],
                  highest_level: str, deterministic_risks: List[Dict[str, Any]],
                  entities: Optional[List[Dict[str, Any]]] = None,
                  scene_graph: Optional[Dict[str, Any]] = None,
                  tracks: Optional[List[Dict[str, Any]]] = None,
                  frame_id: Optional[str] = None,
                  force_reason: bool = False) -> Tuple[Optional[Dict[str, Any]], str]:
    """Maybe kick an async VLM reason; return (cached_draft_or_None, status).

    NEVER blocks: it submits work to a bounded executor and returns the most
    recent cached draft immediately. status is one of:
      disabled | not_triggered | throttled | triggered | cached | cached_and_triggered
      | timeout | error | schema_error | json_parse_error
    """
    if not enabled():
        return None, "disabled"
    sid = session_id or "__default__"
    now = _now_ms()
    should = _LEVEL.get((highest_level or "GREEN").upper(), 0) >= _LEVEL.get(trigger_level(), 2)
    with _LOCK:
        _sweep(now)
        draft = None
        entry = _CACHE.get(sid)
        if entry and (now - entry["ts"]) <= _cache_ttl_ms():
            draft = dict(entry["response"])
            draft["_cached_at_ms"] = entry["ts"]
            draft["_cache_age_ms"] = now - entry["ts"]
        cached_status = _cached_reasoner_status(draft)
        if not should:
            return draft, (cached_status if draft else "not_triggered")
        if draft and _is_terminal_failure_status(cached_status) and not force_reason:
            return draft, cached_status
        last = _LAST_RUN_MS.get(sid, 0)
        if sid in _INFLIGHT or (now - last) < _min_interval_ms():
            return draft, (cached_status if draft else "throttled")
        # Error backoff: after a Gemini failure, do not immediately retry.
        err_last = _LAST_ERROR_MS.get(sid, 0)
        if (now - err_last) < _error_backoff_ms():
            return draft, (cached_status if draft else "throttled")
        # trigger
        _LAST_RUN_MS[sid] = now
        _INFLIGHT.add(sid)
    req = {
        "session_id": sid, "frame_id": frame_id, "frame_b64": frame_b64,
        "entities": entities or [], "tracks": tracks or [],
        "scene_graph": scene_graph or {}, "deterministic_risks": deterministic_risks or [],
    }
    try:
        _executor().submit(_run_and_cache, sid, req)
    except Exception as exc:  # noqa: BLE001 -- executor refusal must never break /detect
        with _LOCK:
            _INFLIGHT.discard(sid)
        log.warning("vlm: could not submit reason job: %s", exc)
        return draft, (cached_status if draft else "error")
    return draft, ("cached_and_triggered" if draft else "triggered")


def _is_terminal_failure_status(status: Optional[str]) -> bool:
    return status in _TERMINAL_FAILURES


def _cached_reasoner_status(draft: Optional[Dict[str, Any]]) -> str:
    if not draft:
        return "cached"
    status = draft.get("reasoner_status")
    if status in {"ok", "ready", "completed"}:
        return "cached"
    if isinstance(status, str) and status:
        return status
    return "cached"


def _cache_terminal_response(sid: str, resp: Dict[str, Any]) -> None:
    status = resp.get("reasoner_status", "ok")
    with _LOCK:
        now = _now_ms()
        _LAST_STATUS.update(status=status, ts=now)
        if status in _TERMINAL_FAILURES:
            # Record the error timestamp for backoff.
            _LAST_ERROR_MS[sid] = now
            # If a previous successful result exists, keep it -- do not overwrite
            # with a failure so deterministic scene_risks stay linked.
            existing = _CACHE.get(sid)
            if (existing is not None
                    and existing.get("response", {}).get("reasoner_status")
                    not in _TERMINAL_FAILURES):
                log.info(
                    "vlm_failure_not_overwriting_last_good session_id=%s status=%s",
                    sid, status,
                )
                return
        _CACHE[sid] = {"response": resp, "ts": now}


def _run_and_cache(sid: str, req: Dict[str, Any]) -> None:
    log.info("vlm_job_started", extra={"session_id": sid, "frame_id": req.get("frame_id")})
    timeout_s = max(0.05, _timeout_ms() / 1000.0)
    try:
        # Use a one-shot worker so the background /detect orchestration can impose
        # the same hard deadline as /reason without blocking the bounded trigger pool.
        ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vlm-reason-timeout")
        fut = ex.submit(reason_sync, req)
        try:
            resp = fut.result(timeout=timeout_s)
        except FutureTimeout:
            log.warning("vlm_timeout", extra={"session_id": sid, "frame_id": req.get("frame_id")})
            resp = ReasonResponse(
                reasoner_status="timeout", reasoner_model=_model_id(),
                session_id=sid, frame_id=req.get("frame_id"),
                error=f"timeout after {timeout_s}s",
            ).enforce_draft_contract().model_dump()
            fut.cancel()
        finally:
            ex.shutdown(wait=False, cancel_futures=True)
        _cache_terminal_response(sid, resp)
        log.info("vlm_result_stored", extra={
            "session_id": sid, "frame_id": req.get("frame_id"),
            "reasoner_status": resp.get("reasoner_status"),
        })
    except Exception as exc:  # noqa: BLE001 -- background must never crash the worker
        log.warning("vlm_error", extra={"session_id": sid, "frame_id": req.get("frame_id")}, exc_info=True)
        resp = ReasonResponse(
            reasoner_status="error", reasoner_model=_model_id(),
            session_id=sid, frame_id=req.get("frame_id"),
            error=f"{type(exc).__name__}: {exc}",
        ).enforce_draft_contract().model_dump()
        _cache_terminal_response(sid, resp)
    finally:
        with _LOCK:
            _INFLIGHT.discard(sid)


# -- public: the /reason endpoint paths ---------------------------------------

def reason_sync(payload: Any) -> Dict[str, Any]:
    """Run the reasoner for one request and ALWAYS return a strict response dict.

    Never raises. Blocking (the caller imposes the timeout). Used directly by
    the background trigger and (via to_thread) by reason_async / POST /reason.
    """
    t0 = time.perf_counter()
    req = payload if isinstance(payload, ReasonRequest) else ReasonRequest(**(payload or {}))
    base = dict(reasoner_model=_model_id(), request_id=req.request_id,
                session_id=req.session_id, frame_id=req.frame_id)

    if not enabled():
        return _finish(ReasonResponse(reasoner_status="disabled", **base), t0)

    m = mode()
    try:
        if m == "mock":
            resp = _mock_reason(req)
        elif m == "gemini":
            resp = _gemini_reason(req)
        elif m == "cosmos":
            resp = _cosmos_reason(req)
        elif m == "disabled":
            resp = ReasonResponse(reasoner_status="disabled", **base)
        else:
            resp = ReasonResponse(
                reasoner_status="unavailable",
                error=f"unknown or removed REASONER_MODE={m}",
            )
    except Exception as exc:  # noqa: BLE001
        log.warning("vlm: reason failed: %s", exc)
        resp = ReasonResponse(reasoner_status="error", error=f"{type(exc).__name__}: {exc}")

    # Shadow compare (REASONER_SHADOW=cosmos): fire-and-forget on a daemon
    # thread with zero added latency; the live Gemini result below is returned
    # untouched and a shadow failure can never reach this request path.
    if m == "gemini" and shadow_mode() == "cosmos":
        _maybe_launch_shadow(req, resp, t0)

    for k, v in base.items():
        setattr(resp, k, getattr(resp, k, None) or v)
    return _finish(resp, t0)


def _finish(resp: ReasonResponse, t0: float) -> Dict[str, Any]:
    resp.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return resp.enforce_draft_contract().model_dump()


async def reason_async(payload: Any) -> Dict[str, Any]:
    """Async wrapper for POST /reason with a hard timeout -> reasoner_status=timeout."""
    timeout_s = max(0.05, _timeout_ms() / 1000.0)
    req = payload if isinstance(payload, dict) else {}
    try:
        return await asyncio.wait_for(asyncio.to_thread(reason_sync, payload), timeout_s)
    except asyncio.TimeoutError:
        resp = ReasonResponse(
            reasoner_status="timeout", reasoner_model=_model_id(),
            request_id=req.get("request_id"), session_id=req.get("session_id"),
            frame_id=req.get("frame_id"), error=f"timeout after {timeout_s}s")
        return resp.enforce_draft_contract().model_dump()
    except Exception as exc:  # noqa: BLE001
        resp = ReasonResponse(reasoner_status="error", reasoner_model=_model_id(),
                              error=f"{type(exc).__name__}: {exc}")
        return resp.enforce_draft_contract().model_dump()


# -- mock reasoner (no weights; deterministic; for tests + CPU integration) ----

def _mock_reason(req: ReasonRequest) -> ReasonResponse:
    """Synthesize a plausible AI draft from the deterministic risks.

    This is NOT a fake-success of the real model -- it is an explicit, labelled
    mock path (reasoner_model='mock') so the app can wire the full /reason
    contract before a GPU/Gemini deployment exists.
    """
    risks: List[VlmRisk] = []
    for i, dr in enumerate(req.deterministic_risks):
        hz = str(dr.get("hazard_type", "unknown"))
        ctrls = dr.get("recommended_controls") or controls.controls_for(hz)
        from .risk_schema import Control as _C
        risks.append(VlmRisk(
            risk_id=f"vlm_{dr.get('risk_id', 'risk_%d' % i)}",
            involved_track_ids=list(dr.get("involved_track_ids", []) or []),
            hazard_type=hz, risk_state=str(dr.get("risk_state", "latent")),
            trigger_condition=("May become active under a trigger (movement/contact)."
                               if dr.get("risk_state") == "latent" else "Active now."),
            risk_level=str(dr.get("risk_level", "GREEN")),
            severity=int(dr.get("severity", 1)), likelihood=int(dr.get("likelihood", 1)),
            risk_score=int(dr.get("risk_score", 1)),
            reason=f"VLM draft (mock) explaining deterministic hazard '{hz}'.",
            visual_evidence=[hz],
            recommended_controls=[_C(**c) if isinstance(c, dict) else c for c in ctrls],
            recommended_action=(dr.get("recommended_action")
                                or (ctrls[0]["action"] if ctrls and isinstance(ctrls[0], dict) else None)),
            confidence=0.6,
        ))
    labels = [str(e.get("label")) for e in req.entities][:8]
    summary = (f"Mock VLM scene summary: {len(req.entities)} object(s)"
               + (f" ({', '.join(labels)})" if labels else "")
               + f"; {len(risks)} deterministic candidate(s) explained.")
    return ReasonResponse(reasoner_status="ok", reasoner_model="mock",
                          scene_summary=summary, risks=risks)


# -- box-decision vision reasoner (provider-parameterized) --------------------

# Short letter IDs assigned to YOLO box candidates for the reasoner
_BOX_LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


class _ReasonerProvider(NamedTuple):
    """Everything the shared box-decision pipeline needs from a VLM provider.

    One code path, N providers: candidate selection, anchors, privacy blur,
    annotated-frame rendering, the prompt, JSON extraction, and the response
    mapping are shared; only these hooks differ per provider.
    """

    name: str                       # mode key; also risk_id prefix + memory `source` stamp
    display: str                    # human-readable name used in error text
    model_id: Callable[[], str]
    max_box_candidates: Callable[[], int]
    # exception type mapped to reasoner_status="unavailable"
    unavailable_exc: "type[BaseException]"
    unavailable_error_prefix: str   # e.g. "gemini 503"


def _provider(name: str) -> _ReasonerProvider:
    """Return the provider hooks for a box-decision mode. Raises KeyError for
    modes that have no box-decision provider (callers dispatch before this)."""
    if name == "gemini":
        return _ReasonerProvider(
            name="gemini",
            display="Gemini",
            model_id=gemini_reasoner.model_id,
            max_box_candidates=gemini_reasoner.max_box_candidates,
            unavailable_exc=gemini_reasoner.GeminiUnavailableError,
            unavailable_error_prefix="gemini 503",
        )
    if name == "cosmos":
        return _ReasonerProvider(
            name="cosmos",
            display="Cosmos",
            model_id=cosmos_reasoner.model_id,
            max_box_candidates=cosmos_reasoner.max_box_candidates,
            unavailable_exc=cosmos_reasoner.CosmosUnavailableError,
            unavailable_error_prefix="cosmos unavailable",
        )
    raise KeyError(f"no box-decision provider for mode {name!r}")


def _select_candidate_entities(
    entities: List[Dict[str, Any]],
    deterministic_risks: List[Dict[str, Any]],
    limit: int,
) -> List[Dict[str, Any]]:
    """Return up to `limit` candidate YOLO entities ordered by HSE priority.

    Priority (highest first):
      1. Entities already linked to deterministic risks.
      2. People / vehicles / PPE objects.
      3. Objects near image boundaries (edge ≤ 10 % of frame dimension).
      4. All remaining entities by descending detection confidence.
    """
    if not entities:
        return []

    # Collect entity IDs that have a deterministic risk link.
    linked_ids: set = set()
    for r in (deterministic_risks or []):
        if not isinstance(r, dict):
            continue
        for tid in (r.get("involved_track_ids") or []):
            linked_ids.add(str(tid))
        eid = r.get("linked_entity_id") or r.get("entity_id")
        if eid:
            linked_ids.add(str(eid))

    hse_labels = {
        "person", "worker", "forklift", "vehicle", "truck", "car",
        "helmet", "hardhat", "vest", "ppe", "pedestrian",
    }

    def _entity_id(e: Dict[str, Any], idx: int) -> str:
        return str(
            e.get("track_id") or e.get("id") or e.get("entity_id")
            or e.get("detection_id") or f"entity_{idx}"
        )

    def _near_edge(bbox: Any) -> bool:
        if not isinstance(bbox, dict):
            return False
        x, y = bbox.get("x", 0.5), bbox.get("y", 0.5)
        w, h = bbox.get("w", 0.0), bbox.get("h", 0.0)
        edge = 0.10
        return (x < edge or y < edge or (x + w) > (1.0 - edge) or (y + h) > (1.0 - edge))

    def _priority(item: tuple) -> tuple:
        idx, e = item
        eid = _entity_id(e, idx)
        label = str(
            e.get("semantic_label") or e.get("display_label")
            or e.get("label") or e.get("class_name") or ""
        ).lower()
        bbox = e.get("bbox") or {}
        conf = float(e.get("confidence") or 0.0)
        is_linked = eid in linked_ids
        is_hse = any(h in label for h in hse_labels)
        is_edge = _near_edge(bbox)
        # Lower tuple = higher priority (used for stable ascending sort + reversal)
        return (0 if is_linked else 1, 0 if is_hse else 1, 0 if is_edge else 1, -conf)

    ranked = sorted(enumerate(entities), key=_priority)
    return [e for _, e in ranked[:limit]]


def _build_box_decision_anchors(
    entities: List[Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Assign short letter IDs (A, B, C…) to candidate entities.

    Returns a list of {"box_id": "A", "entity_id": "...", "label": "..."}.
    """
    anchors = []
    for i, e in enumerate(entities):
        if i >= len(_BOX_LABELS):
            break
        if not isinstance(e, dict):
            continue
        box_id = _BOX_LABELS[i]
        label = str(
            e.get("semantic_label") or e.get("display_label")
            or e.get("label") or e.get("class_name") or "object"
        ).strip() or "object"
        entity_id = str(
            e.get("track_id") or e.get("id") or e.get("entity_id")
            or e.get("detection_id") or f"entity_{i}"
        )
        anchors.append({"box_id": box_id, "entity_id": entity_id, "label": label[:50]})
    return anchors


def _render_annotated_reasoner_frame(
    image: Any,
    entities: List[Dict[str, Any]],
    anchors: List[Dict[str, str]],
) -> Any:
    """Draw YOLO box labels (A, B, C…) on a copy of `image` for Gemini reasoning.

    The annotated image is only for Gemini reasoning — it is not saved, logged,
    or returned to the app. Returns the original image unchanged on any error.
    """
    if image is None or not anchors:
        return image
    try:
        from PIL import ImageDraw, ImageFont

        # Build entity_id → bbox mapping for quick lookup
        id_to_entity: Dict[str, Dict[str, Any]] = {}
        for e in entities:
            if not isinstance(e, dict):
                continue
            eid = str(
                e.get("track_id") or e.get("id") or e.get("entity_id")
                or e.get("detection_id") or ""
            )
            if eid:
                id_to_entity[eid] = e

        # Work on a copy so we don't mutate the original.
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)
        w_img, h_img = annotated.size
        try:
            font = ImageFont.load_default()
        except Exception:  # noqa: BLE001
            font = None

        for anchor in anchors:
            eid = anchor.get("entity_id", "")
            box_id = anchor.get("box_id", "?")
            entity = id_to_entity.get(eid)
            if not entity:
                continue
            bbox = entity.get("bbox") or {}
            if not isinstance(bbox, dict):
                continue
            x = float(bbox.get("x", 0.0))
            y = float(bbox.get("y", 0.0))
            bw = float(bbox.get("w", 0.0))
            bh = float(bbox.get("h", 0.0))
            if bw <= 0 or bh <= 0:
                continue
            # Convert normalized coords to pixel coords.
            px0 = int(x * w_img)
            py0 = int(y * h_img)
            px1 = int((x + bw) * w_img)
            py1 = int((y + bh) * h_img)
            draw.rectangle([px0, py0, px1, py1], outline="white", width=2)
            label_text = box_id
            # Draw label background + text.
            tx, ty = px0 + 2, py0 + 2
            if font:
                draw.text((tx, ty), label_text, fill="white", font=font)
            else:
                draw.text((tx, ty), label_text, fill="white")

        return annotated
    except Exception as exc:  # noqa: BLE001
        log.warning("vlm: annotated frame render failed: %s", exc)
        return image


def _gemini_data_to_reason_response(
    data: Dict[str, Any],
    req: ReasonRequest,
    anchors: List[Dict[str, str]],
    *,
    model_id: Optional[str] = None,
    provider_name: str = "gemini",
    apply_side_effects: bool = True,
) -> ReasonResponse:
    """Map box-decision data (GeminiBoxDecisionResponse shape — shared by all
    providers) → ReasonResponse via anchor lookup.

    `model_id`/`provider_name` label the output (defaults keep the historical
    Gemini stamps). `apply_side_effects=False` skips the semantic-memory and
    primary-risk-focus writes — required for shadow comparisons, which must
    never mutate live per-session state.
    """
    reasoner_model_id = model_id if model_id is not None else gemini_reasoner.model_id()
    gem = GeminiBoxDecisionResponse.model_validate(data)

    # Build box_id → anchor mapping for entity resolution.
    box_id_to_anchor = {a["box_id"]: a for a in anchors}
    valid_box_ids = set(box_id_to_anchor.keys())

    # Import risk matrix here to avoid circular at module level.
    from .risk_matrix import get_matrix
    matrix = get_matrix()

    # Build a lookup from anchor entity_id → original entity dict so we can
    # retrieve track_id / detection_id for semantic memory updates.
    entity_id_to_entity: Dict[str, Dict[str, Any]] = {}
    for e in (req.entities or []):
        if not isinstance(e, dict):
            continue
        eid = str(
            e.get("track_id") or e.get("id") or e.get("entity_id")
            or e.get("detection_id") or ""
        )
        if eid:
            entity_id_to_entity[eid] = e

    sem_min_conf = semantic_memory.min_confidence()

    risks: List[VlmRisk] = []
    frame_or_session = req.frame_id or req.session_id or "frame"
    for i, bd in enumerate(gem.box_updates):
        # Silently skip any box_id the model hallucinated outside our anchor set.
        if bd.box_id not in valid_box_ids:
            log.debug("%s: unknown box_id=%r skipped (valid=%s)",
                      provider_name, bd.box_id, sorted(valid_box_ids))
            continue
        anchor = box_id_to_anchor[bd.box_id]
        evaluated = matrix.evaluate(bd.severity, bd.likelihood)
        level = evaluated["risk_level"]
        risk_score = evaluated["risk_score"]
        risk_state = "active" if level in ("YELLOW", "ORANGE", "RED") else "latent"
        evidence = [bd.evidence_code] if bd.evidence_code else []
        risks.append(VlmRisk(
            risk_id=f"{provider_name}_{frame_or_session}_{i}",
            hazard_type=bd.hazard_type,
            risk_level=level,
            risk_score=risk_score,
            severity=bd.severity,
            likelihood=bd.likelihood,
            risk_state=risk_state,
            evidence=evidence,
            visual_evidence=evidence,
            involved_track_ids=[anchor["entity_id"]],
            linked_entity_id=anchor["entity_id"],
            confidence=float(bd.confidence or 0.0),
            produced_by="vlm_reasoner",
            reasoner_model=reasoner_model_id,
            reasoner_status="ok",
            requires_human_review=True,
            should_alert=False,
        ))

        # Update semantic memory when a semantic_label is provided and the box
        # maps to a real known anchor entity. (Skipped for shadow comparisons.)
        if (apply_side_effects and bd.semantic_label
                and bd.confidence >= sem_min_conf and req.session_id):
            entity = entity_id_to_entity.get(anchor["entity_id"])
            if entity is not None:
                semantic_memory.update(
                    req.session_id,
                    track_id=entity.get("track_id"),
                    detection_id=entity.get("detection_id"),
                    entity_id=(entity.get("entity_id") or entity.get("id")),
                    semantic_label=bd.semantic_label,
                    confidence=float(bd.confidence or 0.0),
                    source=provider_name,
                )

        # Update primary risk focus when risk_role=="primary" and conditions are met.
        # risk_role=="context" -> do not create a primary focus entry.
        # risk_role=="uncertain" or None -> do nothing.
        # (Skipped for shadow comparisons.)
        if (
            apply_side_effects
            and bd.risk_role == "primary"
            and level in ("YELLOW", "ORANGE", "RED")
            and req.session_id
        ):
            entity = entity_id_to_entity.get(anchor["entity_id"])
            if entity is not None:
                primary_risk_focus.update(
                    req.session_id,
                    hazard_type=bd.hazard_type,
                    risk_level=level,
                    confidence=float(bd.confidence or 0.0),
                    track_id=entity.get("track_id"),
                    detection_id=entity.get("detection_id"),
                    source=provider_name,
                )

    return ReasonResponse(
        reasoner_status="ok",
        reasoner_model=reasoner_model_id,
        risks=risks,
        uncertain_items=list(gem.uncertain_box_ids or []),
        session_id=req.session_id,
        frame_id=req.frame_id,
        request_id=req.request_id,
    )


def _gemini_reason(req: ReasonRequest) -> ReasonResponse:
    return _box_decision_reason(req, _provider("gemini"))


def _cosmos_reason(req: ReasonRequest) -> ReasonResponse:
    return _box_decision_reason(req, _provider("cosmos"))


def _box_decision_reason(req: ReasonRequest, provider: _ReasonerProvider, *,
                         apply_side_effects: bool = True) -> ReasonResponse:
    """Provider-parameterized body of the box-decision pipeline.

    One code path for every provider: candidate selection, anchors, privacy
    blur, annotated-frame rendering, the shared prompt, JSON extraction, and
    the ReasonResponse mapping are identical; only adapter["generate"], the
    model id/labels, and the unavailable-exception type come from `provider`.
    `apply_side_effects=False` (shadow comparisons) suppresses semantic-memory
    and primary-risk-focus writes.
    """
    adapter = _get_adapter(provider.name)
    if not adapter["available"]:
        return ReasonResponse(reasoner_status="unavailable",
                              error=adapter.get("error", f"{provider.display} adapter unavailable"))

    # Select candidate boxes (priority-ordered, capped).
    limit = provider.max_box_candidates()
    candidates = _select_candidate_entities(req.entities or [], req.deterministic_risks or [], limit)
    anchors = _build_box_decision_anchors(candidates)

    # Build base frame (decoded + blurred for privacy).
    base_image = _decode_blurred(req)

    # Render annotated frame with A/B/C box labels for the model.
    annotated_image = _render_annotated_reasoner_frame(base_image, candidates, anchors)

    prompt = _build_box_decision_prompt(req, anchors)
    try:
        log.info("%s_generate_started", provider.name,
                 extra={"session_id": req.session_id, "frame_id": req.frame_id})
        raw = adapter["generate"](prompt, annotated_image)
        log.info("%s_generate_completed", provider.name,
                 extra={"session_id": req.session_id, "frame_id": req.frame_id})
    except provider.unavailable_exc as exc:
        # Service unavailable (e.g. HTTP 503 / endpoint down), not a JSON parse failure.
        return ReasonResponse(reasoner_status="unavailable",
                              error=f"{provider.unavailable_error_prefix}: {exc}")
    except Exception as exc:  # noqa: BLE001
        return ReasonResponse(reasoner_status="error", error=f"{provider.name} generate: {exc}")
    try:
        # Adapter may return a pre-validated dict (GeminiBoxDecisionResponse.model_dump())
        # or a raw string for legacy/fallback paths.
        if isinstance(raw, dict):
            data = raw
        else:
            data = _extract_json(raw)

        if data is None:
            log.warning(
                "%s_json_parse_failed session_id=%s frame_id=%s raw_excerpt=%r",
                provider.name, req.session_id, req.frame_id, (raw or "")[:400],
            )
            return ReasonResponse(reasoner_status="json_parse_error",
                                  error=f"{provider.display} did not return valid JSON",
                                  scene_summary="", risks=[], uncertain_items=[])

        return _gemini_data_to_reason_response(
            data, req, anchors,
            model_id=provider.model_id(),
            provider_name=provider.name,
            apply_side_effects=apply_side_effects,
        )
    except ValidationError as exc:
        log.warning("%s_schema_failed", provider.name,
                    extra={"session_id": req.session_id, "frame_id": req.frame_id})
        return ReasonResponse(reasoner_status="schema_error", error=f"schema: {exc}")
    except Exception as exc:  # noqa: BLE001
        return ReasonResponse(reasoner_status="error",
                              error=f"{provider.name} map: {type(exc).__name__}: {exc}")


# -- shadow compare (REASONER_SHADOW=cosmos) ----------------------------------

def _maybe_launch_shadow(req: ReasonRequest, live_resp: ReasonResponse, t0: float) -> None:
    """Fire-and-forget Cosmos shadow run for a completed live Gemini reason.

    Single-flight and paced by the cosmos min-interval so a slow endpoint can
    never pile up threads. Snapshots the live result before returning; never
    raises and never blocks -- thread spawn is the only cost on the live path.
    """
    claimed = False
    try:
        now = _now_ms()
        with _LOCK:
            if _SHADOW_STATE["inflight"]:
                return
            if (now - _SHADOW_STATE["last_ms"]) < _min_interval_ms("cosmos"):
                return
            _SHADOW_STATE["inflight"] = True
            _SHADOW_STATE["last_ms"] = now
            claimed = True
        live = {
            "status": live_resp.reasoner_status,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "risks": [r.model_dump() for r in live_resp.risks],
        }
        t = threading.Thread(target=_shadow_compare, args=(req, live),
                             name="vlm-shadow-cosmos", daemon=True)
        with _LOCK:
            _SHADOW_STATE["thread"] = t
        t.start()
    except Exception as exc:  # noqa: BLE001 -- shadow must never break the live path
        if claimed:
            with _LOCK:
                _SHADOW_STATE["inflight"] = False
        log.warning("vlm: shadow launch failed (swallowed): %s", exc)


def _shadow_compare(req: ReasonRequest, live: Dict[str, Any]) -> None:
    """Run the Cosmos provider on the SAME request with side effects suppressed,
    then log both results, both latencies, and a scene_risks diff. The live
    response was already returned to the caller; nothing here can alter it.
    Never raises (daemon thread)."""
    t0 = time.perf_counter()
    status, err = "error", None
    shadow_risks: List[Dict[str, Any]] = []
    try:
        resp = _box_decision_reason(req, _provider("cosmos"), apply_side_effects=False)
        status, err = resp.reasoner_status, resp.error
        shadow_risks = [r.model_dump() for r in resp.risks]
    except Exception as exc:  # noqa: BLE001 -- shadow failures are swallowed
        err = f"{type(exc).__name__}: {exc}"
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    try:
        payload = {
            "event": "reasoner_shadow_compare",
            "session_id": req.session_id,
            "frame_id": req.frame_id,
            "live_provider": "gemini",
            "live_model": gemini_reasoner.model_id(),
            "live_status": live.get("status"),
            "live_latency_ms": live.get("latency_ms"),
            "shadow_provider": "cosmos",
            "shadow_model": cosmos_reasoner.model_id(),
            "shadow_status": status,
            "shadow_latency_ms": latency_ms,
            "shadow_error": (str(err)[:200] if err else None),
            "scene_risks_diff": _scene_risks_diff(live.get("risks") or [], shadow_risks),
        }
        log.info("reasoner_shadow_compare %s", json.dumps(payload, default=str))
        with _LOCK:
            _SHADOW_STATE["runs"] += 1
            if status != "ok":
                _SHADOW_STATE["failures"] += 1
            _SHADOW_STATE["last"] = {"status": status, "latency_ms": latency_ms,
                                     "ts": _now_ms()}
    except Exception as exc:  # noqa: BLE001
        log.warning("vlm: shadow compare logging failed (swallowed): %s", exc)
    finally:
        with _LOCK:
            _SHADOW_STATE["inflight"] = False


def _scene_risks_diff(live_risks: List[Dict[str, Any]],
                      shadow_risks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compact recall-oriented diff of two draft risk lists, keyed by
    (hazard_type, linked_entity_id): hazards only one side flagged, plus boxes
    both flagged where the assigned risk level disagrees."""
    def _key(r: Dict[str, Any]) -> Tuple[str, str]:
        return (str(r.get("hazard_type")), str(r.get("linked_entity_id")))

    live_map = {_key(r): r for r in live_risks if isinstance(r, dict)}
    shadow_map = {_key(r): r for r in shadow_risks if isinstance(r, dict)}
    both = live_map.keys() & shadow_map.keys()
    return {
        "live_count": len(live_risks),
        "shadow_count": len(shadow_risks),
        "match_count": len(both),
        "only_live": sorted("%s@%s" % k for k in live_map.keys() - shadow_map.keys()),
        "only_shadow": sorted("%s@%s" % k for k in shadow_map.keys() - live_map.keys()),
        "level_mismatch": sorted(
            "%s@%s:%s->%s" % (k[0], k[1], live_map[k].get("risk_level"),
                              shadow_map[k].get("risk_level"))
            for k in both
            if live_map[k].get("risk_level") != shadow_map[k].get("risk_level")),
    }


def _build_box_decision_prompt(req: ReasonRequest, anchors: List[Dict[str, str]]) -> str:
    """Build the box-decision prompt shared by every provider (Gemini, Cosmos).

    anchors is the list of {box_id, entity_id, label}. GeminiBoxDecisionResponse
    is the shared box-decision schema, not a Gemini-only contract.
    """
    from .risk_matrix import get_matrix
    from .gemini_reasoner import GeminiBoxDecisionResponse

    # Compact anchor list for the prompt (box_id + label only; no entity_id/coords).
    prompt_anchors = [{"box_id": a["box_id"], "label": a["label"]} for a in anchors]

    # Source risk matrix bands from the configured matrix so the prompt always matches.
    matrix = get_matrix()
    max_updates = GeminiBoxDecisionResponse.model_fields["box_updates"].metadata
    # Extract the max_length from the Annotated metadata if available, else use schema default.
    try:
        import annotated_types
        max_box = next((m.max_length for m in max_updates
                        if isinstance(m, annotated_types.MaxLen)), 4)
    except Exception:  # noqa: BLE001
        max_box = 4
    band_lines = "\n".join(
        f"{b['min']}-{b['max']} {b['level']}" for b in matrix.bands
    )

    return (
        "You are an HSE box risk classifier.\n"
        "The image contains YOLO boxes labeled with short IDs such as A, B, C.\n"
        "Return ONLY valid JSON matching the schema.\n"
        "Your job:\n"
        "- choose which existing YOLO boxes should change risk color\n"
        "- assign hazard_type\n"
        "- assign severity 1-5\n"
        "- assign likelihood 1-5\n"
        "- assign confidence 0-1\n"
        "- assign evidence_code\n"
        "Rules:\n"
        "- Use only visible evidence in the current image.\n"
        "- Use only box IDs shown in detected_box_anchors.\n"
        "- Do not output coordinates.\n"
        "- Do not output bbox.\n"
        "- Do not output class IDs.\n"
        "- Do not create new boxes.\n"
        "- Do not explain in sentences.\n"
        f"- If no clear risk exists, return box_updates=[].\n"
        f"- Max {max_box} box_updates.\n"
        "- Prefer no risk over guessing.\n"
        "semantic_label rules:\n"
        "- For each box_update, optionally include semantic_label only when object "
        "identity is visually clear.\n"
        "- semantic_label must be a short object noun phrase only (e.g. 'plant pot', "
        "'office chair', 'metal cabinet').\n"
        "- Do not include risk words such as danger, hazardous, unsafe, risk, yellow, "
        "red, edge, falling.\n"
        "- Do not invent a label if uncertain; omit the field instead.\n"
        "- semantic_label belongs only to an existing box_id; do not create new boxes.\n"
        "risk_role rules:\n"
        "- For each risky box, optionally assign risk_role to identify its role in the risk.\n"
        "- risk_role='primary': the box is the DIRECT object creating the visible risk.\n"
        "  Examples: cup/plant pot/bottle at the edge = primary.\n"
        "- risk_role='context': support/background object not directly causing the risk.\n"
        "  Examples: table/shelf holding the primary object = context.\n"
        "  Examples: nearby chair/wall/floor unless they have their own risk = context.\n"
        "- risk_role='uncertain': cannot determine role with confidence.\n"
        "- Only mark a context object risky if it independently creates its own visible risk.\n"
        "- Prefer uncertain over guessing; omit risk_role entirely if you cannot decide.\n"
        "- If this box is a context box and you know which primary box it supports, set "
        "context_for_box_id to that box's letter ID.\n"
        "Risk matrix:\n"
        "risk_score = severity * likelihood\n"
        + band_lines + "\n"
        "Detected box anchors:\n"
        + json.dumps(prompt_anchors, default=str, separators=(",", ":"))
    )


# Back-compat name (kept for tests + external callers that import it directly).
_build_gemini_prompt = _build_box_decision_prompt


def _decode_blurred(req: ReasonRequest):
    """Decode frame_b64 and blur persons before the model sees it (privacy)."""
    if not req.frame_b64:
        return None
    try:
        from PIL import Image
        raw = base64.b64decode(req.frame_b64)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        side = _max_image_side()
        if max(img.size) > side:
            img.thumbnail((side, side))
        # Privacy egress guard (B8): no un-blurred frame may reach the VLM.
        if privacy.blur_enabled():
            img, _blurred = privacy.sanitize_for_egress(img, req.entities)
        return img
    except Exception as exc:  # noqa: BLE001
        log.warning("vlm: frame decode/blur failed: %s", exc)
        return None


def _get_adapter(m: str) -> Dict[str, Any]:
    """Lazily build/cache a generate() callable for the mode. Never raises."""
    with _LOCK:
        st = _ADAPTER_STATE.get(m)
        if st is not None:
            return st
    st = _build_adapter(m)
    with _LOCK:
        # An unavailable COSMOS adapter is not cached: the endpoint may still be
        # cold-starting on RunPod, and cosmos_reasoner throttles its own probe
        # (COSMOS_PROBE_TTL_MS), so rebuilding is cheap and self-healing.
        # Gemini caching semantics are unchanged.
        if not (m == "cosmos" and not st.get("available")):
            _ADAPTER_STATE[m] = st
    return st


def _build_adapter(m: str) -> Dict[str, Any]:
    """Build the adapter for the given mode. Gemini + Cosmos; other modes are unavailable."""
    if m == "gemini":
        return gemini_reasoner.build_adapter()
    if m == "cosmos":
        return cosmos_reasoner.build_adapter()
    return {
        "available": False,
        "error": f"REASONER_MODE={m} is not available in live vision reasoner",
        "generate": None,
        "model_id": _model_id(),
        "diagnostics": {},
    }


# -- reusable raw-JSON generation (temporal perception layer) -----------------

def generate_json(prompt: str, *, frame_b64: Optional[str] = None,
                  entities: Optional[List[Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
    """Run the configured VLM on (prompt, optional frame) and return parsed JSON.

    Reuses the same lazy adapter + the privacy blur in _decode_blurred, so no
    un-blurred frame ever reaches the model. Returns None in mock mode, when the
    model/deps are unavailable, or when the model does not emit valid JSON. Never
    raises -- callers degrade on None. This is the shared bridge the temporal
    perception layer (scene_context / semantic_corrections) uses so it does not
    duplicate model loading.
    """
    m = mode()
    if m == "mock" or not enabled():
        return None
    adapter = _get_adapter(m)
    if not adapter.get("available"):
        return None
    req = ReasonRequest(frame_b64=frame_b64, entities=entities or [])
    image = _decode_blurred(req)
    try:
        raw = adapter["generate"](prompt, image)
    except Exception as exc:  # noqa: BLE001
        log.warning("vlm: generate_json failed: %s", exc)
        return None
    if isinstance(raw, dict):
        return raw
    return _extract_json(raw)


def adapter_available() -> bool:
    """True when the live box-decision adapter (Gemini or Cosmos) is available.

    Returns False in mock/disabled modes, when GEMINI_API_KEY is missing
    (gemini), or when the Cosmos endpoint is unset/unreachable (cosmos).
    Never raises.
    """
    m = mode()
    if not enabled() or m not in ("gemini", "cosmos"):
        return False
    try:
        return bool(_get_adapter(m).get("available"))
    except Exception:  # noqa: BLE001
        return False


# -- status (for /debug/state) ------------------------------------------------

def status_snapshot() -> Dict[str, Any]:
    with _LOCK:
        active = len(_CACHE)
        last = dict(_LAST_STATUS)
    m = mode()
    if m == "gemini":
        backend = "google_genai"
    elif m == "cosmos":
        backend = "openai_compatible"
    else:
        backend = m
    snap: Dict[str, Any] = {
        "enabled": enabled(),
        "mode": m,
        "model_id": _model_id(),
        "serve_backend": backend,
        "trigger_level": trigger_level(),
        "min_interval_ms": _min_interval_ms(),
        "timeout_ms": _timeout_ms(),
        "cache_ttl_ms": _cache_ttl_ms(),
        "max_image_side": _max_image_side(),
        "privacy_blur_enabled": privacy.blur_enabled(),
        "active_sessions": active,
        "last_status": last,
        "shadow": shadow_mode() or "off",
    }
    if shadow_mode():
        with _LOCK:
            snap["shadow_stats"] = {
                "runs": _SHADOW_STATE["runs"],
                "failures": _SHADOW_STATE["failures"],
                "last": dict(_SHADOW_STATE["last"]),
            }
    if m == "gemini":
        cfg = gemini_reasoner.config()
        snap.update({
            "gemini_max_output_tokens": cfg["max_output_tokens"],
            "gemini_temperature": cfg["temperature"],
            "gemini_max_detected_labels": cfg["max_detected_labels"],
        })
    elif m == "cosmos":
        cfg = cosmos_reasoner.config()
        snap.update({
            "cosmos_base_url_set": cfg["base_url_set"],
            "cosmos_max_output_tokens": cfg["max_output_tokens"],
            "cosmos_temperature": cfg["temperature"],
            "cosmos_http_timeout_ms": cfg["http_timeout_ms"],
        })
    return snap


# -- JSON extraction helpers --------------------------------------------------

def _json_candidates(s: str) -> List[str]:
    """Return balanced ``{...}`` substrings in order, respecting strings/escapes.

    Unlike a naive ``find('{')`` / ``rfind('}')`` span (which breaks when the
    model emits more than one object or trailing prose), this walks the text with
    a brace-depth counter and skips braces inside string literals.
    """
    out: List[str] = []
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start != -1:
                    out.append(s[start:i + 1])
                    start = -1
    return out


def _strip_code_fences(s: str) -> str:
    """Return the body of the first ``` fenced block, else the input unchanged."""
    if "```" not in s:
        return s
    for body in s.split("```")[1:]:
        body = body.strip()
        if not body:
            continue
        # drop an optional leading language tag (e.g. ```json\n{...})
        nl = body.find("\n")
        if nl != -1 and "{" not in body[:nl] and " " not in body[:nl].strip():
            body = body[nl + 1:]
        if "{" in body:
            return body
    return s


def _extract_json(raw: Any) -> Optional[Dict[str, Any]]:
    """Best-effort parse of model output into a JSON object.

    Order: direct parse -> first markdown-fenced block -> balanced-brace
    candidate scan. Tolerates code fences, prose before/after the JSON, and
    multiple or nested objects. Prefers a candidate with the expected top-level
    keys. Returns None only when no balanced object parses.
    """
    if not raw:
        return None
    s = (raw if isinstance(raw, str) else str(raw)).strip()
    if not s:
        return None

    def _as_obj(text: str) -> Optional[Dict[str, Any]]:
        try:
            val = json.loads(text)
        except (ValueError, TypeError):
            return None
        return val if isinstance(val, dict) else None

    # 1) plain JSON object
    obj = _as_obj(s)
    if obj is not None:
        return obj
    # 2) first markdown-fenced block (```json ... ``` or ``` ... ```)
    fenced = _strip_code_fences(s)
    if fenced is not s:
        obj = _as_obj(fenced.strip())
        if obj is not None:
            return obj
    # 3) balanced-brace candidates (handles prose / multiple / nested objects)
    candidates = _json_candidates(fenced) or _json_candidates(s)
    parsed = [o for o in (_as_obj(c) for c in candidates) if o is not None]
    if not parsed:
        return None
    for o in parsed:
        if "box_updates" in o or "scene_summary" in o or "risks" in o or "scene_context" in o:
            return o
    return parsed[0]
