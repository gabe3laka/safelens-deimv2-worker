"""
agentic_cpu/tools/llm_rewrite_tools.py -- constrained free-text rewriting.

Qwen (the CPU text/instruct model) may polish the WORDING of a draft's free-text
fields using the grounded context pack -- and nothing else. It may never touch
risk scoring, categories, IDs, alert state, approval state, provenance, or source
links.

Guarantees:
  * Whitelist-only: the caller passes `allowed_fields`; a value at any path NOT in
    that whitelist is never sent to or written by the model.
  * Protected-name backstop: even inside the whitelist, a field whose leaf name is
    a protected key (risk_score, severity, bbox, track_id, ...) is refused.
  * Type-preserving: a rewrite is applied only when the model returns the same
    type (str -> str, list[str] -> list[str]) and it is non-empty.
  * Failure-safe: any error (no provider, bad JSON, network) returns the draft
    UNCHANGED. In mock mode the model response carries none of the field paths, so
    the rewrite is a natural no-op.
"""

from __future__ import annotations

import copy
import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from .. import config, llm

log = logging.getLogger("safelens-vision-worker.agentic.llm_rewrite")

# Leaf field names that must NEVER be rewritten, even if a caller mistakenly
# whitelists them. Mirrors the reviewer's protected set.
PROTECTED_FIELD_NAMES = frozenset({
    "risk_score", "risk_level", "severity", "likelihood", "score",
    "initial", "residual", "bbox", "track_id", "involved_track_ids",
    "should_alert", "alert_status", "status", "requires_human_approval",
    "requires_human_review", "approved_by", "provenance", "source",
    "action_id", "action_type", "schema_version", "detect_response_id",
    "frame_id", "vision_session_id", "class_id", "confidence",
    "standard_references", "reference_status", "nonconformity_grade",
    "disclaimer",
})

# Per action_type, the free-text field paths Qwen is allowed to rewrite. A `[]`
# segment iterates one list level. Deliberately conservative: narrative/summary/
# notes/description wording only -- never risk numbers, controls, or references.
FREE_TEXT_FIELDS: Dict[str, List[str]] = {
    "incident_create": ["preview.summary", "payload.narrative"],
    "risk_assessment_approve": ["preview.summary", "payload.notes"],
    "audit_finding_send": ["preview.summary", "payload.summary",
                           "payload.findings[].description", "payload.notes"],
    "capa_create": ["preview.summary", "payload.notes",
                    "payload.capa.verification_method",
                    "payload.capa.root_cause_hypotheses[]"],
    "training_record_create": ["preview.summary", "payload.notes"],
    "dataset_candidate_approve": ["preview.summary"],
}


def allowed_fields_for(action_type: str) -> List[str]:
    return list(FREE_TEXT_FIELDS.get(action_type, ["preview.summary"]))


# -- path helpers -------------------------------------------------------------

def _tokens(pattern: str) -> List[Tuple[str, Optional[str]]]:
    toks: List[Tuple[str, Optional[str]]] = []
    for part in pattern.split("."):
        if part.endswith("[]"):
            toks.append(("key", part[:-2]))
            toks.append(("list", None))
        else:
            toks.append(("key", part))
    return toks


def _collect(obj: Any, toks: List[Tuple[str, Optional[str]]],
             prefix: Optional[List[Any]] = None) -> List[Tuple[List[Any], Any]]:
    prefix = prefix or []
    if not toks:
        return [(prefix, obj)]
    (kind, name), rest = toks[0], toks[1:]
    out: List[Tuple[List[Any], Any]] = []
    if kind == "key":
        if isinstance(obj, dict) and name in obj:
            out += _collect(obj[name], rest, prefix + [name])
    elif kind == "list" and isinstance(obj, list):
        for i, item in enumerate(obj):
            out += _collect(item, rest, prefix + [i])
    return out


def _pathstr(path: List[Any]) -> str:
    return ".".join(str(p) for p in path)


def _assign(obj: Any, path: List[Any], value: Any) -> bool:
    cur = obj
    for p in path[:-1]:
        cur = cur[p]
    cur[path[-1]] = value
    return True


def _is_rewritable(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return bool(value) and all(isinstance(v, str) for v in value)
    return False


def _same_shape(original: Any, new: Any) -> bool:
    if isinstance(original, str):
        return isinstance(new, str) and bool(new.strip())
    if isinstance(original, list):
        return isinstance(new, list) and bool(new) and all(isinstance(v, str) and v.strip() for v in new)
    return False


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object from model text (tolerates prose / ``` fences)."""
    if not text:
        return None
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:  # noqa: BLE001
        pass
    depth, start = 0, -1
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                try:
                    obj = json.loads(text[start:i + 1])
                    if isinstance(obj, dict):
                        return obj
                except Exception:  # noqa: BLE001
                    start = -1
    return None


# -- prompt -------------------------------------------------------------------

_SYSTEM = (
    "You are an HSE (health, safety & environment) report editor. You improve ONLY "
    "the wording of the draft text fields you are given, using the provided context. "
    "Hard rules: do NOT change or invent any numbers, risk scores, severity, "
    "likelihood, categories, IDs, dates, or standards clauses; do NOT add legal or "
    "compliance claims that are not supported by the provided references; keep each "
    "field's meaning and keep it concise and professional. Return ONLY a JSON object "
    "mapping each given field path to its improved text (a string, or a list of "
    "strings if the input was a list). Include a path only if you actually improved it."
)


def _build_prompt(action_type: str, fields: Dict[str, Any]) -> str:
    return json.dumps({
        "task": "rewrite_free_text_fields",
        "action_type": action_type,
        "fields_to_rewrite": fields,
        "return_format": "JSON object: {field_path: improved_text}",
    }, ensure_ascii=False)


# -- public API ---------------------------------------------------------------

def rewrite_draft_fields(draft: Dict[str, Any], context_pack: Optional[Dict[str, Any]],
                         allowed_fields: List[str]) -> Dict[str, Any]:
    """Return a copy of `draft` with ONLY whitelisted free-text fields possibly
    rewritten by the configured LLM. Protected fields are never changed. Returns
    the draft unchanged on any error or when the provider is mock/unconfigured."""
    result = copy.deepcopy(draft) if isinstance(draft, dict) else draft
    if not isinstance(result, dict) or not allowed_fields:
        return result
    # Only spend an LLM call when a real text provider is configured; mock is a
    # deterministic no-op (its response carries none of the field paths anyway).
    if config.llm_provider() == "mock":
        return result
    try:
        # Expand the whitelist to concrete (path, value) pairs of rewritable text.
        concrete: List[Tuple[List[Any], Any]] = []
        for pattern in allowed_fields:
            for path, value in _collect(result, _tokens(pattern)):
                if not path or path[-1] in PROTECTED_FIELD_NAMES:
                    continue
                if _is_rewritable(value):
                    concrete.append((path, value))
        if not concrete:
            return result

        fields = {_pathstr(p): v for p, v in concrete}
        raw = llm.complete(_build_prompt(str(draft.get("action_type", "")), fields),
                           system=_SYSTEM, context=context_pack or {})
        updates = _extract_json_object(raw)
        if not updates:
            return result

        applied: List[str] = []
        by_key = {_pathstr(p): (p, v) for p, v in concrete}
        for key, new_val in updates.items():
            entry = by_key.get(key)
            if entry is None:                      # not whitelisted -> ignore
                continue
            path, original = entry
            if path[-1] in PROTECTED_FIELD_NAMES:  # backstop
                continue
            if not _same_shape(original, new_val):
                continue
            if _assign(result, path, new_val):
                applied.append(key)

        if applied:
            result["llm_rewrite"] = {
                "provider": config.llm_provider(),
                "model": config.llm_model(),
                "applied_fields": applied,
            }
        return result
    except Exception as exc:  # noqa: BLE001 -- rewriting must never break a draft
        log.warning("llm_rewrite: rewrite failed (%s); keeping deterministic draft", exc)
        return copy.deepcopy(draft) if isinstance(draft, dict) else draft


def rewrite_for_action(draft: Dict[str, Any], action_type: str,
                       context_pack: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Convenience: rewrite using the free-text field whitelist for action_type."""
    return rewrite_draft_fields(draft, context_pack, allowed_fields_for(action_type))
