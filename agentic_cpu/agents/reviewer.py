"""
agentic_cpu/agents/reviewer.py -- pre-approval self-review of a draft.

Runs AFTER the deterministic draft (+ optional Qwen wording pass) and BEFORE
approvals.register. It is a checklist gate, not an approver: it never finalizes an
action and never removes the human approval requirement. It:

  * flags raw "to verify" placeholders (the structured reference_status marker is
    the only acceptable "unverified" signal),
  * checks the required company-SMS fields can be filled,
  * checks each assessed hazard carries standards references OR is marked
    needs_human_verification,
  * ENFORCES that severity / likelihood / risk score (and other protected fields)
    are byte-for-byte unchanged from the deterministic baseline -- restoring them
    from the baseline if anything drifted,
  * checks the disclaimer is present,
  * checks human approval is still required for serious action types,
  * flags unsupported legal / compliance claims.

The review report is attached to the action for the human approver; a failed
check surfaces to the human, it does not silently drop the draft.
"""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, List, Optional, Tuple

from ..adapters import sms_formatter
from ..schemas import APPROVAL_REQUIRED_ACTIONS

# Protected value-bearing field names compared against the deterministic baseline.
_PROTECTED = frozenset({
    "risk_score", "risk_level", "severity", "likelihood", "score",
    "should_alert", "alert_status", "involved_track_ids", "track_id",
    "bbox", "initial", "residual", "requires_human_approval", "status",
    "action_type", "provenance", "source",
})

# Free-text claims that assert legal/compliance conclusions we cannot support.
_LEGAL_CLAIM_MARKERS = (
    "is illegal", "violates the law", "breaks the law", "criminal offense",
    "criminal offence", "guaranteed compliant", "certified compliant",
    "fully compliant with all", "meets all legal requirements",
    "legally binding", "we certify", "this certifies", "prosecutable",
)


def _now_ms() -> int:
    return int(time.time() * 1000)


# -- protected-field snapshot / restore ---------------------------------------

def _collect_protected(obj: Any, prefix: Tuple[Any, ...] = ()) -> Dict[Tuple[Any, ...], Any]:
    out: Dict[Tuple[Any, ...], Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = prefix + (k,)
            if k in _PROTECTED:
                out[p] = copy.deepcopy(v)
            out.update(_collect_protected(v, p))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(_collect_protected(v, prefix + (i,)))
    return out


def protected_snapshot(action: Dict[str, Any]) -> Dict[Tuple[Any, ...], Any]:
    """Snapshot every protected field (by path) for later comparison."""
    return _collect_protected(action or {})


def _get(obj: Any, path: Tuple[Any, ...]) -> Any:
    cur = obj
    for p in path:
        cur = cur[p]
    return cur


def _set(obj: Any, path: Tuple[Any, ...], value: Any) -> bool:
    cur = obj
    for p in path[:-1]:
        cur = cur[p]
    cur[path[-1]] = value
    return True


# -- individual checks --------------------------------------------------------

def _iter_strings(obj: Any):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _iter_strings(v)


def _check_to_verify(action: Dict[str, Any]) -> Optional[str]:
    for s in _iter_strings(action.get("payload", {})):
        if "to verify" in s.lower():
            return f"raw 'to verify' placeholder found ({s[:60]!r}); use reference_status instead"
    for s in _iter_strings(action.get("preview", {})):
        if "to verify" in s.lower():
            return f"raw 'to verify' placeholder in preview ({s[:60]!r})"
    return None


def _check_references(action: Dict[str, Any]) -> Optional[str]:
    payload = action.get("payload") or {}
    rows = (payload.get("rows") or []) + (payload.get("findings") or [])
    ungrounded = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        has_refs = bool(row.get("standard_references"))
        marked = row.get("reference_status") == "needs_human_verification"
        if not has_refs and not marked:
            ungrounded += 1
    if ungrounded:
        return f"{ungrounded} assessed item(s) have neither standards references nor a needs_human_verification marker"
    return None


def _check_disclaimer(action: Dict[str, Any]) -> Optional[str]:
    disc = (action.get("payload") or {}).get("disclaimer")
    if not (isinstance(disc, str) and disc.strip()):
        return "draft is missing a disclaimer"
    return None


def _check_human_approval(action: Dict[str, Any]) -> Optional[str]:
    at = action.get("action_type")
    if at in APPROVAL_REQUIRED_ACTIONS:
        if not action.get("requires_human_approval"):
            return f"serious action '{at}' must set requires_human_approval=true"
        if action.get("status") != "pending_approval":
            return f"serious action '{at}' must be status=pending_approval before approval (got {action.get('status')!r})"
    return None


def _check_legal_claims(action: Dict[str, Any]) -> Optional[str]:
    for s in _iter_strings(action.get("payload", {})):
        low = s.lower()
        for marker in _LEGAL_CLAIM_MARKERS:
            if marker in low:
                return f"unsupported legal/compliance claim: {marker!r}"
    return None


def _check_sms_fields(action: Dict[str, Any],
                      sms_profile: Optional[sms_formatter.CompanySmsProfile]) -> Optional[str]:
    if sms_profile is None:
        return None
    status = sms_formatter.required_fields_status(action, sms_profile)
    if not status["ok"]:
        return f"missing required SMS field(s): {status['missing_required_fields']}"
    return None


def _sms_profile_from_pack(context_pack: Optional[Dict[str, Any]]
                           ) -> Optional[sms_formatter.CompanySmsProfile]:
    if not context_pack:
        return None
    data = context_pack.get("company_sms_profile")
    if not isinstance(data, dict):
        return None
    try:
        return sms_formatter.CompanySmsProfile(**data)
    except Exception:  # noqa: BLE001
        return None


# -- public API ---------------------------------------------------------------

def review(action: Dict[str, Any], *,
           baseline: Optional[Dict[Tuple[Any, ...], Any]] = None,
           context_pack: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Run the pre-approval checklist over `action` (mutating it only to RESTORE
    drifted protected fields from `baseline`). Returns a review report dict."""
    issues: List[Dict[str, Any]] = []
    passed: List[str] = []
    restored: List[str] = []

    def _run(name: str, fn, severity: str = "error") -> None:
        try:
            detail = fn()
        except Exception as exc:  # noqa: BLE001
            detail = f"check crashed: {type(exc).__name__}: {exc}"
        if detail:
            issues.append({"check": name, "severity": severity, "detail": detail})
        else:
            passed.append(name)

    # Hard invariant: protected fields must equal the deterministic baseline.
    if baseline is not None:
        for path, want in baseline.items():
            try:
                got = _get(action, path)
            except Exception:  # noqa: BLE001
                continue
            if got != want:
                _set(action, path, copy.deepcopy(want))
                restored.append(".".join(str(p) for p in path))
        if restored:
            issues.append({"check": "protected_fields_unchanged", "severity": "error",
                           "detail": f"restored drifted protected field(s) from baseline: {restored}"})
        else:
            passed.append("protected_fields_unchanged")

    sms_profile = _sms_profile_from_pack(context_pack)

    _run("no_raw_to_verify", lambda: _check_to_verify(action))
    _run("standards_references_present", lambda: _check_references(action), severity="warning")
    _run("disclaimer_present", lambda: _check_disclaimer(action))
    _run("human_approval_required", lambda: _check_human_approval(action))
    _run("no_unsupported_legal_claims", lambda: _check_legal_claims(action))
    _run("required_sms_fields_present", lambda: _check_sms_fields(action, sms_profile),
         severity="warning")

    errors = [i for i in issues if i["severity"] == "error"]
    return {
        "ok": not errors,
        "passed": passed,
        "issues": issues,
        "restored_protected_fields": restored,
        "reviewed_at_ms": _now_ms(),
        "reviewer": "agentic_cpu.reviewer.v1",
    }
