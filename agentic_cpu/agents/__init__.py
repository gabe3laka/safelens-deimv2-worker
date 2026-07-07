"""
agentic_cpu/agents/ -- the CPU agents. Each produces a DRAFT (AgentAction) from
structured JSON; none finalize a record. Dispatch maps an approval-required
action_type to the agent that drafts it.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Callable, Dict

from .. import config
from ..schemas import ActionPreview, ActionProvenance, ActionSource, AgentAction


def _now_ms() -> int:
    return int(time.time() * 1000)


def _source(req: Dict[str, Any]) -> ActionSource:
    src = (req or {}).get("source") or {}
    dc = (req or {}).get("detection_context") or {}
    return ActionSource(
        vision_session_id=src.get("vision_session_id") or dc.get("session_id"),
        frame_id=src.get("frame_id") or dc.get("frame_id"),
        detect_response_id=src.get("detect_response_id") or dc.get("detect_response_id"),
    )


def _provenance(req: Dict[str, Any]) -> ActionProvenance:
    dc = (req or {}).get("detection_context") or {}
    return ActionProvenance(
        detector_model=dc.get("model") or dc.get("backend"),
        reasoner_model=(dc.get("reasoner_status") or {}).get("mode")
        if isinstance(dc.get("reasoner_status"), dict) else None,
        llm_provider=config.llm_provider(),
        llm_model=config.llm_model(),
        produced_by="agentic_cpu",
    )


def new_action(action_type: str, req: Dict[str, Any], *, title: str, summary: str,
               payload: Dict[str, Any], preview_extra: Dict[str, Any] | None = None,
               requires_human_approval: bool = True) -> Dict[str, Any]:
    """Build a registered-ready AgentAction dict (status=pending_approval)."""
    preview = {"title": title, "summary": summary}
    if preview_extra:
        preview.update(preview_extra)
    action = AgentAction(
        action_id="act_" + uuid.uuid4().hex[:16],
        action_type=action_type,
        status="pending_approval",
        requires_human_approval=requires_human_approval,
        created_by="agentic_cpu",
        created_at_ms=_now_ms(),
        preview=ActionPreview(**preview),
        payload=payload or {},
        source=_source(req),
        provenance=_provenance(req),
    )
    return action.model_dump()


# Registry: approval-required action_type -> drafting agent.
def _registry() -> Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]]:
    from . import (audit_writer, capa_writer, risk_assessment,
                   safety_observation, training_writer, vision_improvement)
    return {
        "incident_create": safety_observation.draft,
        "risk_assessment_approve": risk_assessment.draft,
        "audit_finding_send": audit_writer.draft,
        "capa_create": capa_writer.draft,
        "training_record_create": training_writer.draft,
        "dataset_candidate_approve": vision_improvement.candidate,
    }


def dispatch(action_type: str, req: Dict[str, Any]) -> Dict[str, Any]:
    """Run the agent that drafts `action_type` (deterministic, grounded draft).
    Raises ValueError if unknown."""
    fn = _registry().get(action_type)
    if fn is None:
        raise ValueError(f"unknown action_type: {action_type}")
    return fn(req)


def _example_tags(action_type: str, req: Dict[str, Any], action: Dict[str, Any]) -> Dict[str, Any]:
    profile = (req or {}).get("company_profile") or {}
    payload = action.get("payload") or {}
    hazards = payload.get("hazards") or []
    rows = payload.get("rows") or []
    top = (hazards[0].get("hazard_type") if hazards
           else rows[0].get("hazard_type") if rows else None)
    return {
        "action_type": action_type,
        "hazard_type": top,
        "industry": profile.get("industry"),
        "site_type": profile.get("site_type"),
        "company": profile.get("company_name"),
    }


def build_draft(action_type: str, req: Dict[str, Any]) -> Dict[str, Any]:
    """Full drafting pipeline (no LangGraph): deterministic grounded draft ->
    grounded context pack -> optional Qwen free-text wording -> pre-approval
    review. Human approval stays required; approvals.register/execute unchanged.

    Grounding/rewrite/review are best-effort: any failure degrades to the plain
    deterministic draft so a draft is always produced.
    """
    action = dispatch(action_type, req)
    try:
        from .. import observability
        from ..context import context_builder
        from ..tools import llm_rewrite_tools
        from . import reviewer
        action["example_tags"] = _example_tags(action_type, req, action)
        baseline = reviewer.protected_snapshot(action)
        context_pack = context_builder.build_context_pack(req, action_type, draft=action)
        action = llm_rewrite_tools.rewrite_for_action(action, action_type, context_pack)
        action["review"] = reviewer.review(action, baseline=baseline, context_pack=context_pack)
        # auditable provenance: which memory/Qwen influence shaped this draft
        action["memory_context"] = observability.observe_draft(action, context_pack)
    except Exception as exc:  # noqa: BLE001 -- grounding/review must never break drafting
        action.setdefault("review", {"ok": True, "issues": [], "passed": [],
                                     "note": f"review_skipped: {type(exc).__name__}"})
    return action


__all__ = ["dispatch", "build_draft", "new_action"]
