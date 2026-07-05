"""
agentic_cpu/adapters/sms_formatter.py -- canonical draft -> company SMS format.

A `CompanySmsProfile` describes one company's Safety Management System reporting
format: how canonical risk bands map to that company's severity scale, how hazard
types map to its categories, which fields are mandatory, and the wording style.

`map_to_sms()` is a DETERMINISTIC transform. It never invents or alters risk
scoring: canonical `risk_score` / `severity` / `likelihood` are copied through
unchanged and the band is only re-LABELLED into the company scale. The output is
always a DRAFT that still requires human approval (never auto-filed). Free-text
wording can be polished afterwards by Qwen via `polish_sms_free_text()`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from ..tools import llm_rewrite_tools

# Canonical band -> default company severity cell.
DEFAULT_SEVERITY_SCALE: Dict[str, Dict[str, str]] = {
    "GREEN": {"code": "S1", "label": "Low"},
    "YELLOW": {"code": "S2", "label": "Medium"},
    "ORANGE": {"code": "S3", "label": "High"},
    "RED": {"code": "S4", "label": "Critical"},
}

# action_type -> default SMS record type.
DEFAULT_RECORD_TYPE: Dict[str, str] = {
    "incident_create": "incident_report",
    "risk_assessment_approve": "risk_assessment",
    "audit_finding_send": "audit_finding",
    "capa_create": "corrective_action",
    "training_record_create": "training_record",
    "dataset_candidate_approve": "improvement_suggestion",
}

# hazard_type -> generic category (a company category_map overrides/extends this).
_GENERIC_CATEGORY: Dict[str, str] = {
    "fire": "fire_safety", "smoke": "fire_safety", "blocked_exit": "fire_safety",
    "person_forklift_proximity": "workplace_transport",
    "person_vehicle_proximity": "workplace_transport",
    "ppe_missing_hardhat": "ppe", "ppe_missing_vest": "ppe", "ppe_missing_gloves": "ppe",
    "working_at_height_ladder": "work_at_height", "scaffold_proximity": "work_at_height",
    "open_hole_fall": "work_at_height", "spill_slip": "slips_trips",
    "object_near_edge": "housekeeping", "electrical_exposed": "electrical",
    "suspended_load_overhead": "lifting", "heat_stress": "occupational_health",
}

_BAND_ORDER = {"GREEN": 0, "YELLOW": 1, "ORANGE": 2, "RED": 3}


class CompanySmsProfile(BaseModel):
    """A company's SMS reporting format (deterministic mapping target)."""

    company_name: Optional[str] = None
    system_name: str = "generic_sms"
    severity_scale: Dict[str, Dict[str, str]] = Field(
        default_factory=lambda: dict(DEFAULT_SEVERITY_SCALE))
    category_map: Dict[str, str] = Field(default_factory=dict)
    record_type_map: Dict[str, str] = Field(default_factory=dict)
    required_fields: List[str] = Field(
        default_factory=lambda: ["title", "description", "severity", "category"])
    output_style: str = "concise"          # concise | formal | bulleted
    date_format: str = "YYYY-MM-DD"
    id_prefix: Optional[str] = None


def from_company_profile(company_profile: Optional[Dict[str, Any]]) -> CompanySmsProfile:
    """Build a CompanySmsProfile from a CompanyProfile dict, honouring an inline
    `sms_profile` override if the operator supplied one."""
    cp = company_profile or {}
    override = cp.get("sms_profile")
    if isinstance(override, dict) and override:
        data = dict(override)
        data.setdefault("company_name", cp.get("company_name"))
        try:
            return CompanySmsProfile(**data)
        except Exception:  # noqa: BLE001 -- fall back to a safe default profile
            pass
    return CompanySmsProfile(company_name=cp.get("company_name"))


def _derive_level(draft: Dict[str, Any]) -> str:
    preview = draft.get("preview") or {}
    payload = draft.get("payload") or {}
    for cand in (preview.get("highest_risk_level"), payload.get("highest_risk_level")):
        if isinstance(cand, str) and cand.upper() in _BAND_ORDER:
            return cand.upper()
    best = "GREEN"
    for row in (payload.get("rows") or []):
        lvl = ((row.get("initial") or {}).get("risk_level") or "GREEN").upper()
        if _BAND_ORDER.get(lvl, 0) > _BAND_ORDER.get(best, 0):
            best = lvl
    for hz in (payload.get("hazards") or []):
        lvl = str(hz.get("risk_level", "GREEN")).upper()
        if _BAND_ORDER.get(lvl, 0) > _BAND_ORDER.get(best, 0):
            best = lvl
    return best


def _derive_hazard(draft: Dict[str, Any]) -> Optional[str]:
    payload = draft.get("payload") or {}
    for hz in (payload.get("hazards") or []):
        if hz.get("hazard_type"):
            return str(hz["hazard_type"])
    for row in (payload.get("rows") or []):
        if row.get("hazard_type"):
            return str(row["hazard_type"])
    for f in (payload.get("findings") or []):
        title = str(f.get("title", ""))
        if title.startswith("Observed hazard:"):
            return title.split(":", 1)[1].strip().replace(" ", "_")
    return None


def _derive_description(draft: Dict[str, Any]) -> str:
    payload = draft.get("payload") or {}
    for key in ("narrative", "summary"):
        if isinstance(payload.get(key), str) and payload[key].strip():
            return payload[key]
    preview = draft.get("preview") or {}
    return str(preview.get("summary", "") or "")


def _severity_cell(profile: CompanySmsProfile, level: str) -> Dict[str, str]:
    scale = profile.severity_scale or DEFAULT_SEVERITY_SCALE
    return dict(scale.get(level) or DEFAULT_SEVERITY_SCALE.get(level, {"code": "S1", "label": "Low"}))


def _category(profile: CompanySmsProfile, hazard_type: Optional[str],
              action_type: str) -> Dict[str, Optional[str]]:
    canonical = hazard_type or action_type
    code = None
    if hazard_type and hazard_type in profile.category_map:
        code = profile.category_map[hazard_type]
    elif hazard_type and hazard_type in _GENERIC_CATEGORY:
        code = _GENERIC_CATEGORY[hazard_type]
    elif action_type in profile.category_map:
        code = profile.category_map[action_type]
    return {"canonical": canonical, "code": code}


def map_to_sms(draft: Dict[str, Any], profile: CompanySmsProfile, *,
               canonical_level: Optional[str] = None,
               hazard_type: Optional[str] = None) -> Dict[str, Any]:
    """Deterministically map a canonical draft into `profile`'s SMS format.

    Copies risk scoring through unchanged (only re-labels the band) and always
    marks the record as a draft pending human approval."""
    draft = draft or {}
    action_type = str(draft.get("action_type", ""))
    preview = draft.get("preview") or {}
    level = (canonical_level or _derive_level(draft)).upper()
    hazard = hazard_type or _derive_hazard(draft)

    record: Dict[str, Any] = {
        "sms_system": profile.system_name,
        "company": profile.company_name,
        "record_type": (profile.record_type_map.get(action_type)
                        or DEFAULT_RECORD_TYPE.get(action_type, "hse_record")),
        "title": preview.get("title", ""),
        "summary": preview.get("summary", ""),
        "free_text": {
            "description": _derive_description(draft),
            "recommended_action": preview.get("recommended_action", ""),
        },
        "severity": {
            "canonical_level": level,
            "code": _severity_cell(profile, level).get("code"),
            "label": _severity_cell(profile, level).get("label"),
            # risk numbers are copied straight through -- never recomputed here
            "risk_score": preview.get("risk_score"),
        },
        "category": _category(profile, hazard, action_type),
        "output_style": profile.output_style,
        # SMS records are NEVER auto-filed; approval stays with the canonical action
        "status": "draft_pending_approval",
        "requires_human_approval": True,
        "provenance": draft.get("provenance"),
        "source": draft.get("source"),
        "canonical_action_id": draft.get("action_id"),
    }
    present = _present_fields(record)
    record["missing_required_fields"] = [f for f in profile.required_fields
                                         if f not in present]
    return record


def _present_fields(record: Dict[str, Any]) -> set:
    """Names considered 'present' for required-field checking."""
    present = set()
    for key, val in record.items():
        if key in ("missing_required_fields",):
            continue
        if val not in (None, "", [], {}):
            present.add(key)
    # nested convenience aliases
    if (record.get("free_text") or {}).get("description"):
        present.add("description")
    if (record.get("severity") or {}).get("label"):
        present.add("severity")
    if (record.get("category") or {}).get("code") or (record.get("category") or {}).get("canonical"):
        present.add("category")
    return present


def required_fields_status(draft: Dict[str, Any], profile: CompanySmsProfile) -> Dict[str, Any]:
    """Which required SMS fields the canonical draft can/can't fill."""
    record = map_to_sms(draft, profile)
    missing = record.get("missing_required_fields", [])
    return {"ok": not missing, "missing_required_fields": missing,
            "required_fields": list(profile.required_fields)}


def sms_free_text_fields() -> List[str]:
    """Free-text paths inside an SMS record that Qwen may polish (wording only)."""
    return ["title", "summary", "free_text.description", "free_text.recommended_action"]


def polish_sms_free_text(sms_record: Dict[str, Any], profile: CompanySmsProfile,
                         context_pack: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Optionally reword the SMS record's free-text fields with Qwen (no-op in
    mock mode; never alters severity/category/IDs/approval)."""
    ctx = dict(context_pack or {})
    ctx.setdefault("output_style", profile.output_style)
    return llm_rewrite_tools.rewrite_draft_fields(sms_record, ctx, sms_free_text_fields())
