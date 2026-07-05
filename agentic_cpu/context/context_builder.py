"""
agentic_cpu/context/context_builder.py -- assemble the Qwen context pack.

build_context_pack() gathers everything the text model needs to draft well:

  1. detection/risk JSON summary        (from the /detect response the app has)
  2. hazards                            (deterministic + scene risks)
  3. site/zone/asset context
  4. company SMS profile                (adapters.sms_formatter)
  5. ISO 45001 / NEBOSH / UAE HSE refs  (knowledge.standards_tools)
  6. previously human-approved examples (memory.approved_examples)
  7. output constraints for the draft type (editable fields, required SMS fields,
     protected fields, disclaimer + approval + reference policy)

Pure CPU, no GPU deps, never raises: on any error it returns a minimal but valid
pack so drafting still proceeds.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from ..adapters import sms_formatter
from ..knowledge import standards_tools
from ..memory import approved_examples
from ..tools import llm_rewrite_tools, vision_tools

log = logging.getLogger("safelens-vision-worker.agentic.context")


def _site_context(profile: Dict[str, Any], site: Dict[str, Any]) -> Dict[str, Any]:
    ctx = {
        "site_type": site.get("site_type") or profile.get("site_type"),
        "zone": site.get("zone"),
        "asset": site.get("asset"),
        "location": site.get("location"),
        "country": site.get("country") or profile.get("country"),
    }
    # carry any additional operator-supplied site keys verbatim
    for k, v in (site or {}).items():
        ctx.setdefault(k, v)
    return {k: v for k, v in ctx.items() if v is not None}


def _output_constraints(action_type: str, sms_profile: sms_formatter.CompanySmsProfile
                        ) -> Dict[str, Any]:
    return {
        "must_require_human_approval": True,
        "must_include_disclaimer": True,
        "no_unsupported_legal_claims": True,
        "editable_free_text_fields": llm_rewrite_tools.allowed_fields_for(action_type),
        "protected_fields": sorted(llm_rewrite_tools.PROTECTED_FIELD_NAMES),
        "required_sms_fields": list(sms_profile.required_fields),
        "reference_policy": ("cite only the provided standards_references; if a hazard "
                             "has none, mark reference_status=needs_human_verification"),
        "output_style": sms_profile.output_style,
    }


def build_context_pack(request: Optional[Dict[str, Any]], action_type: str, *,
                       detection_context: Optional[Dict[str, Any]] = None,
                       company_profile: Optional[Dict[str, Any]] = None,
                       site_context: Optional[Dict[str, Any]] = None,
                       draft: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Build the structured context pack for `action_type`. Never raises."""
    req = request or {}
    dc = detection_context if detection_context is not None else (req.get("detection_context") or {})
    profile = company_profile if company_profile is not None else (req.get("company_profile") or {})
    site = site_context if site_context is not None else (req.get("site_context") or {})

    try:
        hazards = vision_tools.extract_hazards(dc)
        detection_summary = vision_tools.summarize_detection(dc)
        sms_profile = sms_formatter.from_company_profile(profile)
        frameworks = profile.get("regulatory_frameworks")
        country = profile.get("country") or site.get("country")

        # standards references per unique hazard_type
        refs_by_hazard: Dict[str, List[Dict[str, Any]]] = {}
        for h in hazards:
            ht = h.get("hazard_type")
            if ht and ht not in refs_by_hazard:
                refs_by_hazard[ht] = standards_tools.lookup_references(
                    ht, frameworks=frameworks, country=country)

        top_hazard = hazards[0].get("hazard_type") if hazards else None
        examples = approved_examples.retrieve(
            action_type=action_type, hazard_type=top_hazard,
            industry=profile.get("industry"), site_type=profile.get("site_type"),
            company=profile.get("company_name"), limit=3)

        pack: Dict[str, Any] = {
            "action_type": action_type,
            "hazards": hazards,
            "detection_summary": detection_summary,
            "site_context": _site_context(profile, site),
            "company_profile": {
                "company_name": profile.get("company_name"),
                "industry": profile.get("industry"),
                "site_type": profile.get("site_type"),
                "country": country,
                "regulatory_frameworks": frameworks or [],
                "primary_hazards": profile.get("primary_hazards") or [],
            },
            "company_sms_profile": sms_profile.model_dump(),
            "standards_references": refs_by_hazard,
            "approved_examples": examples,
            "output_constraints": _output_constraints(action_type, sms_profile),
            "notes": req.get("notes"),
        }
        if draft is not None:
            pack["draft_preview"] = (draft.get("preview") or {})
        return pack
    except Exception as exc:  # noqa: BLE001 -- context is best-effort
        log.warning("context_builder: build failed (%s); returning minimal pack", exc)
        return {"action_type": action_type, "hazards": [], "standards_references": {},
                "approved_examples": [], "output_constraints": {
                    "must_require_human_approval": True, "must_include_disclaimer": True}}
