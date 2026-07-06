"""
agentic_cpu/tools/audit_tools.py -- build audit-finding structures (draft only).
"""

from __future__ import annotations

from typing import Any, Dict, List

from ..knowledge import standards_tools


def build_finding(hazard: Dict[str, Any], company_profile: Dict[str, Any]) -> Dict[str, Any]:
    """One DRAFT audit finding from a hazard + profile. Standards references are
    resolved deterministically; when a hazard cannot be mapped the finding is
    marked reference_status='needs_human_verification' instead of asserting a clause."""
    ht = str(hazard.get("hazard_type", "unknown"))
    level = str(hazard.get("risk_level", "GREEN"))
    grade = {"RED": "major", "ORANGE": "major", "YELLOW": "minor"}.get(level, "observation")
    refs = standards_tools.lookup_references(
        ht,
        frameworks=company_profile.get("regulatory_frameworks"),
        country=company_profile.get("country"),
    )
    return {
        "title": f"Observed hazard: {ht.replace('_', ' ')}",
        "description": (f"A '{ht}' condition ({level}) was observed by the vision "
                        f"system and should be assessed by a competent person."),
        "nonconformity_grade": grade,
        "standard_references": refs,
        "reference_status": standards_tools.reference_status_for(refs),
        "objective_evidence": (f"Vision detection: {ht}, risk_level={level}, "
                               f"score={hazard.get('risk_score', 1)} "
                               f"(no raw imagery stored)."),
        "recommended_direction": [c.get("action") for c in
                                  (hazard.get("recommended_controls") or [])][:3],
    }


def summarize_findings(findings: List[Dict[str, Any]]) -> str:
    majors = sum(1 for f in findings if f.get("nonconformity_grade") == "major")
    minors = sum(1 for f in findings if f.get("nonconformity_grade") == "minor")
    return f"{len(findings)} draft finding(s): {majors} major, {minors} minor."
