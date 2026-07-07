"""
agentic_cpu/adapters/sms_presets.py -- CompanySmsProfile presets ("reality check").

Encodes a couple of realistic target SMS shapes as `CompanySmsProfile` presets and
lets you validate the deterministic mapping against them (severity/category map,
required-field coverage, output style). This is how we find out, BEFORE building a
real filing integration, which required fields the current draft can and cannot
fill -- and therefore whether real filing is an API push or an export.

IMPORTANT: these presets are ILLUSTRATIVE, structured from publicly-known HSE/SMS
conventions -- NOT a proprietary vendor schema. The first *real* pilot target
(open decision) becomes its own confirmed preset; until then these exercise the
adapter and surface field gaps. Deterministic mapping only; Qwen still touches
free-text wording exclusively, after mapping.
"""

from __future__ import annotations

from typing import Any, Dict, List

from .sms_formatter import CompanySmsProfile, map_to_sms, required_fields_status

# name -> CompanySmsProfile field dict.
_PRESETS: Dict[str, Dict[str, Any]] = {
    # A generic incident-management SMS (severity S1-S4, formal narrative).
    "generic_incident_v1": {
        "system_name": "generic_incident_sms",
        "severity_scale": {
            "GREEN": {"code": "S1", "label": "Low"},
            "YELLOW": {"code": "S2", "label": "Medium"},
            "ORANGE": {"code": "S3", "label": "High"},
            "RED": {"code": "S4", "label": "Critical"},
        },
        "category_map": {
            "person_forklift_proximity": "vehicle_pedestrian",
            "person_vehicle_proximity": "vehicle_pedestrian",
            "fire": "fire", "smoke": "fire", "blocked_exit": "emergency_egress",
            "spill_slip": "slips_trips", "object_near_edge": "housekeeping",
            "electrical_exposed": "electrical",
            "ppe_missing_hardhat": "ppe", "ppe_missing_vest": "ppe", "ppe_missing_gloves": "ppe",
        },
        "required_fields": ["title", "description", "severity", "category",
                            "location", "reported_by"],
        "output_style": "formal",
    },
    # A construction HSE register (numeric 1-5 severity, bulleted actions).
    "construction_hse_register_v1": {
        "system_name": "construction_hse_register",
        "severity_scale": {
            "GREEN": {"code": "1", "label": "Trivial"},
            "YELLOW": {"code": "2", "label": "Minor"},
            "ORANGE": {"code": "4", "label": "Major"},
            "RED": {"code": "5", "label": "Critical"},
        },
        "category_map": {
            "working_at_height_ladder": "work_at_height", "scaffold_proximity": "work_at_height",
            "open_hole_fall": "work_at_height", "suspended_load_overhead": "lifting",
            "electrical_exposed": "electrical", "person_forklift_proximity": "plant_transport",
            "person_vehicle_proximity": "plant_transport", "spill_slip": "housekeeping",
            "object_near_edge": "housekeeping",
            "ppe_missing_hardhat": "ppe", "ppe_missing_vest": "ppe",
        },
        "required_fields": ["title", "description", "severity", "category",
                            "zone", "immediate_action", "responsible_person"],
        "output_style": "bulleted",
    },
}


def list_presets() -> List[str]:
    return sorted(_PRESETS)


def get_preset(name: str) -> CompanySmsProfile:
    """Return the CompanySmsProfile for a preset name (KeyError if unknown)."""
    return CompanySmsProfile(**_PRESETS[name])


def validate_preset(name: str, draft: Dict[str, Any]) -> Dict[str, Any]:
    """Map a canonical draft through a preset and report what mapped + what's
    missing. Use to sanity-check a target SMS shape against a real draft."""
    profile = get_preset(name)
    record = map_to_sms(draft, profile)
    status = required_fields_status(draft, profile)
    return {
        "preset": name,
        "system_name": profile.system_name,
        "severity": record["severity"],
        "category": record["category"],
        "record_type": record["record_type"],
        "required_fields": status["required_fields"],
        "missing_required_fields": status["missing_required_fields"],
        "requires_human_approval": record["requires_human_approval"],
    }
