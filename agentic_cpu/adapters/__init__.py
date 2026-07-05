"""
agentic_cpu/adapters/ -- map canonical agent drafts into external formats.

v1 ships the company SMS (Safety Management System) formatter: it takes a
canonical draft (AgentAction shape) and a CompanySmsProfile and produces a record
in that company's reporting format via DETERMINISTIC mapping (severity scale,
category map, required fields, output style). Free-text wording is polished by
Qwen ONLY after the deterministic mapping, and never changes severity/category/
IDs/approval state.
"""

from __future__ import annotations

from .sms_formatter import (
    CompanySmsProfile,
    from_company_profile,
    map_to_sms,
    polish_sms_free_text,
    required_fields_status,
    sms_free_text_fields,
)

__all__ = [
    "CompanySmsProfile",
    "from_company_profile",
    "map_to_sms",
    "polish_sms_free_text",
    "required_fields_status",
    "sms_free_text_fields",
]
