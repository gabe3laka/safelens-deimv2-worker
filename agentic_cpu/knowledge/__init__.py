"""
agentic_cpu/knowledge/ -- deterministic HSE standards reference maps.

CPU-only, dependency-free JSON lookup used to GROUND agent drafts with structured
standards references (ISO 45001 clauses, NEBOSH topic areas, UAE public HSE regs)
instead of "to verify" placeholders.

v1 is a deterministic local lookup: NO web research and NO reproduction of any
copyrighted ISO / NEBOSH text. Each entry stores only a clause/topic number, a
short factual title, a plain-language intent (authored here), a source pointer,
and a confidence score. Every reference is advisory and, on a miss, the caller
marks the field `reference_status="needs_human_verification"`.
"""

from __future__ import annotations

from .standards_tools import lookup_references, reference_status_for

__all__ = ["lookup_references", "reference_status_for"]
