"""
agentic_cpu/eval/ -- offline evaluation harness for the drafting pipeline.

Runs a small golden set of (request, action_type) cases through `build_draft` and
measures the properties we must never regress:
  * risk fields never move  -- protected values match the pure deterministic draft
  * reviewer pass rate       -- every draft passes the pre-approval checklist
  * grounded references      -- assessed hazards carry standards refs (or are marked)
  * no raw "to verify"       -- placeholders never leak

CPU-only, mock LLM, offline. This is the guard that proves memory/Qwen changes
*help* (or at least never hurt the invariants) before they are trusted.
"""

from __future__ import annotations

from .run_eval import load_cases, run

__all__ = ["load_cases", "run"]
