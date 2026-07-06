"""
agentic_cpu/memory/ -- retrieval memory for the CPU agents.

v1 ships `approved_examples`: a store of HUMAN-APPROVED draft examples only, used
to ground Qwen with real, accepted wording. Only executed/approved actions are
stored; nothing is written on draft. Memory backend is the MVP default and is NOT
durable across restarts -- persist externally in production.
"""

from __future__ import annotations

from . import approved_examples

__all__ = ["approved_examples"]
