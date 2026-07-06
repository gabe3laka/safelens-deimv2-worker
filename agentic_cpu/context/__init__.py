"""
agentic_cpu/context/ -- build the grounded context pack for Qwen drafting.

The context pack is the single structured object handed to the CPU text model so
it drafts with the RIGHT information: the detection/risk JSON, site/zone/asset
context, the company SMS profile, deterministic standards references, previously
approved examples, and the output constraints for the specific draft type.
"""

from __future__ import annotations

from .context_builder import build_context_pack

__all__ = ["build_context_pack"]
