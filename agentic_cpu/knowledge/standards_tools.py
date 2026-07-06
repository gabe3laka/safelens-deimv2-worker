"""
agentic_cpu/knowledge/standards_tools.py -- deterministic standards lookup.

Given a hazard_type (and optionally the company's regulatory frameworks + country)
this returns a list of STRUCTURED references drawn from the local JSON maps:

    ISO 45001 clauses  (iso45001_clause_map.json)
    NEBOSH topic areas (nebosh_topic_map.json)
    UAE public HSE regs (uae_hse_public_regs.json)
    hazard -> reference keys + external OSHA/HSE pointers (hazard_to_reference_map.json)

Design rules:
  * Deterministic lookup only -- NO web research in v1.
  * No copyrighted ISO/NEBOSH text: each ref carries a clause/topic number, a
    short factual title, a locally-authored plain-language intent, a source
    pointer, and a confidence score.
  * Never raises: a missing/corrupt map degrades to fewer references.
  * On a miss the caller marks the field reference_status="needs_human_verification".
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

log = logging.getLogger("safelens-vision-worker.agentic.standards")

_DIR = Path(__file__).resolve().parent
_CACHE: Dict[str, Dict[str, Any]] = {}

# Family display names + a stable ordering priority (higher = listed first when
# confidence ties). ISO/external outrank the informational NEBOSH pointer.
_FAMILY_PRIORITY = {"iso45001": 4, "external": 3, "uae": 2, "nebosh": 1}

# Common hazard_type variants -> canonical key in hazard_to_reference_map.json.
_HAZARD_ALIASES = {
    "spill": "spill_slip",
    "slip": "spill_slip",
    "wet_floor": "spill_slip",
    "fire_detected": "fire",
    "flame": "fire",
    "person_forklift_proximity_near": "person_forklift_proximity",
    "person_forklift_proximity_overlap": "person_forklift_proximity",
    "person_vehicle_proximity_near": "person_vehicle_proximity",
    "person_vehicle_proximity_overlap": "person_vehicle_proximity",
    "forklift_proximity": "person_forklift_proximity",
    "exposed_electrical": "electrical_exposed",
    "open_hole": "open_hole_fall",
    "working_at_height": "working_at_height_ladder",
    "ladder": "working_at_height_ladder",
    "heat": "heat_stress",
}


def _load(name: str) -> Dict[str, Any]:
    """Load + cache one JSON map. Returns {} on any error (never raises)."""
    if name in _CACHE:
        return _CACHE[name]
    data: Dict[str, Any] = {}
    try:
        with (_DIR / name).open("r", encoding="utf-8") as fh:
            data = json.load(fh) or {}
    except Exception as exc:  # noqa: BLE001 -- lookup must never break drafting
        log.warning("standards_tools: could not load %s (%s)", name, exc)
        data = {}
    _CACHE[name] = data
    return data


def _canonical_hazard(hazard_type: Optional[str]) -> str:
    ht = str(hazard_type or "").strip().lower()
    return _HAZARD_ALIASES.get(ht, ht)


def _wants_uae(frameworks: Optional[List[str]], country: Optional[str]) -> bool:
    regs = _load("uae_hse_public_regs.json")
    aliases = [a.lower() for a in regs.get("country_aliases", [])] or ["uae", "ae"]
    if country and str(country).strip().lower() in aliases:
        return True
    for fw in frameworks or []:
        low = str(fw).lower()
        if any(tok in low for tok in ("uae", "oshad", "dubai", "abu dhabi", "mohre")):
            return True
    return False


def _iso_ref(clause: str) -> Optional[Dict[str, Any]]:
    m = _load("iso45001_clause_map.json")
    entry = (m.get("clauses") or {}).get(clause)
    if not entry:
        return None
    standard = m.get("standard", "ISO 45001:2018")
    return {
        "standard": standard,
        "family": "iso45001",
        "clause": clause,
        "title": entry.get("title", ""),
        "intent": entry.get("intent", ""),
        "source_pointer": f"{standard}, Clause {clause}",
        "confidence": float(entry.get("confidence", m.get("default_confidence", 0.85))),
    }


def _nebosh_ref(topic: str) -> Optional[Dict[str, Any]]:
    m = _load("nebosh_topic_map.json")
    entry = (m.get("topics") or {}).get(topic)
    if not entry:
        return None
    return {
        "standard": "NEBOSH (topic pointer)",
        "family": "nebosh",
        "clause": topic,
        "title": entry.get("title", ""),
        "intent": entry.get("intent", ""),
        "source_pointer": entry.get("syllabus_pointer", "NEBOSH General Certificate"),
        "confidence": float(entry.get("confidence", m.get("default_confidence", 0.6))),
    }


def _uae_ref(key: str) -> Optional[Dict[str, Any]]:
    m = _load("uae_hse_public_regs.json")
    entry = (m.get("regulations") or {}).get(key)
    if not entry:
        return None
    return {
        "standard": "UAE HSE (public regulation)",
        "family": "uae",
        "clause": key,
        "title": entry.get("title", ""),
        "intent": entry.get("intent", ""),
        "source_pointer": entry.get("source_pointer", "UAE public HSE regulation"),
        "confidence": float(entry.get("confidence", m.get("default_confidence", 0.55))),
    }


def _external_ref(pointer: str) -> Dict[str, Any]:
    return {
        "standard": "OSHA / HSE (engine reference)",
        "family": "external",
        "clause": None,
        "title": pointer,
        "intent": "Reference mirrored from the deterministic risk engine; confirm the applicable clause on site.",
        "source_pointer": pointer,
        "confidence": 0.7,
    }


def lookup_references(hazard_type: Optional[str], *,
                      frameworks: Optional[List[str]] = None,
                      country: Optional[str] = None,
                      max_refs: int = 6) -> List[Dict[str, Any]]:
    """Structured references for a hazard_type (deterministic, may be empty).

    Returns [] when the hazard_type has no mapping -- the caller then marks
    reference_status="needs_human_verification". Never raises.
    """
    try:
        ht = _canonical_hazard(hazard_type)
        hz_map = _load("hazard_to_reference_map.json").get("map") or {}
        keys = hz_map.get(ht)
        if not keys:
            return []
        include_uae = _wants_uae(frameworks, country)
        refs: List[Dict[str, Any]] = []
        for clause in keys.get("iso45001", []):
            r = _iso_ref(clause)
            if r:
                refs.append(r)
        for pointer in keys.get("external", []):
            if pointer:
                refs.append(_external_ref(pointer))
        if include_uae:
            for key in keys.get("uae", []):
                r = _uae_ref(key)
                if r:
                    refs.append(r)
        for topic in keys.get("nebosh", []):
            r = _nebosh_ref(topic)
            if r:
                refs.append(r)
        refs.sort(key=lambda r: (round(float(r.get("confidence", 0.0)), 4),
                                 _FAMILY_PRIORITY.get(r.get("family", ""), 0)),
                  reverse=True)
        return refs[: max(1, int(max_refs))]
    except Exception as exc:  # noqa: BLE001
        log.warning("standards_tools.lookup_references failed for %r: %s", hazard_type, exc)
        return []


def reference_status_for(references: Optional[List[Dict[str, Any]]]) -> str:
    """'grounded' when at least one structured reference exists, else the
    human-verification marker."""
    return "grounded" if references else "needs_human_verification"
