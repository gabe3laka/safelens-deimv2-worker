"""
agentic_cpu/knowledge/coverage_report.py -- standards-map coverage + integrity.

Answers "which hazards are grounded vs need a human to verify the reference?" so
the reference map can be grown deliberately, and checks the map's integrity so a
mistyped clause/topic/reg is caught early.

  * coverage()  -- per hazard: is it in the reference map, how many references
                   resolve, and is it grounded or needs_human_verification.
  * dangling references -- a map entry pointing at an ISO clause / NEBOSH topic /
                   UAE reg key that does not exist in the corresponding JSON.

Run: `python -m agentic_cpu.knowledge.coverage_report`  (exit 1 if any dangling
reference is found -- usable as a CI integrity gate). Deterministic, CPU-only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import standards_tools

_DIR = Path(__file__).resolve().parent


def _load(name: str) -> Dict[str, Any]:
    try:
        return json.loads((_DIR / name).read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001
        return {}


def known_hazards() -> List[str]:
    return list(_load("known_hazards.json").get("hazards", []))


def _dangling(hz_map: Dict[str, Any]) -> List[Dict[str, str]]:
    iso = set((_load("iso45001_clause_map.json").get("clauses") or {}).keys())
    nebosh = set((_load("nebosh_topic_map.json").get("topics") or {}).keys())
    uae = set((_load("uae_hse_public_regs.json").get("regulations") or {}).keys())
    known = {"iso45001": iso, "nebosh": nebosh, "uae": uae}
    out: List[Dict[str, str]] = []
    for hazard, keys in hz_map.items():
        for family, valid in known.items():
            for ref_key in keys.get(family, []):
                if ref_key not in valid:
                    out.append({"hazard_type": hazard, "family": family, "key": ref_key})
    return out


def coverage(hazards: Optional[List[str]] = None, *,
             frameworks: Optional[List[str]] = None,
             country: Optional[str] = None) -> Dict[str, Any]:
    """Coverage + integrity report over the standards reference map."""
    hz_map = _load("hazard_to_reference_map.json").get("map") or {}
    known = hazards if hazards is not None else known_hazards()
    all_hazards = sorted(set(known) | set(hz_map))

    rows: List[Dict[str, Any]] = []
    for h in all_hazards:
        refs = standards_tools.lookup_references(h, frameworks=frameworks, country=country)
        rows.append({
            "hazard_type": h,
            "in_reference_map": h in hz_map,
            "in_known_vocab": h in known,
            "reference_count": len(refs),
            "status": standards_tools.reference_status_for(refs),
            "families": sorted({r.get("family") for r in refs}),
        })

    dangling = _dangling(hz_map)
    known_grounded = sum(1 for r in rows if r["in_known_vocab"] and r["status"] == "grounded")
    known_gap = sorted(r["hazard_type"] for r in rows
                       if r["in_known_vocab"] and r["status"] != "grounded")
    n_known = len(known) or 1
    summary = {
        "known_hazards": len(known),
        "known_grounded": known_grounded,
        "known_needs_human_verification": len(known_gap),
        "coverage_pct": round(100.0 * known_grounded / n_known, 1),
        "unmapped_known_hazards": known_gap,
        "reference_map_entries": len(hz_map),
        "dangling_reference_count": len(dangling),
    }
    return {"rows": rows, "dangling": dangling, "summary": summary}


def main() -> int:
    rep = coverage()
    print("hazard coverage (known vocabulary + reference map):")
    for r in rep["rows"]:
        mark = "ok " if r["status"] == "grounded" else "NHV"  # needs_human_verification
        vocab = "known" if r["in_known_vocab"] else "map  "
        print(f"  [{mark}] {r['hazard_type']:<28} refs={r['reference_count']} "
              f"{vocab} families={','.join(f for f in r['families'] if f)}")
    if rep["dangling"]:
        print("DANGLING references (fix the map or the target JSON):")
        for d in rep["dangling"]:
            print(f"  - {d['hazard_type']} -> {d['family']}:{d['key']} (not found)")
    print("coverage summary:", json.dumps(rep["summary"]))
    # Integrity gate: dangling references are a real bug in the maps.
    return 0 if rep["summary"]["dangling_reference_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
