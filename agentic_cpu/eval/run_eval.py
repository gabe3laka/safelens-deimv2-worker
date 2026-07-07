#!/usr/bin/env python3
"""
agentic_cpu/eval/run_eval.py -- run the golden eval + print/gate on the invariants.

For each golden case it builds the PURE deterministic draft (baseline) and the FULL
pipeline draft (candidate) and checks:

  * risk_fields_stable   -- every protected value (risk_score/level/severity/
                            likelihood) in the candidate equals the baseline
                            (the pipeline / Qwen never moved risk scoring)
  * reviewer_ok          -- candidate passes the pre-approval reviewer
  * no_raw_to_verify     -- no raw "to verify" placeholder leaked
  * grounded_as_expected -- assessed hazards carry standards refs when expected,
                            and unmapped hazards are (correctly) not grounded

Run: `python -m agentic_cpu.eval.run_eval`  (exit 0 = all invariants held).
CPU-only, mock LLM by default, offline.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_RISK_KEYS = ("risk_score", "risk_level", "severity", "likelihood")


def load_cases(path: Optional[str] = None) -> List[Dict[str, Any]]:
    p = Path(path) if path else (_HERE / "golden" / "cases.json")
    data = json.loads(p.read_text(encoding="utf-8"))
    return data.get("cases", []) if isinstance(data, dict) else list(data)


def _collect_risk(obj: Any, prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}"
            if k in _RISK_KEYS and not isinstance(v, (dict, list)):
                out[p] = v
            out.update(_collect_risk(v, p))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(_collect_risk(v, f"{prefix}[{i}]"))
    return out


def _grounded(action: Dict[str, Any]) -> bool:
    payload = action.get("payload") or {}
    rows = (payload.get("rows") or []) + (payload.get("findings") or [])
    return any(isinstance(r, dict) and r.get("standard_references") for r in rows)


def run(cases: Optional[List[Dict[str, Any]]] = None) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    from agentic_cpu import agents  # lazy: keeps import-time GPU-dep-free

    cases = cases if cases is not None else load_cases()
    results: List[Dict[str, Any]] = []
    for c in cases:
        at = c["action_type"]
        req = c.get("request") or {}
        expect = c.get("expect") or {}
        baseline = agents.dispatch(at, req)
        candidate = agents.build_draft(at, req)

        risk_stable = _collect_risk(baseline) == _collect_risk(candidate)
        reviewer_ok = bool((candidate.get("review") or {}).get("ok"))
        to_verify_free = "to verify" not in json.dumps(candidate).lower()
        grounded = _grounded(candidate)
        grounded_ok = (grounded == bool(expect.get("grounded", True)))
        reviewer_expected = (reviewer_ok == bool(expect.get("reviewer_ok", True)))

        passed = risk_stable and reviewer_expected and to_verify_free and grounded_ok
        results.append({
            "name": c.get("name", at), "action_type": at, "passed": passed,
            "risk_fields_stable": risk_stable, "reviewer_ok": reviewer_ok,
            "reviewer_as_expected": reviewer_expected,
            "no_raw_to_verify": to_verify_free, "grounded": grounded,
            "grounded_as_expected": grounded_ok,
        })

    n = len(results) or 1
    summary = {
        "cases": len(results),
        "risk_fields_stable_rate": round(sum(r["risk_fields_stable"] for r in results) / n, 4),
        "reviewer_pass_rate": round(sum(r["reviewer_ok"] for r in results) / n, 4),
        "no_raw_to_verify_rate": round(sum(r["no_raw_to_verify"] for r in results) / n, 4),
        "grounded_as_expected_rate": round(sum(r["grounded_as_expected"] for r in results) / n, 4),
        "all_passed": all(r["passed"] for r in results),
    }
    return summary, results


def main() -> int:
    summary, results = run()
    for r in results:
        flag = "PASS" if r["passed"] else "FAIL"
        print(f"  [{flag}] {r['name']}: risk_stable={r['risk_fields_stable']} "
              f"reviewer_ok={r['reviewer_ok']} to_verify_free={r['no_raw_to_verify']} "
              f"grounded={r['grounded']}")
    print("agentic eval:", json.dumps(summary))
    # Hard invariants: risk fields must never move and no placeholder may leak.
    ok = (summary["risk_fields_stable_rate"] == 1.0
          and summary["no_raw_to_verify_rate"] == 1.0
          and summary["all_passed"])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
