"""
tests/test_memory_seam.py -- Phase 1: pluggable memory + observability + eval.

CPU-only, mock LLM, no DB/secrets. Covers:
  * MemoryStore seam: file default, protocol conformance, unknown provider -> file
  * FileMemoryStore: approved-only writes, recall-by-tags + recall_score, persistence
  * observability: build_draft attaches memory_context; provenance populated after
    approval (id + score + source_action_id); structured event fields
  * eval harness invariants (risk fields never move, reviewer pass, no to-verify)
  * a poisoned recall / hostile Qwen still cannot move a protected field
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

import pytest

pytest.importorskip("pydantic")

import agentic_cpu
from agentic_cpu import agents, approvals, config, llm, observability
from agentic_cpu.eval import run as eval_run
from agentic_cpu.memory import approved_examples as ae
from agentic_cpu.memory import MemoryStore, get_store, reset_store
from agentic_cpu.memory.file_store import FileMemoryStore
import agentic_cpu.memory.registry as registry


_DC = {"session_id": "cam_1", "highest_risk_level": "ORANGE",
       "risks": [{"hazard_type": "person_forklift_proximity", "risk_level": "ORANGE",
                  "severity": 4, "likelihood": 3, "risk_score": 12}]}
_PROFILE = {"company_name": "Acme", "industry": "logistics", "site_type": "warehouse",
            "country": "UAE", "regulatory_frameworks": ["ISO 45001"]}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("CPU_AGENT_LLM_PROVIDER", "mock")
    monkeypatch.setenv("CPU_AGENT_MEMORY_PROVIDER", "file")
    monkeypatch.delenv("CPU_AGENT_MEMORY_FILE", raising=False)
    monkeypatch.delenv("CPU_AGENT_LLM_BASE_URL", raising=False)
    agentic_cpu.reset_all()
    yield
    agentic_cpu.reset_all()


def _approved(action_id="act_1", hazard="person_forklift_proximity",
              industry="logistics", company="Acme", at="risk_assessment_approve"):
    return {
        "action_id": action_id, "action_type": at, "status": "executed",
        "approved_by": "alice", "preview": {"title": "t", "summary": "good summary"},
        "payload": {"narrative": "approved narrative"},
        "example_tags": {"action_type": at, "hazard_type": hazard, "industry": industry,
                         "site_type": "warehouse", "company": company},
    }


# -- seam ---------------------------------------------------------------------

def test_default_provider_is_file_and_conforms():
    assert config.memory_provider() == "file"
    store = get_store()
    assert isinstance(store, MemoryStore) and isinstance(store, FileMemoryStore)
    assert store.health() is True


def test_unknown_provider_falls_back_to_file(monkeypatch):
    # a genuinely unknown provider falls back to the file store (cognee is now a
    # real provider -- its Stage 0 shadow behavior is covered in test_cognee_shadow)
    monkeypatch.setenv("CPU_AGENT_MEMORY_PROVIDER", "totally_unknown")
    reset_store()
    store = get_store()
    assert isinstance(store, FileMemoryStore)      # graceful fallback, no crash
    assert store.health() is True


def test_provider_rebuilds_on_config_change(monkeypatch, tmp_path):
    first = get_store()
    monkeypatch.setenv("CPU_AGENT_MEMORY_FILE", str(tmp_path / "m.json"))
    second = get_store()
    assert first is not second                     # rebuilt because file path changed


# -- FileMemoryStore ----------------------------------------------------------

def test_records_only_approved():
    assert ae.store_from_action({"action_id": "a", "status": "pending_approval"}) is None
    assert ae.count() == 0
    assert ae.store_from_action(_approved()) is not None
    assert ae.count() == 1


def test_recall_by_tags_with_score_and_source():
    ae.store_from_action(_approved())
    hit = ae.retrieve(action_type="risk_assessment_approve",
                      hazard_type="person_forklift_proximity",
                      industry="logistics", company="Acme")
    assert len(hit) == 1
    assert hit[0]["recall_score"] == 1.0
    assert hit[0]["source_action_id"] == "act_1"
    assert ae.retrieve(company="NopeCorp") == []   # non-matching filter excluded


def test_file_persistence_survives_reload(tmp_path, monkeypatch):
    path = tmp_path / "mem.json"
    monkeypatch.setenv("CPU_AGENT_MEMORY_FILE", str(path))
    reset_store()
    ae.store_from_action(_approved())
    assert path.exists() and len(json.loads(path.read_text())) == 1
    # simulate a container restart: drop the singleton, force a rebuild from disk
    registry._STORE = None
    registry._KEY = None
    assert ae.count() == 1


# -- observability ------------------------------------------------------------

def test_build_draft_attaches_empty_memory_context():
    a = agents.build_draft("risk_assessment_approve",
                           {"detection_context": _DC, "company_profile": _PROFILE})
    mc = a["memory_context"]
    assert mc["provider"] == "file" and mc["used"] is False and mc["items"] == []


def test_memory_context_populated_after_approval():
    req = {"detection_context": _DC, "company_profile": _PROFILE}
    a1 = agents.build_draft("risk_assessment_approve", req)
    approvals.register(a1)
    approvals.execute(a1["action_id"], approved=True, approved_by="alice")
    a2 = agents.build_draft("risk_assessment_approve", req)
    mc = a2["memory_context"]
    assert mc["used"] is True and len(mc["items"]) == 1
    item = mc["items"][0]
    assert item["score"] == 1.0 and item["source_action_id"] == a1["action_id"]
    assert item["type"] == "approved_example"


def test_draft_observation_fields():
    a = agents.build_draft("risk_assessment_approve",
                           {"detection_context": _DC, "company_profile": _PROFILE})
    event, mc = observability.draft_observation(a, {"approved_examples": []})
    assert event["event"] == "agent_draft"
    assert event["qwen_ran"] is False and event["review_ok"] is True
    assert event["memory_used"] is False and mc["used"] is False


# -- eval harness -------------------------------------------------------------

def test_eval_harness_invariants_hold():
    summary, results = eval_run()
    assert summary["risk_fields_stable_rate"] == 1.0
    assert summary["reviewer_pass_rate"] == 1.0
    assert summary["no_raw_to_verify_rate"] == 1.0
    assert summary["grounded_as_expected_rate"] == 1.0
    assert summary["all_passed"] is True
    assert all(r["passed"] for r in results)


# -- safety invariant under hostile memory/Qwen -------------------------------

def test_poisoned_recall_and_hostile_qwen_cannot_move_risk(monkeypatch):
    # seed an approved example (so recall is non-empty), then have Qwen try to
    # rewrite protected risk fields; whitelist + reviewer must keep them intact.
    req = {"detection_context": _DC, "company_profile": _PROFILE}
    seed = agents.build_draft("risk_assessment_approve", req)
    approvals.register(seed)
    approvals.execute(seed["action_id"], approved=True, approved_by="alice")

    monkeypatch.setenv("CPU_AGENT_LLM_PROVIDER", "qwen")
    monkeypatch.setenv("CPU_AGENT_LLM_BASE_URL", "http://x/v1")
    monkeypatch.setattr(llm, "complete", lambda *a, **k: json.dumps({
        "payload.rows.0.initial.risk_score": 1,
        "payload.rows.0.initial.severity": 1,
        "preview.summary": "reworded but risk unchanged",
    }))
    a = agents.build_draft("risk_assessment_approve", req)
    assert a["payload"]["rows"][0]["initial"]["risk_score"] == 12   # unmoved
    assert a["payload"]["rows"][0]["initial"]["severity"] == 4
    assert a["requires_human_approval"] is True
    assert a["review"]["ok"] is True


# -- Phase 1 item 4: standards coverage report --------------------------------

def test_coverage_report_all_known_grounded_no_dangling():
    from agentic_cpu.knowledge import coverage_report
    rep = coverage_report.coverage()
    assert rep["summary"]["coverage_pct"] == 100.0
    assert rep["summary"]["dangling_reference_count"] == 0
    assert rep["summary"]["unmapped_known_hazards"] == []


def test_coverage_report_flags_unmapped_hazard():
    from agentic_cpu.knowledge import coverage_report
    rep = coverage_report.coverage(hazards=["fire", "totally_unmapped_xyz"])
    assert "totally_unmapped_xyz" in rep["summary"]["unmapped_known_hazards"]
    assert rep["summary"]["coverage_pct"] < 100.0


def test_coverage_report_integrity_gate_passes():
    from agentic_cpu.knowledge import coverage_report
    assert coverage_report.main() == 0   # no dangling references


# -- Phase 1 item 5: SMS CompanySmsProfile presets ----------------------------

def test_sms_presets_map_severity_and_category():
    from agentic_cpu.adapters import sms_presets
    from agentic_cpu.agents import risk_assessment
    draft = risk_assessment.draft({"detection_context": _DC, "company_profile": _PROFILE})
    assert set(sms_presets.list_presets()) >= {"generic_incident_v1",
                                               "construction_hse_register_v1"}
    r = sms_presets.validate_preset("construction_hse_register_v1", draft)
    assert r["severity"]["code"] == "4" and r["category"]["code"] == "plant_transport"
    assert r["requires_human_approval"] is True
    # reality check: surfaces required fields the current draft cannot fill
    assert "zone" in r["missing_required_fields"]


def test_sms_preset_never_auto_files():
    from agentic_cpu.adapters import sms_formatter, sms_presets
    from agentic_cpu.agents import risk_assessment
    draft = risk_assessment.draft({"detection_context": _DC, "company_profile": _PROFILE})
    rec = sms_formatter.map_to_sms(draft, sms_presets.get_preset("generic_incident_v1"))
    assert rec["status"] == "draft_pending_approval" and rec["requires_human_approval"] is True
