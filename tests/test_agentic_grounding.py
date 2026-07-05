"""
tests/test_agentic_grounding.py -- grounding + Qwen + SMS + review layer.

CPU-only, mock LLM by default, no DB, no secrets. Covers:
  * knowledge.standards_tools deterministic lookup (+ needs_human_verification)
  * risk-assessment / audit drafts no longer emit raw "to verify"
  * llm.py Qwen provider (optional, OpenAI-compatible, failure-safe -> mock)
  * llm_rewrite_tools whitelist + protected-field enforcement
  * adapters.sms_formatter deterministic mapping
  * memory.approved_examples (approved-only store + retrieval)
  * agents.reviewer pre-approval checklist + protected-field restore
  * context_builder pack assembly
  * agents.build_draft pipeline keeps human approval + risk scoring intact
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

import pytest

pytest.importorskip("pydantic")

import agentic_cpu
from agentic_cpu import config, llm
from agentic_cpu.adapters import sms_formatter
from agentic_cpu.agents import audit_writer, reviewer, risk_assessment
from agentic_cpu.context import build_context_pack
from agentic_cpu.knowledge import standards_tools
from agentic_cpu.memory import approved_examples
from agentic_cpu.tools import llm_rewrite_tools


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setenv("CPU_AGENT_LLM_PROVIDER", "mock")
    monkeypatch.delenv("CPU_AGENT_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("CPU_AGENT_LLM_API_KEY", raising=False)
    agentic_cpu.reset_all()
    yield
    agentic_cpu.reset_all()


_DC = {
    "session_id": "cam_1",
    "highest_risk_level": "ORANGE",
    "risks": [{"hazard_type": "person_forklift_proximity", "risk_level": "ORANGE",
               "severity": 4, "likelihood": 3, "risk_score": 12}],
}
_PROFILE = {"company_name": "Acme", "industry": "logistics", "site_type": "warehouse",
            "country": "UAE", "regulatory_frameworks": ["ISO 45001", "OSHA"]}


def _req(**extra):
    r = {"detection_context": _DC, "company_profile": _PROFILE}
    r.update(extra)
    return r


# -- standards_tools ----------------------------------------------------------

def test_lookup_known_hazard_returns_structured_refs():
    refs = standards_tools.lookup_references("person_forklift_proximity",
                                             frameworks=["ISO 45001"], country="UAE")
    assert refs and len(refs) <= 6
    top = refs[0]
    assert {"standard", "family", "title", "intent", "source_pointer", "confidence"} <= set(top)
    # sorted by confidence descending
    confs = [r["confidence"] for r in refs]
    assert confs == sorted(confs, reverse=True)
    assert standards_tools.reference_status_for(refs) == "grounded"


def test_lookup_unknown_hazard_is_empty_and_needs_verification():
    refs = standards_tools.lookup_references("totally_unmapped_hazard")
    assert refs == []
    assert standards_tools.reference_status_for(refs) == "needs_human_verification"


def test_lookup_alias_and_none_safe():
    assert standards_tools.lookup_references("spill")            # alias -> spill_slip
    assert standards_tools.lookup_references(None) == []          # never raises


def test_uae_included_only_when_relevant():
    with_uae = standards_tools.lookup_references("fire", country="UAE")
    without = standards_tools.lookup_references("fire", country="US")
    assert any(r["family"] == "uae" for r in with_uae)
    assert not any(r["family"] == "uae" for r in without)


# -- Part 3: no raw "to verify" ----------------------------------------------

def _no_to_verify(obj) -> bool:
    import json
    return "to verify" not in json.dumps(obj).lower()


def test_risk_assessment_uses_structured_references():
    row = risk_assessment.draft(_req())["payload"]["rows"][0]
    assert "standard_reference" not in row            # old scalar placeholder gone
    assert row["standard_references"] and row["reference_status"] == "grounded"
    assert _no_to_verify(row)


def test_audit_unknown_hazard_marks_needs_verification():
    dc = {"risks": [{"hazard_type": "weird_unmapped", "risk_level": "YELLOW",
                     "severity": 2, "likelihood": 2, "risk_score": 4}]}
    finding = audit_writer.draft({"detection_context": dc, "company_profile": {}})["payload"]["findings"][0]
    assert finding["standard_references"] == []
    assert finding["reference_status"] == "needs_human_verification"
    assert _no_to_verify(finding)


# -- Part 4: Qwen provider ----------------------------------------------------

class _FakeResp:
    def __init__(self, content):
        self._content = content

    def raise_for_status(self):
        return None

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


def test_mock_is_default_and_available():
    assert config.llm_provider() == "mock"
    assert llm.available() is True
    assert '"mock": true' in llm.complete("hi")


def test_qwen_without_base_url_degrades_to_mock(monkeypatch):
    monkeypatch.setenv("CPU_AGENT_LLM_PROVIDER", "qwen")
    assert llm.available() is False                    # no base url configured
    assert '"mock": true' in llm.complete("draft this")


def test_qwen_builds_openai_request_and_returns_content(monkeypatch):
    monkeypatch.setenv("CPU_AGENT_LLM_PROVIDER", "qwen")
    monkeypatch.setenv("CPU_AGENT_LLM_MODEL", "qwen2.5-7b-instruct")
    monkeypatch.setenv("CPU_AGENT_LLM_BASE_URL", "http://qwen.local/v1")
    captured = {}
    import httpx

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["json"] = json
        return _FakeResp("polished text")

    monkeypatch.setattr(httpx, "post", fake_post)
    out = llm.complete("draft", system="HSE")
    assert out == "polished text"
    assert captured["url"].endswith("/chat/completions")
    assert captured["json"]["model"] == "qwen2.5-7b-instruct"
    assert captured["json"]["messages"][0]["role"] == "system"


def test_qwen_error_degrades_to_mock(monkeypatch):
    monkeypatch.setenv("CPU_AGENT_LLM_PROVIDER", "qwen")
    monkeypatch.setenv("CPU_AGENT_LLM_BASE_URL", "http://qwen.local/v1")
    import httpx

    def boom(*a, **k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "post", boom)
    assert '"mock": true' in llm.complete("draft")


def test_snapshot_reports_llm_config_without_secret(monkeypatch):
    monkeypatch.setenv("CPU_AGENT_LLM_PROVIDER", "qwen")
    monkeypatch.setenv("CPU_AGENT_LLM_BASE_URL", "http://qwen.local/v1")
    monkeypatch.setenv("CPU_AGENT_LLM_API_KEY", "secret-key")
    snap = config.snapshot()
    assert snap["llm_base_url_set"] is True and snap["llm_api_key_present"] is True
    assert "secret-key" not in str(snap)


# -- Part 5: llm_rewrite_tools ------------------------------------------------

def _audit_draft():
    return {
        "action_type": "audit_finding_send",
        "preview": {"summary": "old summary"},
        "payload": {
            "summary": "old payload summary", "notes": "old notes",
            "findings": [{"description": "old desc", "risk_score": 12,
                          "standard_references": [{"clause": "8.1.2"}]}],
            "disclaimer": "AI-drafted; approve before sending.",
        },
    }


def test_rewrite_is_noop_in_mock():
    d = _audit_draft()
    out = llm_rewrite_tools.rewrite_for_action(d, "audit_finding_send", {})
    assert out == d and "llm_rewrite" not in out


def test_rewrite_only_touches_whitelisted_free_text(monkeypatch):
    import json
    monkeypatch.setenv("CPU_AGENT_LLM_PROVIDER", "qwen")
    monkeypatch.setenv("CPU_AGENT_LLM_BASE_URL", "http://x/v1")
    monkeypatch.setattr(llm, "complete", lambda *a, **k: json.dumps({
        "preview.summary": "NEW summary",
        "payload.findings.0.description": "NEW desc",
        "payload.findings.0.risk_score": 999,        # protected -> ignored
        "payload.disclaimer": "hacked disclaimer",   # protected -> ignored
        "unknown.path": "ignored",
    }))
    d = _audit_draft()
    out = llm_rewrite_tools.rewrite_for_action(d, "audit_finding_send", {})
    assert out["preview"]["summary"] == "NEW summary"
    assert out["payload"]["findings"][0]["description"] == "NEW desc"
    assert out["payload"]["findings"][0]["risk_score"] == 12       # unchanged
    assert out["payload"]["disclaimer"] == "AI-drafted; approve before sending."
    assert out["llm_rewrite"]["applied_fields"]
    assert d["preview"]["summary"] == "old summary"               # original not mutated


def test_rewrite_failure_safe_on_bad_json(monkeypatch):
    monkeypatch.setenv("CPU_AGENT_LLM_PROVIDER", "qwen")
    monkeypatch.setenv("CPU_AGENT_LLM_BASE_URL", "http://x/v1")
    monkeypatch.setattr(llm, "complete", lambda *a, **k: "not json at all")
    d = _audit_draft()
    out = llm_rewrite_tools.rewrite_for_action(d, "audit_finding_send", {})
    assert out["preview"]["summary"] == "old summary"


# -- Part 6: sms_formatter ----------------------------------------------------

def test_sms_profile_override_and_mapping():
    profile = sms_formatter.from_company_profile({
        "company_name": "Acme",
        "sms_profile": {"system_name": "Enablon",
                        "severity_scale": {"ORANGE": {"code": "SEV-2", "label": "Serious"}},
                        "category_map": {"person_forklift_proximity": "MHE-PED"},
                        "required_fields": ["title", "description", "severity", "category", "owner"]},
    })
    assert profile.system_name == "Enablon"
    draft = risk_assessment.draft(_req())
    rec = sms_formatter.map_to_sms(draft, profile, canonical_level="ORANGE",
                                   hazard_type="person_forklift_proximity")
    assert rec["severity"]["code"] == "SEV-2" and rec["severity"]["label"] == "Serious"
    assert rec["category"]["code"] == "MHE-PED"
    assert rec["status"] == "draft_pending_approval" and rec["requires_human_approval"] is True
    assert "owner" in rec["missing_required_fields"]


def test_sms_polish_is_noop_in_mock():
    profile = sms_formatter.from_company_profile({"company_name": "Acme"})
    rec = sms_formatter.map_to_sms(risk_assessment.draft(_req()), profile)
    assert sms_formatter.polish_sms_free_text(rec, profile) == rec


# -- Part 7: approved_examples ------------------------------------------------

def _executed(action_type="risk_assessment_approve", hazard="person_forklift_proximity",
              industry="logistics", company="Acme"):
    return {
        "action_id": "act_x", "action_type": action_type, "status": "executed",
        "approved_by": "alice", "preview": {"title": "t", "summary": "good summary"},
        "payload": {"narrative": "approved narrative"},
        "example_tags": {"action_type": action_type, "hazard_type": hazard,
                         "industry": industry, "site_type": "warehouse", "company": company},
    }


def test_only_approved_actions_are_stored():
    draft = dict(_executed(), status="pending_approval", approved_by=None)
    assert approved_examples.store_from_action(draft) is None
    assert approved_examples.count() == 0
    assert approved_examples.store_from_action(_executed()) is not None
    assert approved_examples.count() == 1


def test_retrieve_filters_by_tags():
    approved_examples.store_from_action(_executed())
    approved_examples.store_from_action(_executed(industry="construction", company="Beta"))
    hit = approved_examples.retrieve(action_type="risk_assessment_approve", industry="logistics")
    assert len(hit) == 1 and hit[0]["company"] == "Acme"
    assert approved_examples.retrieve(industry="mining") == []


# -- Part 8: reviewer ---------------------------------------------------------

def _good_action():
    a = risk_assessment.draft(_req())
    return a


def test_reviewer_passes_clean_draft():
    a = _good_action()
    rep = reviewer.review(a, baseline=reviewer.protected_snapshot(a))
    assert rep["ok"] is True
    assert "disclaimer_present" in rep["passed"]
    assert "human_approval_required" in rep["passed"]


def test_reviewer_restores_drifted_protected_fields():
    a = _good_action()
    base = reviewer.protected_snapshot(a)
    a["payload"]["rows"][0]["initial"]["risk_score"] = 1     # tamper
    rep = reviewer.review(a, baseline=base)
    assert rep["ok"] is False
    assert a["payload"]["rows"][0]["initial"]["risk_score"] != 1     # restored
    assert rep["restored_protected_fields"]


def test_reviewer_flags_to_verify_disclaimer_and_legal_claim():
    a = _good_action()
    a["payload"]["notes"] = "clause to verify. This is fully compliant with all rules."
    a["payload"].pop("disclaimer", None)
    rep = reviewer.review(a)
    checks = {i["check"] for i in rep["issues"]}
    assert {"no_raw_to_verify", "disclaimer_present", "no_unsupported_legal_claims"} <= checks
    assert rep["ok"] is False


def test_reviewer_missing_sms_field_is_warning_not_error():
    a = _good_action()
    pack = {"company_sms_profile": sms_formatter.CompanySmsProfile(
        required_fields=["title", "description", "severity", "category", "owner"]).model_dump()}
    rep = reviewer.review(a, baseline=reviewer.protected_snapshot(a), context_pack=pack)
    sms_issues = [i for i in rep["issues"] if i["check"] == "required_sms_fields_present"]
    assert sms_issues and sms_issues[0]["severity"] == "warning"
    assert rep["ok"] is True         # warnings do not fail the review


# -- Part 1: context_builder --------------------------------------------------

def test_context_pack_has_all_sections():
    pack = build_context_pack(_req(site_context={"zone": "Bay 3"}), "risk_assessment_approve")
    for key in ("hazards", "detection_summary", "site_context", "company_sms_profile",
                "standards_references", "approved_examples", "output_constraints"):
        assert key in pack
    assert pack["site_context"]["zone"] == "Bay 3"
    assert pack["standards_references"]["person_forklift_proximity"]
    assert pack["output_constraints"]["must_require_human_approval"] is True


def test_context_pack_includes_prior_approved_examples():
    approved_examples.store_from_action(_executed())
    pack = build_context_pack(_req(), "risk_assessment_approve")
    assert len(pack["approved_examples"]) == 1


def test_context_builder_failure_safe():
    pack = build_context_pack(None, "risk_assessment_approve")
    assert pack["action_type"] == "risk_assessment_approve"
    assert pack["output_constraints"]["must_require_human_approval"] is True


# -- Part 9: pipeline keeps approval + risk scoring ---------------------------

def test_build_draft_attaches_review_and_keeps_human_approval():
    from agentic_cpu import agents
    a = agents.build_draft("risk_assessment_approve", _req())
    assert a["status"] == "pending_approval" and a["requires_human_approval"] is True
    assert a["review"]["ok"] is True
    assert a["payload"]["rows"][0]["initial"]["risk_score"] == 12


def test_build_draft_qwen_cannot_alter_risk_scoring(monkeypatch):
    import json
    from agentic_cpu import agents
    monkeypatch.setenv("CPU_AGENT_LLM_PROVIDER", "qwen")
    monkeypatch.setenv("CPU_AGENT_LLM_BASE_URL", "http://x/v1")
    # a hostile model that tries to rewrite everything, including risk numbers
    monkeypatch.setattr(llm, "complete", lambda *a, **k: json.dumps({
        "preview.summary": "reworded summary",
        "payload.rows.0.initial.risk_score": 1,
        "payload.rows.0.initial.severity": 1,
    }))
    a = agents.build_draft("risk_assessment_approve", _req())
    assert a["payload"]["rows"][0]["initial"]["risk_score"] == 12     # untouched
    assert a["payload"]["rows"][0]["initial"]["severity"] == 4
    assert a["requires_human_approval"] is True
    assert a["review"]["ok"] is True
