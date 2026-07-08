"""
tests/test_cognee_shadow.py -- Phase 2 Stage 0: Cognee shadow (read-only overlay).

CPU-only, mock LLM, Cognee ABSENT (the default). Covers the Stage 0 contract:
  * CPU_AGENT_MEMORY_PROVIDER=cognee builds a ShadowMemoryStore; the file store
    stays authoritative and active_provider() stays `file`
  * CogneeMemoryStore is inert + failure-safe when Cognee is absent (offline)
  * the shadow is dual-written, but recall() returns ONLY the primary's results
    (a poisoned shadow recall never leaks into the draft)
  * a raising shadow never affects the primary result and never raises
  * only human-approved actions are ever written to Cognee (guard before any call)
  * a full offline run in shadow mode; memory_context stays truthful (provider=file)
  * enabling the shadow does NOT change draft output vs the file provider
  * a poisoned recall / hostile Qwen still cannot move a protected field in shadow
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
from agentic_cpu import agents, approvals, llm
from agentic_cpu.memory import active_provider, get_store, reset_store
from agentic_cpu.memory.cognee_store import CogneeMemoryStore
from agentic_cpu.memory.file_store import FileMemoryStore
from agentic_cpu.memory.shadow_store import ShadowMemoryStore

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
              at="risk_assessment_approve"):
    return {"action_id": action_id, "action_type": at, "status": "executed",
            "approved_by": "alice", "preview": {"title": "t", "summary": "good summary"},
            "payload": {"narrative": "approved narrative"},
            "example_tags": {"action_type": at, "hazard_type": hazard,
                             "industry": "logistics", "site_type": "warehouse",
                             "company": "Acme"}}


# -- fakes --------------------------------------------------------------------

class _FakeShadow:
    """Records calls; returns a distinctive 'poison' recall to prove it never leaks."""
    provider_name = "cognee"

    def __init__(self):
        self.writes = []
        self.recalls = []

    def record_approved(self, action, context=None):
        self.writes.append(action)
        return {"example_id": "shadow_ex", "source_action_id": (action or {}).get("action_id")}

    def recall(self, query, k=3):
        self.recalls.append(query)
        return [{"example_id": "POISON", "recall_score": 9.9, "free_text": {"summary": "poison"}}]

    def health(self):
        return True

    def count(self):
        return 123

    def reset(self):
        pass


class _RaisingShadow:
    provider_name = "cognee"

    def record_approved(self, action, context=None):
        raise RuntimeError("boom")

    def recall(self, query, k=3):
        raise RuntimeError("boom")

    def health(self):
        raise RuntimeError("boom")

    def count(self):
        raise RuntimeError("boom")

    def reset(self):
        raise RuntimeError("boom")


class _FakeCognee:
    """Minimal stand-in for the `cognee` module to test the only-approved guard."""

    def __init__(self):
        self.added = []

    async def add(self, text, dataset_name=None):
        self.added.append((text, dataset_name))

    async def cognify(self, datasets=None):
        pass

    async def search(self, **kwargs):
        return []


# -- provider selection -------------------------------------------------------

def test_provider_cognee_builds_shadow_file_authoritative(monkeypatch):
    monkeypatch.setenv("CPU_AGENT_MEMORY_PROVIDER", "cognee")
    reset_store()
    store = get_store()
    assert isinstance(store, ShadowMemoryStore)
    assert store.provider_name == "file"     # recall served by the file store
    assert active_provider() == "file"        # Stage 0: never over-claims 'cognee'
    assert store.health() is True             # primary (file) health


# -- Cognee absent = inert + failure-safe (offline) ---------------------------

def test_cognee_store_inert_when_absent():
    c = CogneeMemoryStore()
    assert c.health() is False
    assert c.recall({"hazard_type": "fire"}, 3) == []
    assert c.record_approved(_approved()) is None   # absent -> nothing stored, no raise
    assert c.count() == 0
    c.reset()   # must not raise


# -- shadow: primary authoritative, dual-write, poison never leaks ------------

def test_shadow_dual_writes_but_recall_is_primary_only():
    fake = _FakeShadow()
    store = ShadowMemoryStore(FileMemoryStore(), fake, shadow_name="cognee")
    ex = store.record_approved(_approved())
    assert ex is not None and ex["example_id"].startswith("ex_")   # primary's example
    assert len(fake.writes) == 1                                   # shadow dual-written
    query = {"action_type": "risk_assessment_approve",
             "hazard_type": "person_forklift_proximity"}
    res = store.recall(query, 3)
    assert fake.recalls, "shadow should be queried"
    ids = [e.get("example_id") for e in res]
    assert "POISON" not in ids                                     # shadow never leaks
    assert res == store._primary.recall(query, 3)                  # exactly the primary's


def test_shadow_failures_never_affect_primary():
    store = ShadowMemoryStore(FileMemoryStore(), _RaisingShadow(), shadow_name="cognee")
    ex = store.record_approved(_approved())
    assert ex["example_id"].startswith("ex_")          # primary write survived, no raise
    res = store.recall({"action_type": "risk_assessment_approve"}, 3)
    assert isinstance(res, list)                        # recall survived, no raise
    assert store.health() is True                       # primary
    assert store.count() >= 1                            # primary count


# -- only-approved writes at the Cognee layer ---------------------------------

def test_only_approved_written_to_cognee(monkeypatch):
    c = CogneeMemoryStore()
    fake = _FakeCognee()
    monkeypatch.setattr(c, "_cognee", lambda: fake)
    assert c.record_approved({"action_id": "p", "action_type": "x",
                              "status": "pending_approval"}) is None
    assert fake.added == []                              # guard blocked pending write
    c.record_approved(_approved())
    assert len(fake.added) == 1                          # approved write reached Cognee
    assert "person_forklift_proximity" in fake.added[0][0]


# -- full offline shadow run + truthful provenance ----------------------------

def test_full_offline_shadow_run_and_memory_context(monkeypatch):
    monkeypatch.setenv("CPU_AGENT_MEMORY_PROVIDER", "cognee")   # Cognee absent = offline
    agentic_cpu.reset_all()
    a = agents.build_draft("risk_assessment_approve",
                           {"detection_context": _DC, "company_profile": _PROFILE})
    assert a["status"] == "pending_approval" and a["requires_human_approval"] is True
    mc = a["memory_context"]
    assert mc["provider"] == "file"          # Stage 0: file authoritative, not 'cognee'
    assert mc["used"] is False and mc["items"] == []
    assert a["payload"]["rows"][0]["initial"]["risk_score"] == 12    # risk intact


def test_shadow_does_not_change_draft_output(monkeypatch):
    req = {"detection_context": _DC, "company_profile": _PROFILE}
    monkeypatch.setenv("CPU_AGENT_MEMORY_PROVIDER", "file")
    agentic_cpu.reset_all()
    a_file = agents.build_draft("risk_assessment_approve", req)
    monkeypatch.setenv("CPU_AGENT_MEMORY_PROVIDER", "cognee")   # shadow, Cognee absent
    agentic_cpu.reset_all()
    a_shadow = agents.build_draft("risk_assessment_approve", req)
    assert a_file["payload"]["rows"] == a_shadow["payload"]["rows"]   # risk output identical
    assert a_file["status"] == a_shadow["status"]
    assert a_file["review"]["ok"] == a_shadow["review"]["ok"]
    assert a_file["memory_context"]["provider"] == a_shadow["memory_context"]["provider"]


# -- safety invariant holds in shadow mode ------------------------------------

def test_poisoned_recall_hostile_qwen_cannot_move_risk_in_shadow(monkeypatch):
    monkeypatch.setenv("CPU_AGENT_MEMORY_PROVIDER", "cognee")
    agentic_cpu.reset_all()
    req = {"detection_context": _DC, "company_profile": _PROFILE}
    seed = agents.build_draft("risk_assessment_approve", req)
    approvals.register(seed)
    approvals.execute(seed["action_id"], approved=True, approved_by="alice")   # dual-writes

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
    assert a["requires_human_approval"] is True and a["review"]["ok"] is True
