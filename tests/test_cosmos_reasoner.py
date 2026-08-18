"""
tests/test_cosmos_reasoner.py -- Cosmos Reason as a switchable Gemini alternative.

CPU-only, no weights, no network (localhost refusals only). Covers the contract:
  * no env set -> mode resolves to gemini; defaults identical to today
  * REASONER_MODE=cosmos with the endpoint down/unset -> adapter unavailable,
    ReasonResponse status="unavailable", never raises, /detect trigger unaffected
  * an unavailable cosmos adapter is NOT cached (cold-start self-heal); an
    available one IS cached
  * cosmos output normalizes to the SAME ReasonResponse shape as gemini (field
    parity incl. risks/scene_risks) with correct reasoner_model + risk_id labels
  * mode-aware timeout/min-interval: cosmos uses its own knobs, gemini keeps
    2500/1500; flipping cosmos -> gemini restores prior behavior, env-only
  * shadow mode: live response identical to the gemini-only response; shadow
    failures swallowed; shadow never writes semantic-memory/primary-focus state
  * cosmos adapter protocol: OpenAI-compatible body, response_format ladder
    degrades on 400, think/answer wrappers stripped, 5xx/connect errors map to
    CosmosUnavailableError
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

import pytest

pytest.importorskip("pydantic")

import risk.cosmos_reasoner as cosmos_reasoner
import risk.gemini_reasoner as gemini_reasoner
import risk.vlm_reasoner as vlm
from risk.reason_schema import ReasonResponse

CUP = {"track_id": "t1", "label": "cup",
       "bbox": {"x": 0.10, "y": 0.10, "w": 0.10, "h": 0.10}}

BOX_DECISION = {
    "box_updates": [{
        "box_id": "A",
        "hazard_type": "object_near_edge",
        "severity": 3,
        "likelihood": 3,
        "confidence": 0.82,
        "evidence_code": "near_edge",
    }],
    "uncertain_box_ids": [],
}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("VLM_REASONER_ENABLED", "true")
    for var in ("REASONER_MODE", "REASONER_SHADOW", "COSMOS_BASE_URL",
                "COSMOS_MODEL", "COSMOS_API_KEY", "COSMOS_REASONER_TIMEOUT_MS",
                "COSMOS_REASONER_MIN_INTERVAL_MS", "REASONER_TIMEOUT_MS",
                "REASONER_MIN_INTERVAL_MS"):
        monkeypatch.delenv(var, raising=False)
    vlm.reset()
    yield
    vlm.reset()


def _req():
    return {"request_id": "r1", "session_id": "cam1", "frame_id": "f1",
            "entities": [dict(CUP)]}


def _fake_adapter(model_id, payload=BOX_DECISION, error=None):
    def generate(prompt, image):
        if error is not None:
            raise error
        return json.loads(json.dumps(payload))
    return {"available": True, "error": None, "generate": generate,
            "model_id": model_id, "diagnostics": {}}


def _join_shadow(timeout=5.0):
    t = vlm._SHADOW_STATE.get("thread")
    if t is not None:
        t.join(timeout)


# -- default behavior unchanged ----------------------------------------------

def test_no_env_resolves_to_gemini(monkeypatch):
    assert vlm.mode() == "gemini"
    assert vlm._model_id() == gemini_reasoner.model_id()
    assert vlm._timeout_ms() == 2500
    assert vlm._min_interval_ms() == 1500
    assert vlm.shadow_mode() == ""          # shadow off by default


# -- endpoint down -> unavailable, never raises --------------------------------

def test_cosmos_without_base_url_is_unavailable(monkeypatch):
    monkeypatch.setenv("REASONER_MODE", "cosmos")
    out = vlm.reason_sync(_req())
    assert out["reasoner_status"] == "unavailable"
    assert "COSMOS_BASE_URL" in (out["error"] or "")
    assert out["reasoner_model"] == "nvidia/Cosmos-Reason2-8B"
    ReasonResponse(**out)                    # still strict-schema valid


def test_cosmos_unreachable_endpoint_is_unavailable(monkeypatch):
    # 127.0.0.1:9 refuses instantly; the probe must fail cleanly, never raise.
    monkeypatch.setenv("REASONER_MODE", "cosmos")
    monkeypatch.setenv("COSMOS_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("COSMOS_PROBE_TIMEOUT_MS", "300")
    out = vlm.reason_sync(_req())
    assert out["reasoner_status"] == "unavailable"
    assert "unreachable" in (out["error"] or "").lower()


def test_cosmos_down_does_not_break_detect_trigger(monkeypatch):
    monkeypatch.setenv("REASONER_MODE", "cosmos")
    monkeypatch.setenv("COSMOS_REASONER_MIN_INTERVAL_MS", "0")
    draft, status = vlm.maybe_trigger(
        "cam1", frame_b64=None, highest_level="ORANGE",
        deterministic_risks=[{"risk_id": "r", "hazard_type": "x"}],
        entities=[dict(CUP)], frame_id="f1")
    assert status in ("triggered", "cached_and_triggered")   # never raises
    deadline = time.time() + 3.0
    cached = None
    while time.time() < deadline:
        cached = vlm.get_cached_draft("cam1")
        if cached:
            break
        time.sleep(0.05)
    assert cached is not None and cached["reasoner_status"] == "unavailable"


def test_unavailable_cosmos_adapter_not_cached_self_heals(monkeypatch):
    calls = {"n": 0}

    def fake_build():
        calls["n"] += 1
        if calls["n"] < 3:
            return {"available": False, "error": "cold start", "generate": None,
                    "model_id": "m", "diagnostics": {}}
        return _fake_adapter("m")

    monkeypatch.setattr(cosmos_reasoner, "build_adapter", fake_build)
    assert vlm._get_adapter("cosmos")["available"] is False
    assert "cosmos" not in vlm._ADAPTER_STATE          # failure NOT cached
    assert vlm._get_adapter("cosmos")["available"] is False
    assert vlm._get_adapter("cosmos")["available"] is True   # endpoint came up
    assert vlm._get_adapter("cosmos")["available"] is True   # served from cache
    assert calls["n"] == 3                              # success WAS cached


# -- shape parity + labelling --------------------------------------------------

def test_cosmos_normalizes_to_same_reason_response_shape(monkeypatch):
    monkeypatch.setenv("REASONER_MODE", "gemini")
    monkeypatch.setitem(vlm._ADAPTER_STATE, "gemini",
                        _fake_adapter("gemini-2.5-flash"))
    gem_out = vlm.reason_sync(_req())

    vlm.reset()
    monkeypatch.setenv("REASONER_MODE", "cosmos")
    monkeypatch.setitem(vlm._ADAPTER_STATE, "cosmos",
                        _fake_adapter("nvidia/Cosmos-Reason2-8B"))
    cos_out = vlm.reason_sync(_req())

    assert cos_out["reasoner_status"] == "ok"
    ReasonResponse(**cos_out)
    # identical key sets at both levels
    assert set(cos_out.keys()) == set(gem_out.keys())
    assert set(cos_out["risks"][0].keys()) == set(gem_out["risks"][0].keys())
    # correct labelling per provider
    assert gem_out["reasoner_model"] == "gemini-2.5-flash"
    assert cos_out["reasoner_model"] == "nvidia/Cosmos-Reason2-8B"
    assert gem_out["risks"][0]["risk_id"].startswith("gemini_f1_")
    assert cos_out["risks"][0]["risk_id"].startswith("cosmos_f1_")
    # every other field of the mapped risk is identical (same shared pipeline)
    skip = {"risk_id", "reasoner_model"}
    for key in set(gem_out["risks"][0]) - skip:
        assert cos_out["risks"][0][key] == gem_out["risks"][0][key], key
    for key in set(gem_out) - {"reasoner_model", "latency_ms", "risks"}:
        assert cos_out[key] == gem_out[key], key
    # draft contract enforced identically
    assert cos_out["requires_human_review"] is True
    assert cos_out["should_alert"] is False
    assert cos_out["risks"][0]["risk_score"] == 9        # 3*3 via risk matrix
    assert cos_out["risks"][0]["risk_level"] == "ORANGE"


# -- mode-aware timeouts / pacing + env-only flip ------------------------------

def test_mode_aware_timeout_and_interval(monkeypatch):
    monkeypatch.setenv("REASONER_MODE", "cosmos")
    assert vlm._timeout_ms() == 4000 and vlm._min_interval_ms() == 3500
    # cosmos ignores the gemini knobs
    monkeypatch.setenv("REASONER_TIMEOUT_MS", "9999")
    monkeypatch.setenv("REASONER_MIN_INTERVAL_MS", "9999")
    assert vlm._timeout_ms() == 4000 and vlm._min_interval_ms() == 3500
    # cosmos honors its own knobs
    monkeypatch.setenv("COSMOS_REASONER_TIMEOUT_MS", "7000")
    monkeypatch.setenv("COSMOS_REASONER_MIN_INTERVAL_MS", "6000")
    assert vlm._timeout_ms() == 7000 and vlm._min_interval_ms() == 6000
    # gemini keeps its env; cosmos knobs do not leak into gemini mode
    monkeypatch.setenv("REASONER_MODE", "gemini")
    assert vlm._timeout_ms() == 9999 and vlm._min_interval_ms() == 9999
    monkeypatch.delenv("REASONER_TIMEOUT_MS")
    monkeypatch.delenv("REASONER_MIN_INTERVAL_MS")
    assert vlm._timeout_ms() == 2500 and vlm._min_interval_ms() == 1500
    # explicit-mode arg (used by shadow pacing)
    assert vlm._timeout_ms("cosmos") == 7000
    assert vlm._min_interval_ms("cosmos") == 6000


def test_flip_cosmos_to_gemini_restores_prior_behavior(monkeypatch):
    monkeypatch.setenv("REASONER_MODE", "cosmos")
    monkeypatch.setitem(vlm._ADAPTER_STATE, "cosmos",
                        _fake_adapter("nvidia/Cosmos-Reason2-8B"))
    out = vlm.reason_sync(_req())
    assert out["reasoner_model"] == "nvidia/Cosmos-Reason2-8B"
    # flip back with env only -- no code change, no reset needed
    monkeypatch.setenv("REASONER_MODE", "gemini")
    monkeypatch.setitem(vlm._ADAPTER_STATE, "gemini",
                        _fake_adapter("gemini-2.5-flash"))
    out2 = vlm.reason_sync(_req())
    assert out2["reasoner_model"] == "gemini-2.5-flash"
    assert out2["risks"][0]["risk_id"].startswith("gemini_f1_")
    assert vlm._timeout_ms() == 2500 and vlm._min_interval_ms() == 1500
    assert vlm.status_snapshot()["serve_backend"] == "google_genai"


# -- shadow mode ---------------------------------------------------------------

def test_shadow_live_response_identical_and_compare_logged(monkeypatch):
    monkeypatch.setenv("REASONER_MODE", "gemini")
    monkeypatch.setitem(vlm._ADAPTER_STATE, "gemini",
                        _fake_adapter("gemini-2.5-flash"))
    baseline = vlm.reason_sync(_req())          # shadow OFF

    vlm.reset()
    monkeypatch.setenv("REASONER_SHADOW", "cosmos")
    monkeypatch.setitem(vlm._ADAPTER_STATE, "gemini",
                        _fake_adapter("gemini-2.5-flash"))
    monkeypatch.setitem(vlm._ADAPTER_STATE, "cosmos",
                        _fake_adapter("nvidia/Cosmos-Reason2-8B"))
    live = vlm.reason_sync(_req())              # shadow ON
    _join_shadow()

    # identical live output (latency is wall-clock and may differ)
    a, b = dict(baseline), dict(live)
    a.pop("latency_ms"), b.pop("latency_ms")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert live["reasoner_model"] == "gemini-2.5-flash"   # never the shadow's
    assert vlm._SHADOW_STATE["runs"] == 1
    assert vlm._SHADOW_STATE["failures"] == 0
    assert vlm._SHADOW_STATE["last"]["status"] == "ok"


def test_shadow_failures_are_swallowed(monkeypatch):
    monkeypatch.setenv("REASONER_MODE", "gemini")
    monkeypatch.setenv("REASONER_SHADOW", "cosmos")
    monkeypatch.setitem(vlm._ADAPTER_STATE, "gemini",
                        _fake_adapter("gemini-2.5-flash"))
    monkeypatch.setitem(vlm._ADAPTER_STATE, "cosmos",
                        _fake_adapter("nvidia/Cosmos-Reason2-8B",
                                      error=RuntimeError("boom")))
    live = vlm.reason_sync(_req())
    _join_shadow()
    assert live["reasoner_status"] == "ok"                # live path untouched
    assert live["reasoner_model"] == "gemini-2.5-flash"
    assert vlm._SHADOW_STATE["runs"] == 1
    assert vlm._SHADOW_STATE["failures"] == 1             # recorded, not raised


def test_shadow_never_writes_semantic_or_focus_state(monkeypatch):
    monkeypatch.setenv("REASONER_MODE", "gemini")
    monkeypatch.setenv("REASONER_SHADOW", "cosmos")
    sem_calls, focus_calls = [], []
    monkeypatch.setattr(vlm.semantic_memory, "update",
                        lambda *a, **k: sem_calls.append(k))
    monkeypatch.setattr(vlm.primary_risk_focus, "update",
                        lambda *a, **k: focus_calls.append(k))
    cosmos_payload = json.loads(json.dumps(BOX_DECISION))
    cosmos_payload["box_updates"][0].update(
        severity=4, semantic_label="coffee cup", risk_role="primary",
        confidence=0.95)
    monkeypatch.setitem(vlm._ADAPTER_STATE, "gemini",
                        _fake_adapter("gemini-2.5-flash"))
    monkeypatch.setitem(vlm._ADAPTER_STATE, "cosmos",
                        _fake_adapter("nvidia/Cosmos-Reason2-8B", cosmos_payload))
    vlm.reason_sync(_req())
    _join_shadow()
    assert vlm._SHADOW_STATE["runs"] == 1
    # the shadow's semantic_label/primary risk_role must NOT have written state
    assert sem_calls == [] and focus_calls == []


def test_shadow_is_single_flight_and_paced(monkeypatch):
    monkeypatch.setenv("REASONER_MODE", "gemini")
    monkeypatch.setenv("REASONER_SHADOW", "cosmos")
    monkeypatch.setitem(vlm._ADAPTER_STATE, "gemini",
                        _fake_adapter("gemini-2.5-flash"))
    monkeypatch.setitem(vlm._ADAPTER_STATE, "cosmos",
                        _fake_adapter("nvidia/Cosmos-Reason2-8B"))
    vlm.reason_sync(_req())
    _join_shadow()
    vlm.reason_sync(_req())    # within COSMOS_REASONER_MIN_INTERVAL_MS -> skipped
    _join_shadow()
    assert vlm._SHADOW_STATE["runs"] == 1


def test_shadow_off_by_default_never_launches(monkeypatch):
    monkeypatch.setenv("REASONER_MODE", "gemini")
    monkeypatch.setitem(vlm._ADAPTER_STATE, "gemini",
                        _fake_adapter("gemini-2.5-flash"))
    vlm.reason_sync(_req())
    assert vlm._SHADOW_STATE["runs"] == 0
    assert vlm._SHADOW_STATE["thread"] is None


# -- cosmos adapter protocol (no network; httpx monkeypatched) -----------------

class _FakeResp:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def _chat(content):
    return {"choices": [{"message": {"content": content}}]}


def test_generate_response_format_ladder_and_think_stripping(monkeypatch):
    import httpx
    monkeypatch.setenv("COSMOS_BASE_URL", "http://cosmos.test/v1")
    monkeypatch.setattr(cosmos_reasoner, "_probe", lambda base: {"ok": True, "error": None})
    seen = []

    def fake_post(url, headers=None, json=None, timeout=None):
        seen.append(json)
        if "response_format" in json and json["response_format"]["type"] == "json_schema":
            return _FakeResp(400)          # server rejects json_schema
        body = ("<think>box A is a cup near the table edge, severity 3"
                "</think>\n" + __import__("json").dumps(BOX_DECISION))
        return _FakeResp(200, _chat(body))

    monkeypatch.setattr(httpx, "post", fake_post)
    adapter = cosmos_reasoner.build_adapter()
    assert adapter["available"] is True
    out = adapter["generate"]("prompt", None)
    assert isinstance(out, dict) and out["box_updates"][0]["box_id"] == "A"
    # degraded exactly one level and remembered it
    assert seen[0]["response_format"]["type"] == "json_schema"
    assert seen[1]["response_format"]["type"] == "json_object"
    seen.clear()
    adapter["generate"]("prompt", None)
    assert seen[0]["response_format"]["type"] == "json_object"   # skips level 0
    # OpenAI-compatible body shape + additive system preamble with the schema
    body = seen[0]
    assert body["model"] == "nvidia/Cosmos-Reason2-8B"
    assert body["messages"][0]["role"] == "system"
    assert "box_updates" in body["messages"][0]["content"]
    assert body["messages"][1]["content"][-1]["text"] == "prompt"


def test_generate_5xx_and_connect_errors_map_to_unavailable(monkeypatch):
    import httpx
    monkeypatch.setenv("COSMOS_BASE_URL", "http://cosmos.test/v1")
    monkeypatch.setattr(cosmos_reasoner, "_probe", lambda base: {"ok": True, "error": None})
    monkeypatch.setattr(httpx, "post", lambda *a, **k: _FakeResp(503))
    adapter = cosmos_reasoner.build_adapter()
    with pytest.raises(cosmos_reasoner.CosmosUnavailableError):
        adapter["generate"]("prompt", None)
    monkeypatch.setattr(httpx, "post",
                        lambda *a, **k: (_ for _ in ()).throw(
                            httpx.ConnectError("refused")))
    with pytest.raises(cosmos_reasoner.CosmosUnavailableError):
        adapter["generate"]("prompt", None)


def test_strip_reasoning_variants():
    strip = cosmos_reasoner._strip_reasoning
    js = json.dumps(BOX_DECISION)
    assert strip(f"<think>blah {{}} blah</think>{js}") == js
    assert strip(f"<answer>{js}</answer>") == js
    assert strip(f"<think>t</think><answer>{js}</answer>") == js
    assert strip(js) == js
    # reasoning_content fallback when content is empty (vLLM reasoning parser)
    assert cosmos_reasoner._message_text(
        {"choices": [{"message": {"content": "", "reasoning_content": js}}]}) == js


def test_status_snapshot_cosmos_block(monkeypatch):
    monkeypatch.setenv("REASONER_MODE", "cosmos")
    snap = vlm.status_snapshot()
    assert snap["mode"] == "cosmos"
    assert snap["serve_backend"] == "openai_compatible"
    assert snap["model_id"] == "nvidia/Cosmos-Reason2-8B"
    assert snap["timeout_ms"] == 4000 and snap["min_interval_ms"] == 3500
    assert snap["cosmos_base_url_set"] is False
    assert snap["shadow"] == "off"
    monkeypatch.setenv("REASONER_SHADOW", "cosmos")
    assert vlm.status_snapshot()["shadow"] == "cosmos"
