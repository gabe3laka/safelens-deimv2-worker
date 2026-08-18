"""
risk/cosmos_reasoner.py -- NVIDIA Cosmos Reason vision reasoner adapter.

Implements the same adapter contract as risk/gemini_reasoner.py:
  {"available": bool, "generate": callable(prompt, image) -> dict | str,
   "model_id": str, "diagnostics": dict, "error": str|None}

Cosmos-Reason2-8B runs on a SEPARATE endpoint served by vLLM's OpenAI-compatible
API (exactly like the Qwen text provider in agentic_cpu/llm.py). This module
talks to it over HTTP only -- no vLLM, no transformers, no GPU dependency is ever
imported into the vision worker. httpx (already a worker dep) is imported lazily.

Design rules (inherited from vlm_reasoner / gemini_reasoner):
  * Never log or return COSMOS_API_KEY.
  * Box-decision only: the SAME prompt + GeminiBoxDecisionResponse schema as the
    Gemini path. Cosmos assigns risk to existing YOLO boxes (short letter IDs);
    it must NOT output bbox / class_id / detector coordinates.
  * build_adapter() -> available=False with a clear "error" when COSMOS_BASE_URL
    is unset or the endpoint is unreachable. The reachability probe is throttled
    (COSMOS_PROBE_TTL_MS) so a down endpoint is not hammered, and an unavailable
    verdict is NOT permanently cached by vlm_reasoner -- a cold-starting RunPod
    endpoint becomes available without a worker restart.
  * generate() returns a validated dict (GeminiBoxDecisionResponse.model_dump())
    when Pydantic parse succeeds; falls back to the raw (reasoning-stripped)
    string for vlm_reasoner._extract_json().
  * Connection errors / timeouts / HTTP 5xx / 429 raise CosmosUnavailableError so
    the shared pipeline maps them to reasoner_status="unavailable".
  * Cosmos-Reason2 is a long-CoT reasoning model (Qwen3-VL-8B-Instruct base). The
    vLLM endpoint should be served with `--reasoning-parser qwen3` so the final
    answer arrives in message.content; this adapter additionally strips
    <think>/<answer> wrappers defensively and, because an OpenAI-compatible
    endpoint cannot receive the schema out-of-band the way Gemini's structured
    output does, carries the JSON schema in an ADDITIVE system preamble (the
    shared user prompt is unchanged).
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional

from .gemini_reasoner import GeminiBoxDecisionResponse

log = logging.getLogger("safelens-vision-worker.cosmos")


class CosmosUnavailableError(RuntimeError):
    """Raised when the Cosmos endpoint is unreachable, times out, or returns
    HTTP 5xx/429. Distinct from RuntimeError so the shared pipeline maps it to
    reasoner_status='unavailable' rather than 'error'/'json_parse_error'."""
    pass


# ---------------------------------------------------------------------------
# Config helpers (env-driven; all safe defaults, no secrets)
# ---------------------------------------------------------------------------

def model_id() -> str:
    return os.getenv("COSMOS_MODEL", "nvidia/Cosmos-Reason2-8B").strip()


def base_url() -> str:
    """OpenAI-compatible base URL of the Cosmos vLLM endpoint, INCLUDING /v1
    (e.g. https://<pod>.proxy.runpod.net/v1). Empty = adapter unavailable."""
    return os.getenv("COSMOS_BASE_URL", "").strip().rstrip("/")


def _api_key() -> Optional[str]:
    return os.getenv("COSMOS_API_KEY", "").strip() or None


def _int_env(name: str, default: int, lo: int = 0) -> int:
    try:
        return max(lo, int(os.getenv(name, str(default))))
    except (TypeError, ValueError):
        return default


def _http_timeout_ms() -> int:
    """Inner HTTP budget for one chat-completions call (mirrors GEMINI_TIMEOUT_MS).
    The live-path envelope is COSMOS_REASONER_TIMEOUT_MS in vlm_reasoner; this
    larger inner bound lets shadow-mode measure true latency past the envelope."""
    return _int_env("COSMOS_HTTP_TIMEOUT_MS", 10000, lo=1000)


def _probe_timeout_ms() -> int:
    return _int_env("COSMOS_PROBE_TIMEOUT_MS", 2000, lo=200)


def _probe_ttl_ms() -> int:
    """Minimum interval between reachability probes while the endpoint is down."""
    return _int_env("COSMOS_PROBE_TTL_MS", 15000, lo=0)


def _max_output_tokens() -> int:
    # Cosmos-Reason2 emits long chain-of-thought before the answer; leave headroom
    # so the JSON answer is not truncated mid-think.
    return _int_env("COSMOS_MAX_OUTPUT_TOKENS", 2048, lo=64)


def _temperature() -> float:
    try:
        return float(os.getenv("COSMOS_TEMPERATURE", "0"))
    except (TypeError, ValueError):
        return 0.0


def _max_image_side() -> int:
    return _int_env("COSMOS_MAX_IMAGE_SIDE", 512, lo=64)


def _max_box_candidates() -> int:
    return _int_env("COSMOS_MAX_BOX_CANDIDATES", 8, lo=1)


def _request_retries() -> int:
    # Default 0 (Gemini defaults to 1): Cosmos calls are slow (~1-3s), so a retry
    # would routinely blow the reasoner envelope. The trigger loop retries anyway.
    return _int_env("COSMOS_REQUEST_RETRIES", 0, lo=0)


def max_box_candidates() -> int:
    """Public accessor for COSMOS_MAX_BOX_CANDIDATES (max YOLO boxes sent to Cosmos)."""
    return _max_box_candidates()


def config() -> Dict[str, Any]:
    """Return public Cosmos configuration values (safe for status snapshots).
    Never includes the API key or the full base URL."""
    return {
        "base_url_set": bool(base_url()),
        "api_key_present": bool(_api_key()),
        "max_output_tokens": _max_output_tokens(),
        "temperature": _temperature(),
        "max_box_candidates": _max_box_candidates(),
        "max_image_side": _max_image_side(),
        "http_timeout_ms": _http_timeout_ms(),
        "probe_timeout_ms": _probe_timeout_ms(),
        "probe_ttl_ms": _probe_ttl_ms(),
        "request_retries": _request_retries(),
    }


# ---------------------------------------------------------------------------
# Reachability probe (throttled; never raises)
# ---------------------------------------------------------------------------

_PROBE_CACHE: Dict[str, Any] = {"ts": 0, "ok": False, "error": None, "base": ""}


def reset_probe_cache() -> None:
    """Clear the throttled probe verdict (tests / vlm_reasoner.reset())."""
    _PROBE_CACHE.update(ts=0, ok=False, error=None, base="")


def _headers() -> Dict[str, str]:
    headers = {"Content-Type": "application/json"}
    key = _api_key()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def _probe(base: str) -> Dict[str, Any]:
    """GET {base}/models once per COSMOS_PROBE_TTL_MS. Returns {ok, error}."""
    now = int(time.time() * 1000)
    if (_PROBE_CACHE["base"] == base
            and (now - _PROBE_CACHE["ts"]) < _probe_ttl_ms()):
        return {"ok": _PROBE_CACHE["ok"], "error": _PROBE_CACHE["error"]}
    ok, error = False, None
    try:
        import httpx  # lazy -- already a worker dep, never at module import
        r = httpx.get(f"{base}/models", headers=_headers(),
                      timeout=max(0.2, _probe_timeout_ms() / 1000.0))
        if r.status_code == 200:
            ok = True
        else:
            error = f"Cosmos endpoint probe failed: HTTP {r.status_code} from {base}/models"
    except Exception as exc:  # noqa: BLE001 -- probe must never raise
        error = f"Cosmos endpoint unreachable: {type(exc).__name__}: {exc}"
    _PROBE_CACHE.update(ts=now, ok=ok, error=error, base=base)
    return {"ok": ok, "error": error}


# ---------------------------------------------------------------------------
# Reasoning-trace stripping + response text extraction
# ---------------------------------------------------------------------------

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)


def _strip_reasoning(text: str) -> str:
    """Remove <think>…</think> traces and unwrap <answer>…</answer> so JSON
    extraction never picks a draft object out of the chain-of-thought."""
    if not text:
        return text
    m = _ANSWER_RE.search(text)
    if m:
        return m.group(1).strip()
    stripped = _THINK_RE.sub("", text)
    # Unterminated think trace (truncated output): keep the tail after the tag
    # only if it contains something; otherwise return the original for logging.
    if "<think>" in stripped.lower():
        tail = stripped[stripped.lower().rfind("<think>") + len("<think>"):]
        stripped = tail if tail.strip() else stripped
    return stripped.strip()


def _message_text(payload: Dict[str, Any]) -> str:
    """Pull the answer text out of an OpenAI-compatible chat response. With
    vLLM's --reasoning-parser the answer is message.content and the think trace
    is message.reasoning_content; fall back to the latter if content is empty."""
    try:
        message = (payload.get("choices") or [{}])[0].get("message") or {}
    except (AttributeError, IndexError, TypeError):
        return ""
    content = message.get("content") or ""
    if not str(content).strip():
        content = message.get("reasoning_content") or ""
    return str(content)


# ---------------------------------------------------------------------------
# Adapter builder
# ---------------------------------------------------------------------------

# ADDITIVE system preamble: the shared user prompt (vlm_reasoner) is unchanged.
# Gemini receives the schema out-of-band via structured output; an
# OpenAI-compatible endpoint needs it in-band so hazard_type / evidence_code
# literals are exact. Guided decoding (response_format) is also requested and
# degrades gracefully when the server rejects it.
_SYSTEM_PREAMBLE = (
    "You are an HSE box risk classifier. Respond with ONLY one valid JSON object "
    "matching this JSON schema -- no markdown, no code fences, no prose, and no "
    "reasoning text in the final answer:\n"
)


def _system_preamble() -> str:
    schema = GeminiBoxDecisionResponse.model_json_schema()
    return _SYSTEM_PREAMBLE + json.dumps(schema, separators=(",", ":"))


def _image_data_url(image: Any, max_side: int) -> Optional[str]:
    """Encode a PIL image as a base64 JPEG data URL (None on any failure)."""
    if image is None:
        return None
    try:
        from PIL import Image as _PILImage
        if not isinstance(image, _PILImage.Image):
            raise TypeError(f"expected PIL Image, got {type(image)}")
        if max(image.size) > max_side:
            image.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=85)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except Exception as exc:  # noqa: BLE001
        log.warning("cosmos: image encode failed: %s", exc)
        return None


# response_format ladder: strictest first, degrade on HTTP 400 and remember the
# level that worked so later calls skip the failing shapes.
def _response_formats() -> List[Optional[Dict[str, Any]]]:
    schema = GeminiBoxDecisionResponse.model_json_schema()
    return [
        {"type": "json_schema",
         "json_schema": {"name": "box_decision", "schema": schema}},
        {"type": "json_object"},
        None,
    ]


def build_adapter() -> Dict[str, Any]:
    """Build and return a Cosmos generate adapter dict.

    Returns {available, generate, model_id, diagnostics, error}. Never raises.
    available=False (with a clear error) when COSMOS_BASE_URL is unset or the
    endpoint fails the throttled reachability probe.
    """
    mid = model_id()
    diagnostics: Dict[str, Any] = {"serve_backend": "openai_compatible"}
    base = base_url()
    if not base:
        return {
            "available": False,
            "error": "COSMOS_BASE_URL is not set",
            "generate": None,
            "model_id": mid,
            "diagnostics": diagnostics,
        }

    probe = _probe(base)
    if not probe["ok"]:
        return {
            "available": False,
            "error": probe.get("error") or "Cosmos endpoint unreachable",
            "generate": None,
            "model_id": mid,
            "diagnostics": diagnostics,
        }

    max_side = _max_image_side()
    retries = _request_retries()
    rf_state = {"index": 0}  # first response_format level known to work

    def generate(prompt: str, image: Any) -> Any:
        """POST {base}/chat/completions; return a validated dict or raw text.

        Returns GeminiBoxDecisionResponse.model_dump() when validation succeeds
        (caller skips re-parsing); else the reasoning-stripped raw string for
        vlm_reasoner._extract_json(). Raises CosmosUnavailableError on
        connection errors / timeouts / 5xx / 429 (caller maps to
        reasoner_status='unavailable'); RuntimeError otherwise.
        """
        import httpx  # lazy

        content: List[Dict[str, Any]] = []
        data_url = _image_data_url(image, max_side)
        if data_url:
            content.append({"type": "image_url", "image_url": {"url": data_url}})
        content.append({"type": "text", "text": prompt})
        messages = [
            {"role": "system", "content": _system_preamble()},
            {"role": "user", "content": content},
        ]
        body_base = {
            "model": mid,
            "messages": messages,
            "temperature": _temperature(),
            "max_tokens": _max_output_tokens(),
        }
        timeout_s = max(1.0, _http_timeout_ms() / 1000.0)
        formats = _response_formats()

        last_exc: Optional[Exception] = None
        last_unavailable = False
        for attempt in range(retries + 1):
            rf_index = rf_state["index"]
            while rf_index < len(formats):
                body = dict(body_base)
                if formats[rf_index] is not None:
                    body["response_format"] = formats[rf_index]
                try:
                    r = httpx.post(f"{base}/chat/completions", headers=_headers(),
                                   json=body, timeout=timeout_s)
                    if r.status_code == 400 and rf_index < len(formats) - 1:
                        # Server rejected this response_format shape; degrade and
                        # remember so later calls skip it.
                        log.info("cosmos: response_format level %d rejected (400); degrading",
                                 rf_index)
                        rf_index += 1
                        rf_state["index"] = rf_index
                        continue
                    if r.status_code >= 500 or r.status_code == 429:
                        raise CosmosUnavailableError(
                            f"Cosmos endpoint HTTP {r.status_code}")
                    r.raise_for_status()
                    raw_text = _strip_reasoning(_message_text(r.json()))
                    try:
                        return GeminiBoxDecisionResponse.model_validate_json(
                            raw_text).model_dump()
                    except Exception:  # noqa: BLE001 -- fall back to raw string
                        return raw_text
                except CosmosUnavailableError as exc:
                    last_exc, last_unavailable = exc, True
                    break
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_exc, last_unavailable = exc, True
                    break
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
                    break
            if attempt < retries:
                log.warning("cosmos: attempt %d failed: %s", attempt + 1, last_exc)
        if last_unavailable:
            raise CosmosUnavailableError(
                f"Cosmos unavailable after {retries + 1} attempt(s): {last_exc}"
            ) from last_exc
        raise RuntimeError(
            f"Cosmos generate failed after {retries + 1} attempt(s): {last_exc}")

    return {
        "available": True,
        "error": None,
        "generate": generate,
        "model_id": mid,
        "diagnostics": diagnostics,
    }
