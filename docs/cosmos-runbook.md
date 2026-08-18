# Cosmos Reason runbook — switchable Gemini alternative for the vision reasoner

NVIDIA **Cosmos-Reason2-8B** (Qwen3-VL-8B-Instruct base, NVIDIA Open Model
License) runs as a **separate RunPod endpoint** served by vLLM's
OpenAI-compatible API. The vision worker talks to it over HTTP only
(`risk/cosmos_reasoner.py`) — exactly like the Qwen text provider in
`agentic_cpu/llm.py`. Nothing about the vision image changes: no vLLM, no
transformers, no new GPU dependency, no VRAM contention with YOLO26, no cold
start impact.

**The flip is one env var, in either direction:**

```
REASONER_MODE=cosmos   # use Cosmos
REASONER_MODE=gemini   # use Gemini (the default)
```

Same box-decision prompt, same `GeminiBoxDecisionResponse` schema, same
`ReasonResponse` contract, same privacy blur, same human-review draft rules.
The app and Cloudflare are pass-throughs and need **no change**.

---

## 1. RunPod setup (Cosmos endpoint)

| Choice | Recommendation | Why |
| --- | --- | --- |
| GPU | **48 GB Ada/Hopper** (L40S, A6000-Ada) or H100; A100-40G also works | NVIDIA lists ≥32 GB for the 8B at bf16 (~17 GB weights + vision tower + KV cache). FP8 (Ada/Hopper/Blackwell only) roughly halves weight memory — but read §4 before quantizing anything. |
| Region | **Same region as the vision worker** | The worker adds one HTTP hop per reason call; keeping both pods in one region keeps that hop in the low tens of ms instead of hundreds. |
| Network volume | Mount at `/runpod-volume` | `HF_HOME=/runpod-volume/.cache/huggingface` persists the ~17 GB of weights so cold starts don't re-download them. |
| Image | `deploy/cosmos/Dockerfile` (or the stock template below) | Pinned vLLM, HF cache pre-pointed, reasoning parser enabled. |
| Port | 8000 (HTTP) | Expose via the RunPod proxy; the worker's `COSMOS_BASE_URL` points at it. |

**Option A — this repo's image:** build and push `deploy/cosmos/Dockerfile`.

**Option B — stock vLLM template (no custom image):** RunPod template with image
`vllm/vllm-openai:v0.11.0`, volume mount `/runpod-volume`, env
`HF_HOME=/runpod-volume/.cache/huggingface`, and container args:

```
vllm serve nvidia/Cosmos-Reason2-8B \
  --served-model-name nvidia/Cosmos-Reason2-8B \
  --host 0.0.0.0 --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --reasoning-parser qwen3 \
  --enable-prefix-caching
```

Notes:

- `--served-model-name` **must equal** the worker's `COSMOS_MODEL` (default
  `nvidia/Cosmos-Reason2-8B`) — it is the `model` field of every request.
- `--reasoning-parser qwen3` is required: Cosmos-Reason2 emits a
  chain-of-thought; the parser strips it server-side so `message.content` is
  the final JSON answer. (The worker also strips `<think>`/`<answer>` wrappers
  defensively, but don't rely on that.)
- `--max-model-len 8192` sits at the bottom of the model's recommended
  8192–16384 window — one image + the box-decision prompt fits easily and the
  KV cache stays small.
- To require auth, add `--api-key <secret>` here and set the same value as
  `COSMOS_API_KEY` on the vision worker.
- First boot downloads the weights into the volume (one-time, ~17 GB); verify
  with `curl -s http://<endpoint>/v1/models` → the served name must appear.

## 2. Env vars on the vision worker

Everything is env-only. Defaults preserve today's behavior (Gemini).

| Env | Default | Meaning |
| --- | --- | --- |
| `REASONER_MODE` | `gemini` | `cosmos` switches the box-decision reasoner to the Cosmos endpoint |
| `COSMOS_BASE_URL` | _(empty)_ | OpenAI-compatible base **including `/v1`**, e.g. `https://<pod>-8000.proxy.runpod.net/v1`. Empty ⇒ adapter unavailable (worker keeps running; `/detect` unaffected) |
| `COSMOS_MODEL` | `nvidia/Cosmos-Reason2-8B` | must match the endpoint's `--served-model-name` |
| `COSMOS_API_KEY` | _(unset)_ | optional bearer token; only if the endpoint enforces `--api-key` |
| `COSMOS_REASONER_TIMEOUT_MS` | `4000` | hard reasoner budget **in cosmos mode only** (Gemini keeps `REASONER_TIMEOUT_MS=2500`) |
| `COSMOS_REASONER_MIN_INTERVAL_MS` | `3500` | per-session trigger pacing **in cosmos mode only** (Gemini keeps `1500`) — never queue faster than Cosmos completes |
| `REASONER_SHADOW` | _(empty)_ | `cosmos` = shadow mode: live Gemini result + logged Cosmos comparison (§5) |

Secondary knobs (defaults are sensible): `COSMOS_HTTP_TIMEOUT_MS` (10000, inner
HTTP bound so shadow mode can measure true latency past the live envelope),
`COSMOS_MAX_OUTPUT_TOKENS` (2048 — CoT headroom), `COSMOS_TEMPERATURE` (0),
`COSMOS_MAX_IMAGE_SIDE` (512), `COSMOS_MAX_BOX_CANDIDATES` (8),
`COSMOS_REQUEST_RETRIES` (0), `COSMOS_PROBE_TIMEOUT_MS` (2000),
`COSMOS_PROBE_TTL_MS` (15000).

Failure behavior: endpoint down / cold-starting / 5xx / timeout ⇒
`reasoner_status="unavailable"` drafts, `/detect` completely unaffected, and the
worker re-probes (throttled) so it self-heals when the endpoint comes up — no
restart needed.

## 3. Switching (and the exact rollback)

- **Gemini → Cosmos:** set `REASONER_MODE=cosmos` + `COSMOS_BASE_URL=...` on the
  vision worker and restart it.
- **ROLLBACK — Cosmos → Gemini:** set `REASONER_MODE=gemini` on the vision
  worker and restart it. **That is the entire rollback.** No app deploy, no
  Cloudflare change, no image rebuild — the app consumes the same
  `scene_risks`/`ReasonResponse` shape either way and ignores `reasoner_model`.
  The Cosmos endpoint can stay up (idle) or be stopped afterwards.

## 4. ⚠️ Quantization warning — validate recall, never assume it

- **Allowed:** FP8 (Ada/Hopper/Blackwell) or NVFP4 (Blackwell). Published
  characterizations of NVFP4 on Cosmos-Reason keep accuracy within ~1–2 % of
  BF16/FP8 on most tasks.
- **Do NOT use NF4 / bitsandbytes 4-bit.** Published results on
  Cosmos-Reason-class VLMs show **catastrophic hazard-recall collapse** under
  NF4 — the model keeps producing fluent JSON while silently missing hazards,
  which is the worst possible failure mode for an HSE reasoner.
- Quantization changes what the model *sees*, so **recall must be validated,
  not assumed**: after ANY precision change (including FP8), rerun the §5
  benchmark and require hazard recall parity before the endpoint serves
  `REASONER_MODE=cosmos` live. When in doubt, serve BF16.

## 5. Latency + recall benchmark (before trusting Cosmos)

Shadow mode is the benchmark harness — it runs Cosmos on **real production
frames** next to live Gemini with zero risk to the demo:

1. On the vision worker set `REASONER_MODE=gemini` + `REASONER_SHADOW=cosmos` +
   `COSMOS_BASE_URL=...`; restart. Live behavior is unchanged (the live
   response is the Gemini result; shadow failures are swallowed).
2. Run normal site traffic for a representative window (≥ 200 shadow samples
   across day/night, busy/quiet periods).
3. Collect the `reasoner_shadow_compare` log lines. Each carries
   `live_status/live_latency_ms`, `shadow_status/shadow_latency_ms`, both model
   ids, and a `scene_risks_diff` (`only_live` / `only_shadow` /
   `level_mismatch`, keyed by `hazard_type@box`).
4. Compute, per provider:
   - **Latency:** p50 / p95 of `shadow_latency_ms` vs `live_latency_ms`.
     Gate: Cosmos p95 must fit `COSMOS_REASONER_TIMEOUT_MS` (raise the knob or
     fix the endpoint before flipping, otherwise live cosmos runs will time out).
   - **Recall vs Gemini:** treat Gemini's flagged `hazard_type@box` pairs as the
     reference: `recall = matched_pairs / gemini_pairs` (from `match_count` and
     `only_live`). Also review `only_shadow` (Cosmos-only findings — spot-check
     whether they are real hazards Gemini missed, i.e. candidate wins) and
     `level_mismatch` (severity calibration drift).
   - **Availability:** `shadow_status` distribution (`ok` vs
     `unavailable`/`timeout`/`json_parse_error` rates).
5. Flip `REASONER_MODE=cosmos` only when recall and error rates are acceptable
   on YOUR frames; keep the §3 one-env-var rollback ready. Repeat after any
   model, quantization, or vLLM version change.

Quick jq starting point over collected lines:

```bash
grep -o 'reasoner_shadow_compare {.*' worker.log | sed 's/^reasoner_shadow_compare //' \
 | jq -s '{samples: length,
           shadow_ok_rate: (map(select(.shadow_status=="ok"))|length)/length,
           shadow_p50: (map(.shadow_latency_ms)|sort|.[length/2|floor]),
           shadow_p95: (map(.shadow_latency_ms)|sort|.[length*0.95|floor]),
           gemini_pairs: (map(.scene_risks_diff.live_count)|add),
           matched: (map(.scene_risks_diff.match_count)|add),
           cosmos_only: (map(.scene_risks_diff.only_shadow|length)|add)}'
```

## 6. Ops notes

- `/debug/state` → reasoner block shows `mode`, `model_id`,
  `serve_backend=openai_compatible`, the cosmos config, and (in shadow mode)
  `shadow_stats` {runs, failures, last}.
- The worker's probe (`GET /v1/models`) is throttled by `COSMOS_PROBE_TTL_MS`;
  an unavailable Cosmos adapter is deliberately **not** cached, so a
  cold-starting endpoint becomes available without a worker restart.
- Cosmos calls carry the same privacy guarantee as Gemini: frames are
  person-blurred (`PRIVACY_BLUR_ENABLED`) **before** they reach any model.
- Keep `GEMINI_API_KEY` configured even while on Cosmos — it is what makes the
  §3 rollback instant.
