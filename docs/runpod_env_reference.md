# RunPod env reference — temporal perception + CPU agent

All knobs are env vars (set in the Dockerfile defaults; override at deploy time).
None require a real LLM key or DB to run in mock mode. Secrets are NEVER baked
into the image.

`VLM_REASONER_ENABLED` remains `false` in the image defaults for safety. Set it
to `true` explicitly for live RunPod heartbeat deployments.

## Temporal VLM perception (GPU side)

| Env | Default | Meaning |
| --- | --- | --- |
| `TEMPORAL_REASONING_ENABLED` | `true` (code default `false`) | master switch; off = legacy `/detect` shape |
| `TEMPORAL_MEMORY_WINDOW_FRAMES` | `45` | per-track history depth |
| `TEMPORAL_MEMORY_TTL_MS` | `30000` | session sub-record TTL (falls back to `SESSION_TTL_MS`) |
| `TEMPORAL_MAX_ACTIVE_SESSIONS` | `64` | bounded active temporal sessions |
| `TEMPORAL_STORE_KEYFRAMES` | `false` | never persist raw frames (keep false) |
| `TEMPORAL_REASONING_TRIGGER_MIN_INTERVAL_MS` | `1500` | min interval between VLM triggers per session |
| `TEMPORAL_REASONING_MAX_ASYNC_JOBS` | `1` | global cap on concurrent temporal reasoning jobs |
| `TEMPORAL_LABEL_FLIP_WINDOW_FRAMES` | `8` | window for label-instability detection |
| `SCENE_CONTEXT_ENABLED` | `true` | enable scene-context refresh |
| `SCENE_CONTEXT_REFRESH_MS` | `2000` | periodic scene-context refresh interval |
| `SCENE_HINT_ENABLED` | `true` | honor `scene_hint`/`site_context` from the request |
| `CONTEXTUAL_SUPPRESSION_ENABLED` | `true` | allow indoor suppression of vehicle FPs |
| `SEMANTIC_CORRECTION_ENABLED` | `true` | enable perception corrections |
| `SEMANTIC_CORRECTION_LOW_CONF_THRESHOLD` | `0.35` | low-confidence threshold |
| `OBJECT_EDGE_RISK_ENABLED` | `true` | enable deterministic object-near-edge risk |
| `OBJECT_EDGE_DISTANCE_THRESHOLD` | `0.10` | normalized near-edge distance |
| `OBJECT_EDGE_HISTORY_FRAMES` | `6` | frames used for edge-motion |
| `REASONER_RESULT_STALE_MS` | `8000` | age after which a cached reasoner result is `stale` |
| `REASONER_LATEST_WINS` | `true` | newest-frame replacement queue when a job is running |
| `REASONER_PENDING_FRAME_MAX_AGE_MS` | `2500` | drop pending frame if it is too old to run |
| `REASONER_HUMAN_REVIEW_SCORE` | `10` | risk score at/above which escalation favours human review |
| `GPU_REASONER_MAX_INFLIGHT` | `1` | bounded GPU reasoner slots (drop-if-busy) |

The temporal VLM reuses the `risk.vlm_reasoner` model knobs: `VLM_REASONER_ENABLED`
(default `true`), `REASONER_MODE` (`gemini`|`cosmos`|`mock`|`disabled`; `qwen_vl`/`deepseek_vl2` degrade to `unavailable`),
`REASONER_MIN_INTERVAL_MS`, `PRIVACY_BLUR_ENABLED`, etc.
(see the Dockerfile / `docs/runbook.md`).

### Live heartbeat reasoner defaults (Gemini API)

| Env | Default | Meaning |
| --- | --- | --- |
| `GEMINI_MODEL_ID` | `gemini-2.5-flash` | live Gemini model (API-only, no weights) |
| `GEMINI_TIMEOUT_MS` | `12000` | hard budget for Gemini API calls |
| `GEMINI_MAX_OUTPUT_TOKENS` | `1024` | max tokens in Gemini JSON response |
| `GEMINI_TEMPERATURE` | `0` | deterministic Gemini output |
| `GEMINI_MAX_IMAGE_SIDE` | `512` | pre-processor image resize cap |
| `GEMINI_MAX_DETECTED_LABELS` | `20` | max detector labels sent in Gemini prompt |
| `GEMINI_REQUEST_RETRIES` | `1` | retries on transient Gemini API error |
| `QWEN_VL_DEEP_MODEL_ID` | `Qwen/Qwen2.5-VL-7B-Instruct` | inert future/deep/offline placeholder only |
| `QWEN_VL_DEEP_ENABLED` | `false` | guardrail; no live dual-model load |
| `REASONER_MAX_IMAGE_SIDE` | `512` | pre-processor image resize cap |
| `REASONER_TIMEOUT_MS` | `2500` | hard budget for async reasoner calls |
| `REASONER_MIN_INTERVAL_MS` | `1500` | per-session trigger throttle |
| `REASONER_CACHE_TTL_MS` | `10000` | cached draft freshness window |
| `REASONER_TRIGGER_LEVEL` | `YELLOW` | trigger floor for live heartbeat |
| `REASONER_MAX_WORKERS` | `1` | single-worker reasoner |
| `REASONER_MATCH_IOU_MIN` | `0.20` | min IoU for VLM-to-detector linkage |
| `REASONER_MATCH_CENTER_DIST_MAX` | `0.20` | max normalized center distance for linkage |
| `REASONER_LINKED_RISK_TTL_MS` | `8000` | linked overlay freshness (operators may lower to `3500` to cut stale yellow carryover) |
| `REASONER_UNMATCHED_CANDIDATE_TTL_MS` | `5000` | unmatched advisory candidate freshness |

### Cosmos Reason reasoner (switchable Gemini alternative)

`REASONER_MODE=cosmos` points the SAME box-decision pipeline (prompt, schema,
privacy blur, draft contract) at an NVIDIA Cosmos-Reason2-8B endpoint served by
vLLM's OpenAI-compatible API on a **separate** pod — HTTP only, no new GPU dep in
the vision image. Rollback is `REASONER_MODE=gemini` + worker restart (no app or
Cloudflare change). Full setup, quantization warning (FP8/NVFP4 only — never
NF4), and the latency/recall benchmark: `docs/cosmos-runbook.md`.

| Env | Default | Meaning |
| --- | --- | --- |
| `COSMOS_BASE_URL` | _(empty)_ | OpenAI-compatible base incl. `/v1` (e.g. `https://<pod>-8000.proxy.runpod.net/v1`); empty ⇒ adapter unavailable, `/detect` unaffected |
| `COSMOS_MODEL` | `nvidia/Cosmos-Reason2-8B` | must match the endpoint's `--served-model-name` |
| `COSMOS_API_KEY` | _(unset)_ | optional bearer token (endpoint `--api-key`); never baked into the image |
| `COSMOS_REASONER_TIMEOUT_MS` | `4000` | hard reasoner budget in **cosmos mode only** (gemini keeps `REASONER_TIMEOUT_MS`=2500) |
| `COSMOS_REASONER_MIN_INTERVAL_MS` | `3500` | per-session pacing in **cosmos mode only** (gemini keeps 1500) |
| `COSMOS_HTTP_TIMEOUT_MS` | `10000` | inner HTTP bound per chat call (lets shadow mode measure true latency) |
| `COSMOS_MAX_OUTPUT_TOKENS` | `2048` | headroom for Cosmos chain-of-thought before the JSON answer |
| `COSMOS_TEMPERATURE` | `0` | deterministic output |
| `COSMOS_MAX_IMAGE_SIDE` | `512` | pre-processor image resize cap |
| `COSMOS_MAX_BOX_CANDIDATES` | `8` | max YOLO boxes sent to Cosmos |
| `COSMOS_REQUEST_RETRIES` | `0` | retries per call (0: a retry would blow the envelope; the trigger loop retries anyway) |
| `COSMOS_PROBE_TIMEOUT_MS` | `2000` | reachability probe (`GET /v1/models`) budget |
| `COSMOS_PROBE_TTL_MS` | `15000` | min interval between probes while the endpoint is down (self-heals on cold start) |
| `REASONER_SHADOW` | _(empty)_ | `cosmos` = run Cosmos in parallel with live Gemini, log `reasoner_shadow_compare` (latencies + scene_risks diff), return ONLY the Gemini result; zero live-path impact |

## Primary risk focus filtering (shadow-mode by default)

When Gemini marks the **primary** object causing a risk (e.g. a plant pot near an
edge), only that object stays yellow; nearby **context/support** boxes (table,
chair) are treated as non-yellow unless they carry their own independent risk. A
short-lived per-session focus cache is validated against the **current frame**
before it may suppress anything, so a stale VLM "yellow" cannot survive once the
live frame no longer supports the risk.

Safety properties: the focus cache stores **metadata only** (track/detection id,
hazard_type, risk_level, confidence, timestamps) — never images, crops, base64
frames, or full Gemini text. It is keyed by `session_id + hazard_type +
track_id/detection_id` — **never** by semantic label (the semantic label cache
stays purely descriptive and never creates risk). Filtering applies only to
`object_near_edge`, `falling_object`, `blocked_path`, `broken_object`; it never
touches `ppe_missing`/`worker_near_vehicle`/`unsafe_interaction`/`fire`/`smoke` or
independent `RED`/`ORANGE` risks. TTL is intentionally shorter than the semantic
label cache because it affects which boxes stay yellow.

| Env | Default | Meaning |
| --- | --- | --- |
| `PRIMARY_RISK_FOCUS_ENABLED` | `true` | master switch for the focus cache + filter |
| `PRIMARY_RISK_FOCUS_APPLY_ENABLED` | `false` | shadow mode; `true` lets the filter mark context risks `candidate_only` |
| `PRIMARY_RISK_FOCUS_TTL_MS` | `3500` | focus entry lifetime (shorter than the semantic label cache) |
| `PRIMARY_RISK_FOCUS_MIN_CONFIDENCE` | `0.65` | min Gemini confidence to store a primary focus |
| `PRIMARY_RISK_FOCUS_REQUIRE_CURRENT_DETERMINISTIC_SUPPORT` | `true` | a cached focus needs current-frame deterministic support of the same hazard linked to the same track |
| `PRIMARY_RISK_CONTEXT_SUPPRESS_ENABLED` | `true` | enable context-risk suppression logic |
| `PRIMARY_RISK_CONTEXT_SUPPRESS_APPLY_ENABLED` | `false` | shadow mode; `true` actually suppresses context risks from stamping |

Both apply flags are `false` on first deploy (shadow mode): the worker logs
`primary_risk_context_would_suppress_count` but does not change `scene_risks` or
entity stamping. Recommended companion override: `REASONER_LINKED_RISK_TTL_MS=3500`
to reduce stale VLM yellow carryover (env-only; the code defaults safely if unset).
New `detect` log fields: `primary_risk_focus_cache_size`,
`primary_risk_focus_update_count`, `primary_risk_focus_valid_count`,
`primary_risk_focus_expired_count`, `primary_risk_focus_current_support_miss_count`,
`primary_risk_context_suppressed_count`, `primary_risk_context_would_suppress_count`,
`primary_risk_focus_shadow_mode`, `reasoner_linked_risk_ttl_ms`.

## CPU agent

| Env | Default | Meaning |
| --- | --- | --- |
| `AGENTIC_CPU_ENABLED` | `true` (code default `false`) | master switch; routes always exist, behaviour gated |
| `CPU_AGENT_MODE` | `mock` | `mock` = deterministic, no LLM key |
| `CPU_AGENT_MAX_INFLIGHT` | `2` | CPU agent thread-pool workers (separate from GPU) |
| `CPU_AGENT_QUEUE_MAX` | `16` | max queued+running; exceeding -> HTTP 429 `queue_full` |
| `CPU_AGENT_JOB_TIMEOUT_MS` | `30000` | per-job hard timeout -> structured error |
| `CPU_AGENT_REQUIRE_APPROVAL` | `true` | serious actions require explicit approval to execute |
| `CPU_AGENT_ACTION_LOG_BACKEND` | `memory` | `memory` (not durable) \| `postgres` \| `supabase` |
| `CHECKPOINTER_BACKEND` | `memory` | graph/checkpoint state backend (`memory` not durable) |
| `CPU_AGENT_MEMORY_PROVIDER` | `file` | approved-example retrieval memory: `file` (default) \| `cognee` (planned) |
| `CPU_AGENT_MEMORY_FILE` | _(empty)_ | JSON path for the `file` store; durable only on a mounted volume (empty = in-process, not durable) |
| `CPU_AGENT_MEMORY_MAX` | `500` | max approved examples retained by the `file` store |
| `CPU_AGENT_LLM_PROVIDER` | `mock` | `mock` \| `qwen` \| `openai` \| `azure-openai` \| `anthropic` |
| `CPU_AGENT_LLM_MODEL` | `mock` | model id for a real provider (e.g. `qwen2.5-7b-instruct`) |
| `CPU_AGENT_LLM_BASE_URL` | _(empty)_ | OpenAI-compatible base URL for `qwen` (vLLM/Ollama/RunPod/LM Studio), e.g. `http://.../v1` |
| `CPU_AGENT_LLM_API_KEY` | _(unset)_ | optional key for `qwen`; many local servers need none — set at deploy time, never baked |
| `CPU_AGENT_LLM_TIMEOUT_S` | `20` | per-call timeout for a real LLM provider |
| `CPU_AGENT_DISABLE_ON_GPU_PRESSURE` | `true` | CPU agent degrades first under GPU pressure |
| `CPU_AGENT_MAX_GPU_BUSY_RATIO` | `0.85` | GPU-busy ratio above which the agent degrades |

A real LLM provider also needs a key in the environment (e.g. `OPENAI_API_KEY` /
`ANTHROPIC_API_KEY`, or the optional `CPU_AGENT_LLM_API_KEY` for `qwen`) — set at
deploy time, never baked into the image. `qwen` is a **text/instruct** drafting
model (agentic wording only); it is not a vision model and never touches `/detect`,
Gemini, or any live reasoning path. On any Qwen error the agents degrade to the
deterministic draft, so a report is always produced without a key.

## Production notes

- Set `WORKER_SHARED_SECRET` at deploy time (auth is disabled when unset).
- Switch `CPU_AGENT_ACTION_LOG_BACKEND` and `CHECKPOINTER_BACKEND` off `memory`
  for a durable approval trail (the container is ephemeral).
- Weights for the VLM resolve at runtime into the model cache / volume; they are
  never downloaded at build or baked into the image.
- To turn the CPU agent off entirely: `AGENTIC_CPU_ENABLED=false` (vision
  unaffected). To turn temporal perception off: `TEMPORAL_REASONING_ENABLED=false`
  (legacy `/detect` shape).

## New `/metrics` series

```
safelens_gpu_detect_latency_ms
safelens_gpu_reasoner_jobs_inflight
safelens_gpu_reasoner_jobs_dropped_total
safelens_temporal_triggers_total
safelens_cpu_agent_jobs_inflight
safelens_cpu_agent_queue_depth
safelens_cpu_agent_jobs_completed_total
safelens_cpu_agent_jobs_failed_total
safelens_cpu_agent_approval_required_total
```
