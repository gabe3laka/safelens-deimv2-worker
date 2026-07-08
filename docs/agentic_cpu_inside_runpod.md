# CPU agentic layer inside the RunPod worker (`/agent/*`)

`agentic_cpu/` is a CPU-only agentic orchestration layer mounted into the same
FastAPI app under `/agent/*`. It drafts QHSE artefacts (risk assessments, audit
findings, CAPAs, training, safety observations, dataset candidates) from the
**structured detection JSON** the app already has — it never runs inference and
imports no GPU dependency.

## Routes

| Method | Path | Purpose | Approval |
| --- | --- | --- | --- |
| GET | `/agent/health` | liveness + enabled/mode/queue | — |
| GET | `/agent/ready` | agent-layer readiness | — |
| POST | `/agent/company/profile/extract` | structured company profile from text | none (informational) |
| POST | `/agent/safety-observation/draft` | observation -> incident draft | required |
| POST | `/agent/risk-assessment/draft` | 5x5 risk assessment draft | required |
| POST | `/agent/audit/draft` | internal HSE audit findings draft | required |
| POST | `/agent/capa/draft` | CAPA draft | required |
| POST | `/agent/training/draft` | toolbox talk + completion-record draft | required |
| POST | `/agent/vision-improvement/candidate` | dataset candidate proposal | required |
| POST | `/agent/approvals/preview` | render a draft for review | required |
| POST | `/agent/approvals/execute` | finalize an approved action | gate |
| GET | `/agent/jobs/{job_id}` | background job status/result | — |

## Approval model: Preview -> Human approval -> Execute -> Log

The agent NEVER finalizes a serious record on its own. Every serious draft is
`status="pending_approval"`, `requires_human_approval=true`. Approval-required
action types:

```
incident_create, incident_close, capa_create, risk_register_write,
risk_assessment_approve, audit_finding_send, training_record_create,
dataset_candidate_approve, model_deployment_approve
```

`POST /agent/approvals/execute` rejects an unapproved action:

```json
{ "ok": false, "error": "approval_required" }   // HTTP 403
```

With `approved: true` and an `approved_by` actor it finalizes and writes to the
action log:

```json
{ "ok": true, "action_id": "act_…", "status": "executed", "action": { … } }
```

## Bounded background jobs (never blocks `/detect`)

Draft routes run through `agentic_cpu.jobs`, a bounded thread pool **separate**
from the GPU path:

- `CPU_AGENT_MAX_INFLIGHT` — pool workers (default 2)
- `CPU_AGENT_QUEUE_MAX` — max queued+running; exceeding it returns
  `429 {"error": "queue_full"}`
- `CPU_AGENT_JOB_TIMEOUT_MS` — per-job hard timeout -> `{"status": "error",
  "error": "job_timeout"}`

Fast mock jobs complete inline and the route returns the draft (200) with a
`job_id`; long jobs return `202 {"status": "accepted", "job_id": …}` and the
caller polls `GET /agent/jobs/{job_id}`.

## Mock by default — no LLM key, no DB

- `CPU_AGENT_MODE=mock`, `CPU_AGENT_LLM_PROVIDER=mock`: agents build structured
  drafts deterministically; no API key required. An external provider (Qwen text/
  instruct, or OpenAI/Anthropic-compatible) can be configured at deploy time via
  env + a key in the environment (never baked into the image). See
  `agentic_cpu/llm.py`.

## Grounded drafting pipeline (deterministic → Qwen wording → review)

Draft routes run this pipeline (`agentic_cpu.agents.build_draft`) — **no LangGraph
yet**; the focus is context quality for Qwen, not orchestration:

```
dispatch (deterministic, grounded draft)
  -> context_builder.build_context_pack   (detection JSON, hazards, site/zone/asset,
                                            company SMS profile, ISO/NEBOSH/UAE refs,
                                            approved examples, output constraints)
  -> llm_rewrite_tools (optional Qwen)     (polishes ONLY whitelisted free-text)
  -> reviewer.review                       (pre-approval checklist + hard invariants)
  -> approvals.register                    (status=pending_approval, human-gated)
```

Everything after `dispatch` is best-effort: any failure degrades to the plain
deterministic draft. Human approval is unchanged — `approvals.execute()` with
`approved=true` remains the only finalization route.

### Structured standards references (no "to verify")

`agentic_cpu/knowledge/` holds deterministic reference maps — ISO 45001 clauses,
NEBOSH topic areas, UAE public HSE regs, and a `hazard_type → references` map.
`standards_tools.lookup_references(hazard_type, frameworks, country)` returns
structured references (clause/topic number, short factual title, plain-language
intent, source pointer, confidence). **No copyrighted ISO/NEBOSH text is stored.**
Risk-assessment rows and audit findings now carry `standard_references` +
`reference_status`; when a hazard cannot be mapped the field is
`reference_status: "needs_human_verification"` instead of a raw `to verify` string.

### Qwen (text/instruct) — free-text wording only

`CPU_AGENT_LLM_PROVIDER=qwen` points at any OpenAI-compatible server
(`CPU_AGENT_LLM_BASE_URL`, optional `CPU_AGENT_LLM_API_KEY`). Qwen may **only**
reword whitelisted free-text (narrative / summary / description / notes / SMS
free-text). It can never change `risk_score`, `risk_level`, `severity`,
`likelihood`, `bbox`, track IDs, alert status, approval status, provenance, or
source IDs — enforced by a whitelist in `llm_rewrite_tools` and re-checked by the
reviewer, which restores any drifted protected field from the deterministic
baseline. Qwen is a drafting model only: it never touches `/detect`, the risk
engine, the Gemini box-decision path, temporal reasoning, or any live HSE alert.

### Company SMS adapter + approved-example memory

`agentic_cpu/adapters/sms_formatter.py` maps a canonical draft into a company's
Safety Management System format (`CompanySmsProfile`: severity scale, category
map, required fields, output style) — deterministic mapping first, Qwen wording
only after. `agentic_cpu/memory/` stores **human-approved** drafts only (written on
`approvals.execute`) and feeds them back into the context pack, so drafts imitate
wording a competent person already accepted. It sits behind a pluggable
`MemoryStore` seam (`memory/base.py`): the default `file` store (`memory/file_store.py`,
in-process with optional atomic JSON persistence via `CPU_AGENT_MEMORY_FILE`) is
selected by `CPU_AGENT_MEMORY_PROVIDER=file`. The `cognee` graph+vector store drops
into the same interface with **zero pipeline changes** and the same failure-safe
fallback (store down → no examples → deterministic draft); see *Cognee memory
(Stage 0 = shadow)* below.

### Observability + evaluation (debuggable memory)

Every draft emits a structured `agent_draft` event (`agentic_cpu/observability.py`)
— action id, whether Qwen ran and which fields it changed, which approved examples
were recalled (by id + relevance score + source action), and the reviewer verdict —
and carries an auditable **`memory_context`** block so the human approver can see
exactly what influenced the draft before signing off (`used:false` with an empty
list when memory did not contribute). `agentic_cpu/eval/run_eval.py` runs a small
golden set through the pipeline and gates on the invariants that must never
regress: risk fields never move from the deterministic baseline, the reviewer
passes, grounding is present where expected, and no raw `to verify` leaks.

`agentic_cpu/knowledge/coverage_report.py` prints the standards-map coverage
(each known hazard → grounded vs `needs_human_verification`, with reference counts)
and fails on any **dangling reference** (a map entry pointing at an ISO clause /
NEBOSH topic / UAE reg that doesn't exist) — a CI-usable integrity gate for growing
the map deliberately. `agentic_cpu/adapters/sms_presets.py` carries illustrative
`CompanySmsProfile` presets and a `validate_preset()` reality-check that maps a real
draft and surfaces which required SMS fields the current draft can and cannot fill
(informing whether real filing is an API push or an export); the first real pilot
target becomes its own confirmed preset.

### Cognee memory (Phase 2, Stage 0 = shadow)

`CPU_AGENT_MEMORY_PROVIDER=cognee` selects the Cognee graph+vector memory — but in
**Stage 0 this is a shadow / read-only overlay that changes NO draft output.** The
registry returns a `ShadowMemoryStore` wrapping `primary=file` + `shadow=cognee`
(`memory/shadow_store.py`, `memory/cognee_store.py`):

- **File stays authoritative.** `recall()` returns the file store's results
  verbatim; Cognee is queried only to **log what it *would* have recalled**
  (`shadow_recall` — memory ids + scores) for offline comparison. A poisoned Cognee
  recall can never reach the context pack.
- **Dual-write.** On `approvals.execute(approved=true)` the approved draft is
  written to the file store **and** shadow-written to Cognee (`shadow_write`).
- **Truthful provenance.** `memory_context.provider` reports the provider that
  actually served recall, so it stays `file` in Stage 0 — the draft never claims
  Cognee shaped it. (`registry.active_provider()`.)
- **Fully local, failure-safe, bounded.** Cognee runs on local stores
  (SQLite/LanceDB/Kuzu) with local embeddings via Ollama — **no cloud, no network**.
  Cognee is lazy-imported, so the suite runs with it absent; if Cognee is
  missing/down/slow/erroring the shadow is silently inert (`health()=false`,
  `recall()=[]`, writes no-op) and every call is capped by `CPU_AGENT_COGNEE_TIMEOUT_S`
  so it can never delay a draft. **Only human-approved** actions are ever written.

Env (all optional; defaults keep the shadow inert until Cognee + Ollama exist):
`CPU_AGENT_COGNEE_DATASET`, `CPU_AGENT_COGNEE_DATA_DIR` (empty = Cognee default;
set to a mounted volume for durability), `CPU_AGENT_COGNEE_LLM_PROVIDER`/`_MODEL`,
`CPU_AGENT_COGNEE_EMBEDDING_PROVIDER`/`_MODEL`, `CPU_AGENT_COGNEE_OLLAMA_URL`,
`CPU_AGENT_COGNEE_TIMEOUT_S`. Later stages (recall-into-context, curated facts,
improve/forget, default) are **not** in this change.

### Reviewer checklist (before approval)

`agentic_cpu/agents/reviewer.py` runs before registration and flags: raw
`to verify` placeholders, missing required SMS fields, hazards lacking references
(and not marked for verification), any drift in severity/likelihood/risk score vs
the deterministic baseline (restored), a missing disclaimer, a missing human-
approval requirement, and unsupported legal/compliance claims. It never approves
or finalizes — the human still does.

## Durability (read this before production)

- `CPU_AGENT_ACTION_LOG_BACKEND=memory` and `CHECKPOINTER_BACKEND=memory` are
  **MVP defaults and NOT durable** — they are lost on worker restart.
- For production set them to `postgres` / `supabase` so the approval trail and any
  long-running graph state survive restarts. The `supabase`/`postgres` action-log
  paths are documented hooks in `agentic_cpu/action_log.py`; until a client is
  wired at deploy time they fall back to memory with a warning.
- Long approval workflows must NOT live only in RunPod memory — persist them
  externally (the worker container is ephemeral).

## Degrade first under GPU pressure

With `CPU_AGENT_DISABLE_ON_GPU_PRESSURE=true`, when
`gpu_vision.gpu_busy_ratio()` exceeds `CPU_AGENT_MAX_GPU_BUSY_RATIO` (0.85) the
agent routes return `503 degraded_gpu_pressure`. GPU vision keeps priority;
`/detect` is never throttled by the agent.

## CPU-only guarantee

`agentic_cpu` imports **no** `torch`, `torchvision`, `ultralytics`, `cv2`,
`transformers`, or vision loader. This is enforced by
`tests/test_agent_import_guard.py` (a clean-subprocess check) and re-checked in
the Docker build smoke test. If the agent needs vision data, it consumes the
detection JSON — it never imports a GPU module.

## Disable

`AGENTIC_CPU_ENABLED=false` — routes still exist; health/ready report
`enabled:false`; draft routes return `503 agentic_cpu_disabled`; vision unaffected.

Env reference: `runpod_env_reference.md`.
