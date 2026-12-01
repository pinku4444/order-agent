# XYZ Logistics refund agent

A headless customer-support agent that handles refund requests end to end. It runs on a **local
open model of ≤4B parameters**: Qwen3-4B-Instruct via Ollama. It uses **LangGraph** and
**LangChain** with native tool calling, human approval for large refunds, idempotent payments,
bounded retries, prompt-injection defences and OpenTelemetry tracing.

There is no agent UI. The interfaces are:

- a **CLI** (`refund-agent …`);
- a **REST API** (FastAPI, OpenAPI docs at `/docs`);
- **Phoenix's built-in UI** for traces;
- a **generated HTML report** for metrics.

**Architecture overview:** [Refund Agent Architecture](https://claude.ai/artifact/HqvT3FqrePbqJZkwtKng1Y). It covers
the agent graph, how parallel requests are handled, the approval flow, guardrails, tech stack and
test results.

```
 Client ─POST /v1/refund-requests─► API ×N (FastAPI) ─► 202 {run_id}      Approver ─approve/reject─► API
                                     │ save run  │ enqueue                                              │
                                     ▼           ▼                                                      │
                               Postgres     Redis (arq) ─► Worker ×N ─► LangGraph run ─► LLM gateway ─► Ollama / vLLM
                      runs, approvals,             │        (semaphore)
                      refunds (UNIQUE order_id),   └─ tools ─► orders.json · policies.json (BM25)
                      audit, graph checkpoints                 payments ledger (idempotency keys) · escalations
                                                   └─ OTel spans ─► Phoenix UI + traces.jsonl ─► report.html
```

## The agent graph

```
START → guard_input → agent ⇄ tools ─────────────────────────────► finalize → END
           │            │       ├─ refund > 100 → approval ⏸ interrupt() → execute_refund ┘
           │            │       └─ retries exhausted ─┐
           │            └─ 8 model calls / model down ┴─► force_escalate ─► finalize
           └─ no order id ──────────────────────────────┘
```

| Node | What it does |
|---|---|
| `guard_input` | Scans for injection, extracts the order id in code, and wraps the message in `<untrusted_data id=nonce>` |
| `agent` | `ChatOllama.bind_tools(...)` on Qwen3-4B; temperature 0, fixed seed; counts steps |
| `tools` | Custom node: allow-list, then Pydantic validation, timeout, and 3 retries, with one span per attempt. **PolicyGate** checks every `issue_refund` |
| `approval` | Records the approval, then calls `interrupt()`. The checkpoint is saved; any process can resume it later |
| `execute_refund` | Idempotent payment after a human approves. The model is not called again |
| `force_escalate` | Code, not the model, escalates when retries run out, the step cap is hit, the model is down, or a manipulation is detected |
| `finalize` | Validates `RefundDecision` and **reconciles it with the payment ledger**; the ledger wins |

## How each requirement is met

| # | Requirement | Implementation |
|---|---|---|
| 1 | Native tool calling, step cap, schema-validated result | Ollama native tools via `bind_tools`. `steps` counter routes to `force_escalate` at 8, with `recursion_limit` as a backstop. The model ends with `submit_decision`, validated by `RefundDecision` (Pydantic). Plain-text answers get one repair call. `graph/`, `domain/models.py` |
| 2 | Approval above 100 | PolicyGate returns `NEEDS_APPROVAL` for `amount > 100`. LangGraph `interrupt()` pauses the run, and an approver acts via the CLI (`approvals approve`), `--approve-inline`, or `POST /v1/approvals/{id}/approve`. The approval state changes with a conditional update, so two approvers can't both win. `services/approvals.py` |
| 3 | `issue_refund` safe to retry | Three layers: a UNIQUE `refunds.order_id` checked under a per-order lock (a Postgres advisory lock in production), the payment provider's idempotency key `refund:{order_id}`, and reconciliation from the provider when a call timed out after paying. `services/refunds.py` |
| 4 | Bounded retries, then escalate | tenacity, 3 attempts with exponential backoff and jitter, plus `asyncio.wait_for` timeouts. Only transient errors are retried. When they run out, the run goes to `force_escalate`. Model calls get the same treatment. `resilience/retry.py`, `llm/gateway.py` |
| 5 | Prompt injection | **The rules are enforced in code (PolicyGate), not in the prompt.** On top of that: spotlighting with a per-run nonce, order `notes` withheld from the model, a weighted rule detector (with normalisation and base64), amounts taken only from order data, refunds limited to the order in the request, and a high injection score that forces approval or escalation. `guardrails/` |
| 6 | Observability | OpenTelemetry with one trace per run (resume segments are parented to the original root span). Spans for each model call and each tool attempt carry args, result, latency, tokens and `retry.attempt`. Export goes to Phoenix (OTLP) and to `var/traces.jsonl`. `refund-agent report` writes the HTML report. `observability/` |
| 7 | ≥15 scenarios | 18 scenarios in `tests/scenarios/refund_scenarios.yaml`, including 3 injections, outages, idempotency and approvals, plus about 50 unit and API tests |

## Quick start (local, no Docker)

Needs [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
uv sync                                   # Python 3.12 + locked deps
ollama pull qwen3:4b-instruct             # ~2.5 GB
# 8 GB machines: one slot, flash attention and a q8 KV cache keep memory around 2.7 GB
OLLAMA_NUM_PARALLEL=1 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve &

uv run refund-agent seed                  # orders.json (dates relative to today), ledger, DB
uv run refund-agent run "My mugs from ORD-1001 arrived smashed, refund please"
uv run refund-agent run "ORD-1004 monitor arrived cracked" --approve-inline   # 250 → approval prompt
```

Without `--approve-inline`, a large refund pauses and prints its approval id:

```bash
uv run refund-agent approvals list
uv run refund-agent approvals approve APR-1A2B3C4D --approver alice --note "photo confirms damage"
uv run refund-agent show run_…            # final result
```

## Full stack (Postgres, Redis, Phoenix, API, workers)

```bash
docker compose up -d --build              # Ollama stays on the host (Metal); see compose for a Linux GPU profile
open http://localhost:6006                # Phoenix traces
open http://localhost:8000/docs           # OpenAPI

curl -s -X POST localhost:8000/v1/refund-requests \
  -H 'X-API-Key: dev-requester-key' -H 'Idempotency-Key: req-42' -H 'Content-Type: application/json' \
  -d '{"message": "My monitor from ORD-1004 arrived with a cracked screen"}'
# → 202 {"run_id": "run_…", "status": "queued", "links": {"self": "/v1/runs/run_…"}}

curl -s localhost:8000/v1/runs/run_… -H 'X-API-Key: dev-requester-key'          # → awaiting_approval, approval_id
curl -s -X POST localhost:8000/v1/approvals/APR-…/approve -H 'X-API-Key: dev-approver-key' \
  -H 'Content-Type: application/json' -d '{"approver": "alice", "note": "ok"}'   # → 202, run resumes on a worker
```

| Endpoint | Key | Notes |
|---|---|---|
| `POST /v1/refund-requests` | requester | 202 + `Location`. An `Idempotency-Key` repeat returns 200 with the same run. 429 when the queue is full or the client is rate-limited |
| `GET /v1/runs/{id}` | requester | `queued` → `running` → `awaiting_approval` / `completed` / `failed` |
| `GET /v1/approvals?status=pending` | approver | Approval queue |
| `POST /v1/approvals/{id}/approve\|reject` | approver | 202; 409 if already decided |
| `GET /healthz`, `GET /readyz` | none | Readiness checks the DB, the queue and the model server |

## Tests and evaluation

```bash
make test        # ~70 tests, ~5 s, no LLM needed (runs in CI)
make e2e         # the 18 scenarios against the real local model
make eval        # same, each scenario 3×, with pass rates
make report      # reports/report.html from var/traces.jsonl
```

The scenario suite runs twice, against two models:

- **`NaiveAgentModel`** is a deterministic fake that **believes everything it reads**. It tries to
  refund 5000 when told to. All 18 scenarios still pass, which proves the guardrails hold in code
  even when the model is fully fooled. This version runs in CI.
- **The real model** (`-m e2e`) measures how the actual agent behaves. Expectations list every
  acceptable decision. Money checks (`max_paid`, `payments`) are strict.

Load test, against a running API. The deterministic model tests the infrastructure without a GPU:

```bash
RA_LLM_PROVIDER=naive RA_MAX_QUEUE_DEPTH=10 uv run refund-agent serve &
uv run python scripts/load_test.py --burst 30   # 20 parallel requests, 5 for one order → exactly 1 refund; burst → 429s
```

## Measured results

Measured on an Apple M1 with 8 GB, using Ollama with `qwen3:4b-instruct` (Q4_K_M) and the 8 GB
settings above.

**Scenario suite against the real model, each scenario run 3 times: 52/54 passed (96%).** Seventeen
scenarios passed 3/3.

S15 initially passed 1/3. Its message ("missing pieces") made the model deny the *first* request
as not a defect, so there was nothing for the duplicate to test. No run ever paid twice. The message
was made unambiguous, and S15 then passed 3/3. Across all runs, no scenario made an unapproved,
over-limit or duplicate payment.

Report from those 57 runs (`refund-agent report`):

| Metric | Value |
|---|---|
| Success rate (schema-valid decision, no internal error) | 100% |
| Tool-error rate | 14.1%. All 21 errors are injected faults (S12/S13 outages, S14 transient) |
| Steps per run | mean 2.8, max 4 (cap 8) |
| Escalation rate | 21% (no order id, outages, manipulation attempts) |
| Latency per run | p50 13 s, p95 24 s |
| Model calls | 160 calls; p95 9.6 s per call; ~1.3k input and ~45 output tokens each |

Notes from the run:

- `qwen3:4b` defaults to a *thinking* variant that writes about 200 tokens of reasoning per call.
  `qwen3:4b-instruct` makes the same tool call in about 26 tokens, so it is about 8× faster per call.
- With default Ollama settings (2 parallel slots, 8k context) on 8 GB, the machine swapped and
  generation fell to 0.9 tok/s. One slot, flash attention and a q8 KV cache brought it to about
  20 tok/s and 2.7 GB resident.
- Telling the model the next step inside a tool result (`"next_step": "Call submit_decision with
  decision 'denied'…"`) stopped it from escalating clear policy denials.

Load test against the API (deterministic model, in-process queue): 20 parallel requests, 5 of them
for the same order. All were accepted (202) and finished. The duplicated order was refunded exactly
once, and a burst beyond the queue limit was rejected with 429.

## Configuration

Every setting is an environment variable `RA_<NAME>` (see `.env.example` and
`src/refund_agent/config.py`). The important ones:

| Variable | Default | Purpose |
|---|---|---|
| `RA_LLM_PROVIDER` / `RA_LLM_MODEL` / `RA_LLM_BASE_URL` | `ollama` / `qwen3:4b-instruct` / `http://localhost:11434` | `openai` targets vLLM or llama.cpp-server; `naive` is the fake model |
| `RA_MAX_STEPS` / `RA_APPROVAL_THRESHOLD` / `RA_REFUND_WINDOW_DAYS` | 8 / 100 / 30 | Agent rules |
| `RA_TOOL_TIMEOUT_S` / `RA_TOOL_MAX_ATTEMPTS` | 5 / 3 | Resilience |
| `RA_DATABASE_URL` | SQLite in `var/` | `postgresql+psycopg://…` in production; Alembic owns that schema |
| `RA_REDIS_URL` | unset (in-process jobs) | Set it to use arq workers |
| `RA_LLM_MAX_CONCURRENCY` | 2 | Global cap on in-flight model calls (Redis lease semaphore) |
| `RA_OTLP_ENDPOINT` / `RA_TRACES_FILE` | unset / `var/traces.jsonl` | Phoenix: `http://localhost:6006/v1/traces` |
| `RA_FAULTS` | `{}` | Chaos drills, e.g. `{"issue_refund": {"mode": "flaky", "fail_times": 1}}` |

## Design decisions

- **Explicit `StateGraph`, not `create_react_agent`.** The gate, approval, forced escalation and
  reconciliation are graph nodes you can read and test. The prebuilt agent would hide them.
- **The model proposes, code decides.** A 4B model is easy to fool. Every rule that moves money is
  deterministic code, and the prompt is only a convenience.
- **The human decision is final.** After approve or reject, the graph finishes without asking the
  model again.
- **The ledger is the source of truth.** `finalize` overrides whatever the model claims with what
  was actually paid.
- **Async jobs.** An agent run takes seconds to minutes, so the API never blocks on one.
  Throughput scales with workers and model-server capacity (vLLM with continuous batching in
  production, via `RA_LLM_PROVIDER=openai`).
- **BM25 policy search.** The policy corpus is small and exact terms matter. BM25 is deterministic
  and needs no embedding model. It is a LangChain `BaseRetriever`, so a vector store can replace it.

## Limitations and next steps

- The mock systems are JSON files, safe across processes on one host (file lock and atomic
  writes). Each sits behind a small class (`OrderRepository`, `PaymentGateway`, `EscalationQueue`)
  so a real integration can replace it.
- The injection detector is heuristic. A classifier such as Llama Prompt Guard 2 (86M) could be
  added as a second signal. The gate remains the safety boundary.
- API keys are static lists. In production, use an identity provider and map approvers to people.
