# Agent Observability Demo

A small, real (not mocked) **Multi-Hop Research Agent** built on **LangGraph**
and **Sarvam AI**, instrumented end-to-end with a custom observability layer
so every node, tool call, and LLM call is fully traceable — status, latency,
tokens, cost, errors, and retries — and surfaced live in a Streamlit UI.

Built as a demonstration of one idea: **instead of guessing what happened
inside an AI agent, observability lets you inspect the complete execution.**

## What this project demonstrates

- **Agent trajectory** — the exact path the agent took through the LangGraph
  (`planner → research → extract → [loop] → synthesize`), which varies by
  query since the research/extract loop runs once per sub-question.
- **Traces & spans (Observations)** — every LangGraph node, every tool call,
  and every LLM call is wrapped in an `Observation`: a span with a status
  (`RUNNING`/`SUCCESS`/`ERROR`/`SKIPPED`), start/end time, and real
  `duration_ms`. A run's full set of Observations is its `AgentRun`.
- **Tool calls** — the agent calls two real, keyless Wikipedia tools
  (`wikipedia_search`, `wikipedia_get_page`); no tool results are faked.
- **LLM calls** — every Sarvam Chat Completions call is traced with the
  model name and the exact `prompt_tokens`/`completion_tokens`/`total_tokens`
  returned by the API — never estimated.
- **Cost** — estimated INR cost per LLM call and per run, computed from a
  single central pricing config (`SARVAM_INPUT_COST_PER_1M` /
  `SARVAM_OUTPUT_COST_PER_1M`), never hardcoded in more than one place.
- **Latency** — real wall-clock timing for each LLM call, each tool call,
  and the total run. No random/fake latency values anywhere.
- **Errors & retries** — every node/tool/LLM call is wrapped with real error
  handling. On failure, most calls retry once (visible in the trace as a
  chained `retry_of` observation) before either degrading gracefully (a
  sub-question is marked `skipped` and the run continues with partial
  evidence) or, for the planner/synthesizer, failing the run outright.
- **No chain-of-thought exposure** — Sarvam's `sarvam-105b` is a reasoning
  model that returns a `reasoning_content` field; this app never reads or
  displays it (in fact it disables reasoning outright via
  `reasoning_effort: null` — see [Sarvam integration notes](#sarvam-integration-notes)).
  Only structured, observable data (node name, tool args/results, model
  output, tokens, cost, latency, errors) is ever surfaced.

## Architecture

```
Streamlit (frontend/app.py)
    │  HTTP: POST /agent/run, GET /agent/run/{run_id} (polling)
    ▼
FastAPI (backend/main.py)
    │  runs the graph in a background thread per request
    ▼
LangGraph (backend/agent/graph.py)
    │
    ├─▶ Sarvam AI (backend/services/sarvam.py) — planning, query
    │     resolution, fact extraction, synthesis
    │
    └─▶ Wikipedia (backend/agent/tools.py) — search + page fetch
    │
    ▼
Observability layer (backend/observability/) — tracer.py records every
    node/tool/LLM call as an Observation in an in-memory, thread-safe
    AgentRun store, keyed by run_id; FastAPI's polling endpoint reads a
    live snapshot of it, which is how the UI updates while the run is
    still in progress.
```

### LangGraph flow

```
START → planner → research → extract ──▶ (more sub-questions?) ──▶ research
                                    │
                                    └──▶ synthesize → END
```

- **planner** — one Sarvam call decomposes the question into up to
  `MAX_SUB_QUESTIONS` sub-questions with an initial search query guess.
- **research** — for hop 2+, first resolves the sub-question's search query
  against facts already extracted (e.g. turns "that company" into a concrete
  search term) via a small Sarvam call, then calls `wikipedia_search`.
- **extract** — fetches the top result's Wikipedia lead section
  (`wikipedia_get_page`) and asks Sarvam to pull out the specific fact that
  answers the sub-question.
- **synthesize** — one Sarvam call combines all extracted facts into a final
  answer.

Loop progress is driven entirely by each sub-question's `status` field
(`pending → researched → extracted/skipped`) rather than a manual counter —
research always picks the first `pending` sub-question, extract the first
`researched` one, and the conditional edge loops back to research while any
sub-question is still `pending`. Since the planner already caps the list at
`MAX_SUB_QUESTIONS`, this guarantees termination.

### Files

| File | Purpose |
|---|---|
| `backend/config.py` | Central settings (model, pricing, timeouts) from `.env` |
| `backend/agent/state.py` | `AgentState` / `SubQuestion` TypedDicts |
| `backend/agent/nodes.py` | The four node functions, retry logic, demo-mode injection |
| `backend/agent/tools.py` | Real Wikipedia tools (no API key needed) |
| `backend/agent/graph.py` | LangGraph wiring |
| `backend/observability/models.py` | `Observation` / `AgentRun` data model |
| `backend/observability/tracer.py` | In-memory trace store + `observe()` context manager |
| `backend/observability/cost.py` | Central INR cost calculation |
| `backend/services/sarvam.py` | Sarvam Chat Completions REST wrapper |
| `backend/main.py` | FastAPI app: `POST /agent/run`, `GET /agent/run/{run_id}` |
| `frontend/app.py` | Streamlit UI (input, live trace, graph, summary) |

## Sarvam integration notes

A few things learned while wiring this up that aren't obvious from the docs:

- `sarvam-105b` is a **reasoning model** — by default it spends completion
  tokens on internal chain-of-thought (returned as `reasoning_content`)
  before writing the visible `content`, which can silently exhaust
  `max_tokens` with no answer produced at all. This app passes
  `reasoning_effort: null` (JSON null, not omitted — omitting it defaults to
  `"medium"`) to disable reasoning entirely, which makes latency/cost/tokens
  predictable and sidesteps ever having reasoning text to accidentally leak
  into the UI.
- `sarvam-30b` is not currently listed in Sarvam's hosted Chat Completions
  docs (only `sarvam-105b` and `sarvam-105b-conversations` are) — `SARVAM_MODEL`
  defaults to `sarvam-105b` but is fully configurable in `.env`.
- Integration is raw REST via `httpx`, not the `sarvamai` SDK, so call-level
  timing and error normalization stay fully under this app's control for
  observability purposes.
- The Wikipedia REST "page summary" endpoint only returns the lead
  paragraph, which frequently omits key facts that live in the infobox
  (e.g. OpenAI's founders aren't named in its lead paragraph). This app uses
  `action=parse&section=0` instead, which returns the full lead section
  including the infobox.

## How to run

A virtualenv already exists at `venv/` with the dependencies below
installed. To set up from scratch:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Configure `.env` (copy from `.env.example` if starting fresh):

```bash
cp .env.example .env
# then set SARVAM_API_KEY=<your key>
```

Start the backend (terminal 1):

```bash
source venv/bin/activate
uvicorn backend.main:app --reload --port 8000
```

Start the frontend (terminal 2):

```bash
source venv/bin/activate
streamlit run frontend/app.py
```

Open the Streamlit URL it prints (default `http://localhost:8501`), enter a
question (or click an example), and click **Run Agent**.

### Demo Mode

Expand **Demo Mode** above the Run button to simulate a tool failure or a
slow tool call, for that run only:

- **Simulate tool failure** — the first tool call fails once, then succeeds
  on retry, visible in the trace as ✗ → ↻ → ✓.
- **Simulate slow tool** — adds `DEMO_SLOW_DELAY_SECONDS` (default 6s) of
  artificial latency to the first tool call only.

Both are per-run flags (never global), so a normal run immediately after a
demo run is unaffected.

### Running tests

```bash
source venv/bin/activate
pytest tests/ -v
```

## Known limitation: answer quality

This is a small, single-pass research pipeline optimized for showing
observability mechanics clearly, not for maximizing QA accuracy. With a
lightweight extraction step and a short Wikipedia lead section as its only
source, it will sometimes give an incomplete or wrong answer (e.g. picking
the wrong founder among several, or misreading an infobox). That's expected
and, for this project, actually useful: the trace lets you see exactly which
step produced the wrong fact — which is the point of building observability
in the first place.
