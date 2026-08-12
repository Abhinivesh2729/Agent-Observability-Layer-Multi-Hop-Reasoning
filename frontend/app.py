"""Streamlit UI for the Agent Observability Demo.

Talks only to the FastAPI backend over HTTP (POST /agent/run, GET
/agent/run/{run_id}) — it has no direct dependency on the agent/LLM code.
Live updates use a blocking poll loop inside the "Run Agent" click handler,
redrawing st.empty() placeholders each tick; simplest reliable pattern for
Streamlit's script-rerun model, avoiding SSE/extra dependencies.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

API_BASE = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")
POLL_INTERVAL_SECONDS = float(os.getenv("POLL_INTERVAL_SECONDS", "0.7"))
DEMO_SLOW_DELAY_SECONDS = os.getenv("DEMO_SLOW_DELAY_SECONDS", "6")
MAX_POLL_SECONDS = 120

EXAMPLE_QUERIES = [
    "Who founded OpenAI, what company did that person work at before OpenAI, and what was that company's major product?",
    "What programming language did Guido van Rossum create and what company did he work at before that?",
    "Who is the founder of Tesla's predecessor company, and what did that company make?",
]

STATUS_ICON = {"SUCCESS": "✓", "ERROR": "✗", "RUNNING": "⏳", "SKIPPED": "⊘"}
STATUS_COLOR = {
    "SUCCESS": "#2e7d32",
    "ERROR": "#c62828",
    "RUNNING": "#1565c0",
    "SKIPPED": "#757575",
    None: "#b0bec5",
}
NODE_ORDER = ["planner", "research", "extract", "synthesize"]
NODE_LABEL = {
    "planner": "Planner",
    "research": "Research",
    "extract": "Extract",
    "synthesize": "Synthesize",
}

st.set_page_config(page_title="Agent Observability Demo", page_icon="\U0001f50d", layout="wide")

st.markdown(
    """
    <style>
    .obs-graph { display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
        padding: 12px 4px; }
    .obs-node { padding: 10px 18px; border-radius: 8px; color: white; font-weight: 600;
        font-size: 0.9rem; text-align: center; min-width: 90px; box-shadow: 0 1px 3px rgba(0,0,0,0.15); }
    .obs-endpoint { padding: 8px 14px; border-radius: 999px; background: #eceff1; color: #37474f;
        font-weight: 600; font-size: 0.8rem; }
    .obs-arrow { color: #90a4ae; font-size: 1.2rem; }
    .obs-loop { font-size: 0.7rem; color: #90a4ae; font-style: italic; }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_graph(observations: list[dict]) -> None:
    latest_status: dict[str, str | None] = {name: None for name in NODE_ORDER}
    for obs in observations:
        if obs["node_name"] in latest_status:
            latest_status[obs["node_name"]] = obs["status"]

    had_loop = sum(1 for o in observations if o["node_name"] == "research") > 1

    parts = ['<div class="obs-graph">', '<span class="obs-endpoint">START</span>']
    for i, name in enumerate(NODE_ORDER):
        color = STATUS_COLOR.get(latest_status[name], STATUS_COLOR[None])
        parts.append('<span class="obs-arrow">&#8594;</span>')
        parts.append(
            f'<span class="obs-node" style="background:{color};">{NODE_LABEL[name]}</span>'
        )
        if name == "extract" and had_loop:
            parts.append('<span class="obs-loop">&#8635; loops back to Research</span>')
    parts.append('<span class="obs-arrow">&#8594;</span>')
    parts.append('<span class="obs-endpoint">END</span>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_trace(observations: list[dict]) -> None:
    if not observations:
        st.caption("Waiting for the first step…")
        return

    retried_ids = {o["retry_of"] for o in observations if o["retry_of"]}
    for obs in observations:
        icon = STATUS_ICON.get(obs["status"], "•")
        retry_tag = " ↻ retry" if obs["retry_of"] else ""
        duration = f"{obs['duration_ms']:.0f} ms" if obs["duration_ms"] is not None else "running…"
        title = (
            f"{icon} {obs['sequence']}. **{NODE_LABEL.get(obs['node_name'], obs['node_name'])}** "
            f"— {obs['node_type']}{retry_tag} — {duration}"
        )
        with st.expander(title, expanded=(obs["status"] == "ERROR")):
            if obs["node_type"] == "LLM":
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Model", obs["model"] or "—")
                c2.metric("Input tokens", obs["input_tokens"] if obs["input_tokens"] is not None else "—")
                c3.metric("Output tokens", obs["output_tokens"] if obs["output_tokens"] is not None else "—")
                cost = obs["estimated_cost_inr"]
                c4.metric("Est. cost", f"₹{cost:.4f}" if cost is not None else "—")

            if obs["input_data"]:
                st.caption("Input")
                st.json(obs["input_data"], expanded=False)

            if obs["output_data"]:
                st.caption("Output")
                st.json(obs["output_data"], expanded=False)

            if obs["status"] == "ERROR":
                st.error(f"**{obs['error_type']}**: {obs['error_message']}")
                st.caption(f"Retried: {'Yes' if obs['id'] in retried_ids else 'No'}")

            if obs["retry_of"]:
                st.caption(f"This attempt retries observation `{obs['retry_of']}`.")


def render_summary(data: dict) -> None:
    metrics = data["metrics"]
    st.subheader("Run Summary")

    if data["status"] == "SUCCESS":
        st.success("Status: SUCCESS")
    else:
        detail = f" — {data['fatal_error']}" if data.get("fatal_error") else ""
        st.error(f"Status: {data['status']}{detail}")

    row1 = st.columns(4)
    row1[0].metric("Total latency", f"{metrics['total_duration_ms'] / 1000:.2f} s")
    row1[1].metric("LLM calls", metrics["llm_calls"])
    row1[2].metric("Tool calls", metrics["tool_calls"])
    row1[3].metric("Total tokens", f"{metrics['total_tokens']:,}")

    row2 = st.columns(4)
    row2[0].metric("Estimated cost", f"₹{metrics['estimated_cost_inr']:.4f}")
    row2[1].metric("Input / Output tokens", f"{metrics['input_tokens']:,} / {metrics['output_tokens']:,}")
    row2[2].metric("Errors", metrics["error_count"])
    row2[3].metric("Retries", metrics["retry_count"])

    if data.get("final_answer"):
        st.markdown("**Final Answer**")
        st.info(data["final_answer"])


# --- Section A: Input -------------------------------------------------------

st.title("\U0001f50d Multi-Hop Research Agent")
st.caption("Agent Observability Demo — LangGraph + Sarvam AI")

if "query_text" not in st.session_state:
    st.session_state.query_text = ""
if "last_run_data" not in st.session_state:
    st.session_state.last_run_data = None

# A widget's session_state key can't be reassigned after that widget has
# already been instantiated in this script run — so a pending example-query
# selection is applied here, before the text_area below is created.
if "pending_example" in st.session_state:
    st.session_state.query_text = st.session_state.pop("pending_example")

st.text_area(
    "Enter your question",
    key="query_text",
    height=80,
    placeholder=EXAMPLE_QUERIES[0],
)

st.caption("Example questions:")
ex_cols = st.columns(len(EXAMPLE_QUERIES))
for col, example in zip(ex_cols, EXAMPLE_QUERIES):
    short = example if len(example) <= 55 else example[:52] + "…"
    if col.button(short, use_container_width=True, key=f"ex_{hash(example)}"):
        st.session_state.pending_example = example
        st.rerun()

with st.expander("⚙️ Demo Mode (optional — for demonstrating error handling)"):
    st.caption(
        "These simulate a failure or added latency on the first tool call only, "
        "for this run only. Never mixed into a normal run unless enabled here."
    )
    d1, d2 = st.columns(2)
    sim_failure = d1.checkbox("Simulate tool failure")
    sim_slow = d2.checkbox(f"Simulate slow tool (+{DEMO_SLOW_DELAY_SECONDS}s)")

run_clicked = st.button(
    "▶ Run Agent", type="primary", disabled=not st.session_state.query_text.strip()
)

st.divider()

# --- Section B: Live execution trace ---------------------------------------

if run_clicked:
    query = st.session_state.query_text.strip()
    run_id = None
    try:
        resp = httpx.post(
            f"{API_BASE}/agent/run",
            json={"query": query, "simulate_failure": sim_failure, "simulate_slow": sim_slow},
            timeout=10,
        )
        resp.raise_for_status()
        run_id = resp.json()["run_id"]
    except httpx.HTTPError as exc:
        st.error(f"Could not start the agent run — is the backend running at {API_BASE}? ({exc})")

    if run_id:
        st.subheader("Agent Trace")
        graph_ph = st.empty()
        trace_ph = st.empty()
        data = None
        started_at = time.monotonic()

        with st.status("Running agent…", expanded=True) as status_box:
            while True:
                try:
                    r = httpx.get(f"{API_BASE}/agent/run/{run_id}", timeout=5)
                    r.raise_for_status()
                    data = r.json()
                except httpx.HTTPError as exc:
                    status_box.update(label=f"Lost connection to backend: {exc}", state="error")
                    break

                with graph_ph.container():
                    render_graph(data["observations"])
                with trace_ph.container():
                    render_trace(data["observations"])

                if data["status"] != "RUNNING":
                    ok = data["status"] == "SUCCESS"
                    status_box.update(
                        label="Run complete" if ok else "Run failed",
                        state="complete" if ok else "error",
                    )
                    break

                if time.monotonic() - started_at > MAX_POLL_SECONDS:
                    status_box.update(label="Timed out waiting for the backend", state="error")
                    break

                time.sleep(POLL_INTERVAL_SECONDS)

        if data is not None:
            st.session_state.last_run_data = data

# --- Section C: Run summary --------------------------------------------------

if st.session_state.last_run_data:
    st.divider()
    render_summary(st.session_state.last_run_data)
