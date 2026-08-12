"""LangGraph node functions for the multi-hop research agent.

Loop progress is driven by each sub-question's `status` (pending -> researched
-> extracted/skipped) rather than a manual index counter: research_node always
picks the first "pending" sub-question, extract_node the first "researched"
one, and route_after_extract loops back while any sub-question is still
"pending". Since the planner already bounds the list to `max_sub_questions`
items, this guarantees termination without extra bookkeeping.

Retry policy (see backend/agent/nodes.py:_retry_observation and research_node):
- planner / synthesize LLM calls: retry once, then fatal (sets fatal_error).
- research / extract tool calls and extract's LLM call: retry once, then
  degrade gracefully (mark that sub-question "skipped" and keep going) so
  synthesize can still produce a best-effort answer from partial evidence.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from typing import Literal

from backend.agent.state import AgentState, SubQuestion
from backend.agent.tools import ToolError, wikipedia_get_page, wikipedia_search
from backend.config import settings
from backend.observability.cost import estimate_cost_inr
from backend.observability.models import Observation, ObservationType
from backend.observability.tracer import observe
from backend.services.sarvam import SarvamAPIError, chat_completion

MAX_ATTEMPTS = 2


def _retry_observation(
    run_id: str,
    node_name: str,
    node_type: ObservationType,
    attempt_fn: Callable[[Observation], None],
    *,
    input_data: dict | None = None,
    model: str | None = None,
) -> Observation:
    """Runs attempt_fn inside an Observation span, retrying once on failure.

    attempt_fn does the real work and mutates `obs` (output_data, tokens,
    cost) on success; on failure it should simply raise. Each attempt is its
    own Observation, chained via retry_of, so both attempts are visible in
    the trace. Raises the final exception if both attempts fail.
    """
    prev_id: str | None = None
    obs: Observation | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with observe(
                run_id, node_name, node_type,
                input_data=input_data, model=model, retry_of=prev_id,
            ) as obs:
                attempt_fn(obs)
            return obs
        except Exception:
            prev_id = obs.id
            if attempt == MAX_ATTEMPTS:
                raise
    raise AssertionError("unreachable")  # pragma: no cover


def _find_index(sub_questions: list[SubQuestion], status: str) -> int | None:
    return next((i for i, sq in enumerate(sub_questions) if sq["status"] == status), None)


def _parse_sub_questions(
    content: str, max_sub_questions: int, original_query: str
) -> list[SubQuestion]:
    """Lenient JSON extraction: never lets a formatting slip crash the run."""
    try:
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            raise ValueError("no JSON object found in planner response")
        data = json.loads(match.group(0))
        raw_items = data.get("sub_questions") or []
        parsed: list[SubQuestion] = []
        for item in raw_items[:max_sub_questions]:
            question = str(item.get("question", "")).strip()
            search_query = str(item.get("search_query", "")).strip()
            if question and search_query:
                parsed.append(
                    SubQuestion(
                        question=question,
                        search_query=search_query,
                        status="pending",
                        page_title=None,
                        extracted_fact=None,
                    )
                )
        if parsed:
            return parsed
    except (ValueError, json.JSONDecodeError, AttributeError, TypeError):
        pass

    return [
        SubQuestion(
            question=original_query,
            search_query=original_query,
            status="pending",
            page_title=None,
            extracted_fact=None,
        )
    ]


def planner_node(state: AgentState) -> dict:
    run_id = state["run_id"]
    max_sub_questions = state["max_sub_questions"]
    prompt = (
        "You are a research planning assistant. Break the user's question into "
        f"at most {max_sub_questions} sub-questions needed to answer it fully "
        "(fewer is fine if the question is simple). For each sub-question, give "
        "a short 2-5 word Wikipedia search query.\n"
        "Respond ONLY with JSON in this exact shape, no other text:\n"
        '{"sub_questions": [{"question": "...", "search_query": "..."}]}\n\n'
        f"User question: {state['original_query']}"
    )
    captured: dict = {}

    def attempt(obs: Observation) -> None:
        result = chat_completion(messages=[{"role": "user", "content": prompt}])
        sub_questions = _parse_sub_questions(
            result.content, max_sub_questions, state["original_query"]
        )
        obs.output_data = {
            "sub_questions": [
                {"question": sq["question"], "search_query": sq["search_query"]}
                for sq in sub_questions
            ]
        }
        obs.input_tokens = result.usage.prompt_tokens
        obs.output_tokens = result.usage.completion_tokens
        obs.total_tokens = result.usage.total_tokens
        obs.estimated_cost_inr = estimate_cost_inr(
            result.usage.prompt_tokens, result.usage.completion_tokens
        )
        captured["sub_questions"] = sub_questions

    try:
        _retry_observation(
            run_id, "planner", ObservationType.LLM, attempt,
            input_data={"query": state["original_query"]}, model=settings.sarvam_model,
        )
    except SarvamAPIError as exc:
        return {"fatal_error": f"Planner failed after retry: {exc}"}

    return {"sub_questions": captured["sub_questions"]}


def _resolve_search_query(run_id: str, sub_q: SubQuestion, prior_facts: list[str]) -> str:
    """For hop 2+, the planner's search_query was a blind upfront guess and may
    reference an unknown quantity (e.g. "that person's previous company"). Once
    earlier hops have real facts, resolve the query against them via one LLM
    call. Hop 1 (no prior facts) just uses the planner's original guess.
    Falls back to that guess on any LLM failure — never fatal."""
    if not prior_facts:
        return sub_q["search_query"]

    facts_text = "\n".join(prior_facts)
    prompt = (
        "Given facts already discovered during research and a follow-up "
        "question that may refer to them indirectly (e.g. 'that person', "
        "'that company'), produce a short, concrete 2-6 word Wikipedia search "
        "query that resolves the reference. Respond with ONLY the search "
        "query text, nothing else.\n\n"
        f"Facts so far:\n{facts_text}\n\nFollow-up question: {sub_q['question']}"
    )
    captured: dict = {}

    def attempt(obs: Observation) -> None:
        result = chat_completion(messages=[{"role": "user", "content": prompt}], max_tokens=200)
        query = result.content.strip().strip('"')
        obs.output_data = {"resolved_search_query": query}
        obs.input_tokens = result.usage.prompt_tokens
        obs.output_tokens = result.usage.completion_tokens
        obs.total_tokens = result.usage.total_tokens
        obs.estimated_cost_inr = estimate_cost_inr(
            result.usage.prompt_tokens, result.usage.completion_tokens
        )
        captured["query"] = query

    try:
        _retry_observation(
            run_id, "research", ObservationType.LLM, attempt,
            input_data={"question": sub_q["question"], "facts_so_far": facts_text},
            model=settings.sarvam_model,
        )
        return captured.get("query") or sub_q["search_query"]
    except SarvamAPIError:
        return sub_q["search_query"]


def research_node(state: AgentState) -> dict:
    if state.get("fatal_error"):
        return {}

    run_id = state["run_id"]
    sub_questions = list(state["sub_questions"])
    idx = _find_index(sub_questions, "pending")
    if idx is None:
        return {}
    sub_q = sub_questions[idx]

    prior_facts = [
        f"{sq['question']} => {sq['extracted_fact']}"
        for sq in sub_questions
        if sq["status"] in ("extracted", "skipped") and sq.get("extracted_fact")
    ]
    resolved_search_query = _resolve_search_query(run_id, sub_q, prior_facts)
    sub_q = {**sub_q, "search_query": resolved_search_query}
    sub_questions[idx] = sub_q

    is_first_hop = idx == 0
    inject_failure = state["demo_simulate_failure"] and not state["demo_failure_used"] and is_first_hop
    inject_slow = state["demo_simulate_slow"] and not state["demo_slow_used"] and is_first_hop
    demo_failure_used = state["demo_failure_used"]
    demo_slow_used = state["demo_slow_used"]

    prev_id: str | None = None
    obs: Observation | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        applied_slow_demo = False
        try:
            with observe(
                run_id, "research", ObservationType.TOOL,
                input_data={"question": sub_q["question"], "search_query": sub_q["search_query"]},
                retry_of=prev_id,
            ) as obs:
                if inject_slow and attempt == 1:
                    demo_slow_used = True
                    applied_slow_demo = True
                    time.sleep(settings.demo_slow_delay_seconds)
                if inject_failure and attempt == 1:
                    demo_failure_used = True
                    raise ToolError("Simulated Wikipedia search failure (demo mode)")
                results = wikipedia_search(sub_q["search_query"])
                page_title = results[0]["title"]
                obs.output_data = {"results": results, "selected_title": page_title}
                if applied_slow_demo:
                    obs.output_data["demo_slow_applied"] = True
            sub_questions[idx] = {**sub_q, "status": "researched", "page_title": page_title}
            return {
                "sub_questions": sub_questions,
                "demo_failure_used": demo_failure_used,
                "demo_slow_used": demo_slow_used,
            }
        except Exception:
            prev_id = obs.id
            if attempt == MAX_ATTEMPTS:
                sub_questions[idx] = {
                    **sub_q, "status": "skipped",
                    "extracted_fact": "Unavailable (Wikipedia search failed after retry)",
                }
                return {
                    "sub_questions": sub_questions,
                    "demo_failure_used": demo_failure_used,
                    "demo_slow_used": demo_slow_used,
                }
    raise AssertionError("unreachable")  # pragma: no cover


def extract_node(state: AgentState) -> dict:
    if state.get("fatal_error"):
        return {}

    run_id = state["run_id"]
    sub_questions = list(state["sub_questions"])
    idx = _find_index(sub_questions, "researched")
    if idx is None:
        return {}
    sub_q = sub_questions[idx]
    page_title = sub_q["page_title"]
    captured: dict = {}

    def fetch_attempt(obs: Observation) -> None:
        page = wikipedia_get_page(page_title)
        obs.output_data = {"title": page["title"], "extract_preview": page["extract"][:300]}
        captured["page"] = page

    try:
        _retry_observation(
            run_id, "extract", ObservationType.TOOL, fetch_attempt,
            input_data={"page_title": page_title},
        )
    except ToolError:
        sub_questions[idx] = {
            **sub_q, "status": "skipped",
            "extracted_fact": "Unavailable (Wikipedia page fetch failed after retry)",
        }
        return {"sub_questions": sub_questions}

    page_extract = captured["page"]["extract"]
    prompt = (
        "Based only on this Wikipedia excerpt, answer the question in one "
        "concise sentence. If the excerpt doesn't contain the answer, say so.\n\n"
        f"Question: {sub_q['question']}\n\nExcerpt:\n{page_extract[:1500]}"
    )

    def llm_attempt(obs: Observation) -> None:
        result = chat_completion(messages=[{"role": "user", "content": prompt}])
        fact = result.content.strip()
        obs.output_data = {"extracted_fact": fact}
        obs.input_tokens = result.usage.prompt_tokens
        obs.output_tokens = result.usage.completion_tokens
        obs.total_tokens = result.usage.total_tokens
        obs.estimated_cost_inr = estimate_cost_inr(
            result.usage.prompt_tokens, result.usage.completion_tokens
        )
        captured["fact"] = fact

    try:
        _retry_observation(
            run_id, "extract", ObservationType.LLM, llm_attempt,
            input_data={"question": sub_q["question"]}, model=settings.sarvam_model,
        )
        sub_questions[idx] = {**sub_q, "status": "extracted", "extracted_fact": captured["fact"]}
    except SarvamAPIError:
        fallback = page_extract[:300].strip()
        sub_questions[idx] = {**sub_q, "status": "extracted", "extracted_fact": fallback}

    return {"sub_questions": sub_questions}


def synthesize_node(state: AgentState) -> dict:
    if state.get("fatal_error"):
        return {}

    run_id = state["run_id"]
    evidence_lines = [
        f"- {sq['question']} => {sq.get('extracted_fact') or 'No information found.'}"
        for sq in state["sub_questions"]
    ]
    evidence = "\n".join(evidence_lines) or "No evidence was gathered."

    prompt = (
        "Using only the evidence below, write a concise, direct answer (2-4 "
        "sentences) to the original question.\n\n"
        f"Original question: {state['original_query']}\n\nEvidence:\n{evidence}"
    )
    captured: dict = {}

    def attempt(obs: Observation) -> None:
        result = chat_completion(messages=[{"role": "user", "content": prompt}], max_tokens=500)
        answer = result.content.strip()
        obs.output_data = {"final_answer": answer}
        obs.input_tokens = result.usage.prompt_tokens
        obs.output_tokens = result.usage.completion_tokens
        obs.total_tokens = result.usage.total_tokens
        obs.estimated_cost_inr = estimate_cost_inr(
            result.usage.prompt_tokens, result.usage.completion_tokens
        )
        captured["answer"] = answer

    try:
        _retry_observation(
            run_id, "synthesize", ObservationType.LLM, attempt,
            input_data={"sub_question_count": len(state["sub_questions"])},
            model=settings.sarvam_model,
        )
    except SarvamAPIError as exc:
        return {"fatal_error": f"Synthesis failed after retry: {exc}"}

    return {"final_answer": captured["answer"]}


def route_after_extract(state: AgentState) -> Literal["research", "synthesize"]:
    if state.get("fatal_error"):
        return "synthesize"
    if any(sq["status"] == "pending" for sq in state["sub_questions"]):
        return "research"
    return "synthesize"
