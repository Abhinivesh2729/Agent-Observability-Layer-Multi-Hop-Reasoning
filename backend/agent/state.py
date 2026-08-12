"""LangGraph state schema for the multi-hop research agent."""

from __future__ import annotations

from typing import Literal, TypedDict


class SubQuestion(TypedDict):
    question: str
    search_query: str
    status: Literal["pending", "researched", "extracted", "skipped"]
    page_title: str | None
    extracted_fact: str | None


class AgentState(TypedDict):
    run_id: str
    trace_id: str
    original_query: str

    # Loop progress and termination are driven entirely by sub_questions[i]["status"]
    # (pending -> researched -> extracted/skipped), which the planner already
    # bounds to max_sub_questions items — no separate index/counter needed.
    sub_questions: list[SubQuestion]
    max_sub_questions: int

    final_answer: str | None

    demo_simulate_failure: bool
    demo_simulate_slow: bool
    demo_failure_used: bool
    demo_slow_used: bool

    fatal_error: str | None


def init_state(
    run_id: str,
    trace_id: str,
    query: str,
    *,
    max_sub_questions: int,
    demo_simulate_failure: bool = False,
    demo_simulate_slow: bool = False,
) -> AgentState:
    return AgentState(
        run_id=run_id,
        trace_id=trace_id,
        original_query=query,
        sub_questions=[],
        max_sub_questions=max_sub_questions,
        final_answer=None,
        demo_simulate_failure=demo_simulate_failure,
        demo_simulate_slow=demo_simulate_slow,
        demo_failure_used=False,
        demo_slow_used=False,
        fatal_error=None,
    )
