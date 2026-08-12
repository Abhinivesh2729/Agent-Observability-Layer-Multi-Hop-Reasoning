from backend.agent.nodes import route_after_extract
from backend.agent.state import SubQuestion, init_state


def _sq(status: str) -> SubQuestion:
    return SubQuestion(
        question="q", search_query="q", status=status, page_title=None, extracted_fact=None
    )


def test_routes_to_research_while_pending_remains():
    state = init_state("r", "t", "query", max_sub_questions=2)
    state["sub_questions"] = [_sq("extracted"), _sq("pending")]
    assert route_after_extract(state) == "research"


def test_routes_to_synthesize_when_all_terminal():
    state = init_state("r", "t", "query", max_sub_questions=2)
    state["sub_questions"] = [_sq("extracted"), _sq("skipped")]
    assert route_after_extract(state) == "synthesize"


def test_routes_to_synthesize_on_fatal_error_even_with_pending():
    state = init_state("r", "t", "query", max_sub_questions=2)
    state["sub_questions"] = [_sq("pending")]
    state["fatal_error"] = "planner blew up"
    assert route_after_extract(state) == "synthesize"


def test_routes_to_synthesize_on_empty_sub_questions():
    state = init_state("r", "t", "query", max_sub_questions=2)
    assert route_after_extract(state) == "synthesize"
