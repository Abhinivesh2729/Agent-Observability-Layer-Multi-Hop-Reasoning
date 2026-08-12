"""LangGraph wiring for the multi-hop research agent.

START -> planner -> research -> extract --(route_after_extract)--> research | synthesize -> END
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from backend.agent.nodes import (
    extract_node,
    planner_node,
    research_node,
    route_after_extract,
    synthesize_node,
)
from backend.agent.state import AgentState


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("research", research_node)
    graph.add_node("extract", extract_node)
    graph.add_node("synthesize", synthesize_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "research")
    graph.add_edge("research", "extract")
    graph.add_conditional_edges(
        "extract", route_after_extract, {"research": "research", "synthesize": "synthesize"}
    )
    graph.add_edge("synthesize", END)

    return graph.compile()


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph
