"""
LangGraph pipeline orchestrating all research agents.
"""

from typing import List, Dict, Any, Optional
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, END

from agents.planner import planner_agent
from agents.searcher import searcher_agent
from agents.reader import reader_agent
from agents.critic import critic_agent
from agents.synthesizer import synthesizer_agent


class ResearchState(TypedDict):
    """State shared across all agents in the research pipeline."""
    query: str
    sub_questions: List[str]
    papers: List[dict]
    chunks_stored: bool
    critique: dict  # keys: gaps, contradictions, needs_more_search, confidence_score
    report: str
    search_iterations: int
    reasoning_trace: List[str]
    # Internal fields
    _total_chunks: int


def should_search_more(state: ResearchState) -> str:
    """
    Conditional routing after critic:
    - If needs_more_search AND search_iterations < 2: go back to searcher
    - Otherwise: go to synthesizer
    """
    critique = state.get("critique", {})
    needs_more = critique.get("needs_more_search", False)
    iterations = state.get("search_iterations", 0)

    if needs_more and iterations < 2:
        return "searcher"
    else:
        return "synthesizer"


def build_graph() -> StateGraph:
    """Build and compile the LangGraph research pipeline."""

    workflow = StateGraph(ResearchState)

    # Add all agent nodes
    workflow.add_node("planner", planner_agent)
    workflow.add_node("searcher", searcher_agent)
    workflow.add_node("reader", reader_agent)
    workflow.add_node("critic", critic_agent)
    workflow.add_node("synthesizer", synthesizer_agent)

    # Define the flow
    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "searcher")
    workflow.add_edge("searcher", "reader")
    workflow.add_edge("reader", "critic")

    # Conditional edge after critic
    workflow.add_conditional_edges(
        "critic",
        should_search_more,
        {
            "searcher": "searcher",
            "synthesizer": "synthesizer",
        },
    )

    workflow.add_edge("synthesizer", END)

    return workflow.compile()


def run_pipeline(query: str) -> ResearchState:
    """
    Run the full research pipeline for a given query.
    Returns the final state.
    """
    graph = build_graph()

    initial_state: ResearchState = {
        "query": query,
        "sub_questions": [],
        "papers": [],
        "chunks_stored": False,
        "critique": {},
        "report": "",
        "search_iterations": 0,
        "reasoning_trace": [],
        "_total_chunks": 0,
    }

    final_state = graph.invoke(initial_state)
    return final_state


def run_pipeline_streaming(query: str):
    """
    Run the full research pipeline with streaming state updates.
    Yields state after each node completes.
    """
    graph = build_graph()

    initial_state: ResearchState = {
        "query": query,
        "sub_questions": [],
        "papers": [],
        "chunks_stored": False,
        "critique": {},
        "report": "",
        "search_iterations": 0,
        "reasoning_trace": [],
        "_total_chunks": 0,
    }

    for event in graph.stream(initial_state):
        yield event
