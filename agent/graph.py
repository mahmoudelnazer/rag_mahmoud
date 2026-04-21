"""
LangGraph graph definition for the policy advisor agent.

Flow:
  START → language_detect → planner → agent_loop → mandatory_contradiction_check → drafter → critic
                                                              ↓
                                                    should_revise?
                                                   /             \\
                                               revise          finalizer
                                                  ↓                ↓
                                               critic           language_output → END
"""
from __future__ import annotations
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

from agent.state import AgentState
from agent.nodes import (
    language_detect,
    planner,
    agent_loop,
    mandatory_contradiction_check,
    drafter,
    critic,
    reviser,
    finalizer,
    language_output,
    should_revise,
)
from agent.tools import TOOLS


def build_graph():
    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("language_detect", language_detect)
    graph.add_node("planner", planner)
    graph.add_node("agent_loop", agent_loop)
    graph.add_node("mandatory_contradiction_check", mandatory_contradiction_check)
    graph.add_node("drafter", drafter)
    graph.add_node("critic", critic)
    graph.add_node("reviser", reviser)
    graph.add_node("finalizer", finalizer)
    graph.add_node("language_output", language_output)

    # Edges
    graph.set_entry_point("language_detect")
    graph.add_edge("language_detect", "planner")
    graph.add_edge("planner", "agent_loop")
    graph.add_edge("agent_loop", "mandatory_contradiction_check")
    graph.add_edge("mandatory_contradiction_check", "drafter")
    graph.add_edge("drafter", "critic")
    graph.add_conditional_edges(
        "critic",
        should_revise,
        {
            "revise": "reviser",
            "finalize": "finalizer",
        },
    )
    graph.add_edge("reviser", "critic")
    graph.add_edge("finalizer", "language_output")
    graph.add_edge("language_output", END)

    return graph.compile()


# Singleton compiled graph
_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


def run_agent(question: str) -> AgentState:
    """Run the full agent pipeline for a question. Returns final state."""
    graph = get_graph()
    initial_state = {
        "question": question,
        "language": "en",
        "translated_question": question,
        "plan": "",
        "retrieved_chunks": [],
        "metadata_results": {},
        "contradiction_results": [],
        "draft_answer": "",
        "critique": "",
        "critique_round": 0,
        "final_answer": "",
        "citations": [],
        "confidence": "low",
        "trace": {},
        "messages": [],
    }
    final_state = graph.invoke(initial_state)
    return final_state
