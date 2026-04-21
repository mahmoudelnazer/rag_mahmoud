"""
LangGraph agent state definition.
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional, TypedDict, Annotated
from langgraph.graph.message import add_messages


class Citation(TypedDict):
    doc_id: str
    title: str
    section_title: str
    chunk_id: str
    quote: str  # short excerpt from the supporting chunk


class AgentState(TypedDict):
    # Input
    question: str
    language: str                       # "en" | "ar"
    translated_question: str            # English version for retrieval

    # Planning
    plan: str

    # Retrieval accumulation
    retrieved_chunks: List[Dict]        # all chunks gathered during agent loop
    metadata_results: Dict[str, Any]    # doc_id → metadata dict
    contradiction_results: List[Dict]   # list of {doc_a, doc_b, claim_a, claim_b}

    # Answer generation
    draft_answer: str
    critique: str
    critique_round: int
    final_answer: str
    citations: List[Citation]
    confidence: str                     # "high" | "medium" | "low"

    # Full trace for transparency
    trace: Dict[str, Any]

    # LangGraph tool-calling message list
    messages: Annotated[List, add_messages]
