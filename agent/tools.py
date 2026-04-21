"""
The three mandatory agent tools:
  1. retrieve(query, top_k, exclude_superseded, category_filter)
  2. get_document_metadata(doc_id)
  3. check_contradictions(doc_ids, question)
"""
from __future__ import annotations
import json
import os
import re
import time
from pathlib import Path
from typing import List, Optional

from langchain_core.tools import tool

METADATA_PATH = Path(os.getenv("CORPUS_PATH", "./policy_corpus")) / "metadata.json"

_metadata_cache = {}


def _load_metadata():
    global _metadata_cache
    if not _metadata_cache:
        with open(METADATA_PATH, encoding="utf-8") as f:
            data = json.load(f)
        _metadata_cache = data["documents"]
    return _metadata_cache


def _get_llm():
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-3-flash-preview"),
        google_api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0,
    )


@tool
def retrieve(
    query: str,
    top_k: int = 8,
    exclude_superseded: bool = True,
    category_filter: str = "",
) -> str:
    """
    Search the policy corpus for chunks relevant to the query.
    Use exclude_superseded=True (default) to only return current policies.
    Set exclude_superseded=False when the user explicitly asks about old/historical policies.
    category_filter can be one of: HR, Travel, Finance, IT, Client, Operations, Legal, Communications.
    Returns a JSON list of matching chunks with doc_id, section, text, and metadata.
    """
    from agent.retriever import hybrid_search

    results = hybrid_search(
        query=query,
        top_k=top_k,
        exclude_superseded=exclude_superseded,
        category_filter=category_filter if category_filter else None,
    )

    output = []
    for r in results:
        meta = r.get("metadata", {})
        output.append({
            "chunk_id": r["chunk_id"],
            "doc_id": r["doc_id"],
            "section_title": r.get("section_title", ""),
            "text": r["text"],
            "title": meta.get("title", ""),
            "effective_date": meta.get("effective_date", ""),
            "superseded_by": meta.get("superseded_by", ""),
            "category": meta.get("category", ""),
            "rrf_score": round(r.get("rrf_score", 0.0), 4),
        })

    return json.dumps(output, ensure_ascii=False, indent=2)


@tool
def get_document_metadata(doc_id: str) -> str:
    """
    Get metadata for a specific document by its ID (e.g. POL-HR-001).
    Returns title, category, department, effective_date, superseded_by, supersedes, format.
    Use this to check if a document is current or has been superseded.
    """
    meta = _load_metadata()
    if doc_id not in meta:
        return json.dumps({"error": f"Document {doc_id} not found in metadata"})

    info = meta[doc_id]
    return json.dumps({
        "doc_id": doc_id,
        "title": info.get("title", ""),
        "category": info.get("category", ""),
        "department": info.get("department", ""),
        "effective_date": info.get("effective_date", ""),
        "superseded_by": info.get("superseded_by"),
        "supersedes": info.get("supersedes"),
        "format": info.get("format", ""),
        "is_current": info.get("superseded_by") is None,
    })


@tool
def check_contradictions(doc_ids: List[str], question: str) -> str:
    """
    Check whether documents in doc_ids contradict each other regarding the question.
    Pass the list of doc_ids retrieved so far and the original question.
    Returns JSON: {has_contradiction: bool, conflicts: [{doc_a, doc_b, claim_a, claim_b}], summary: str}
    IMPORTANT: Call this whenever you have retrieved chunks from 2+ documents on the same topic.
    """
    from store import chroma_store

    # Collect top chunks per doc
    doc_texts = {}
    for doc_id in doc_ids:
        chunks = chroma_store.get_chunks_by_doc_id(doc_id)
        if chunks:
            # Sort by chunk_index and take first 3 chunks (most relevant usually early in doc)
            chunks.sort(key=lambda c: c.get("metadata", {}).get("chunk_index", 0))
            combined = "\n\n".join(c["text"] for c in chunks[:4])
            doc_texts[doc_id] = combined

    if len(doc_texts) < 2:
        return json.dumps({
            "has_contradiction": False,
            "conflicts": [],
            "summary": "Not enough documents to compare.",
        })

    # Build prompt
    docs_block = "\n\n".join(
        f"=== {doc_id} ===\n{text}" for doc_id, text in doc_texts.items()
    )

    prompt = f"""You are a policy compliance analyst. Examine the following excerpts from {len(doc_texts)} policy documents.

Question being asked: {question}

Documents:
{docs_block}

Task: Identify any direct contradictions between these documents specifically regarding the question above.
A contradiction means Document A states one thing and Document B states something incompatible.
IMPORTANT: Different numerical values (dates, days, amounts, thresholds, budgets) for the same item ARE contradictions, even if one document says it is only a summary or defers to standalone policies.
Differences in scope, phrasing, or level of detail are NOT contradictions.

Respond in valid JSON with this exact structure:
{{
  "has_contradiction": true or false,
  "conflicts": [
    {{
      "doc_a": "POL-XX-XXX",
      "doc_b": "POL-XX-XXX",
      "claim_a": "what doc_a says",
      "claim_b": "what doc_b says (contradicts claim_a)"
    }}
  ],
  "summary": "one-sentence summary of the situation"
}}

If no contradictions exist, return has_contradiction=false and an empty conflicts array."""

    from agent.rate_limiter import wait_for_slot
    llm = _get_llm()
    for attempt in range(6):
        try:
            wait_for_slot()
            response = llm.invoke(prompt)
            # Handle list-of-parts content format (gemini-3)
            raw = response.content
            if isinstance(raw, list):
                text = "\n".join(
                    item.get("text", "") if isinstance(item, dict) else str(item)
                    for item in raw
                ).strip()
            else:
                text = (raw or "").strip()
            # Strip markdown fences if present
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            return text.strip()
        except Exception as e:
            msg = str(e)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                m = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
                wait = float(m.group(1)) + 2 if m else 15.0
            else:
                wait = 2 ** attempt
            time.sleep(wait)

    return json.dumps({
        "has_contradiction": False,
        "conflicts": [],
        "summary": "Contradiction check failed due to API error.",
    })


# Export as a list for binding to the LLM
TOOLS = [retrieve, get_document_metadata, check_contradictions]
