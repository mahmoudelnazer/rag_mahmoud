"""
LangGraph node functions for the policy advisor agent.
"""
from __future__ import annotations
import json
import os
import re
import time
from typing import Any, Dict

from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from agent.state import AgentState
from agent.rate_limiter import wait_for_slot
from agent.prompts import (
    SYSTEM_PROMPT,
    PLANNER_PROMPT,
    DRAFTER_PROMPT,
    CRITIC_PROMPT,
    REVISER_PROMPT,
    TRANSLATE_TO_ENGLISH_PROMPT,
    TRANSLATE_TO_ARABIC_PROMPT,
)
from agent.tools import TOOLS


def _get_llm(temperature: float = 0):
    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-3-flash-preview"),
        google_api_key=os.getenv("GEMINI_API_KEY"),
        temperature=temperature,
    )


def _extract_text(content) -> str:
    """Extract plain text from LLM response content (handles list-of-parts format)."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts).strip()
    return str(content).strip()


def _parse_retry_after(error_msg: str) -> float:
    """Extract retry-after seconds from a 429 error message."""
    m = re.search(r"retry in (\d+(?:\.\d+)?)s", str(error_msg), re.IGNORECASE)
    if m:
        return float(m.group(1)) + 2  # add 2s buffer
    m = re.search(r"retryDelay.*?(\d+)s", str(error_msg))
    if m:
        return float(m.group(1)) + 2
    return 15.0  # default wait


def _call_llm_text(prompt: str, temperature: float = 0) -> str:
    """Simple single-turn LLM call returning plain text. Respects retry-after on 429."""
    llm = _get_llm(temperature)
    for attempt in range(8):
        try:
            wait_for_slot()
            resp = llm.invoke(prompt)
            return _extract_text(resp.content)
        except Exception as e:
            msg = str(e)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                wait = _parse_retry_after(msg)
                print(f"  Rate limited, waiting {wait:.0f}s (attempt {attempt+1}/8)...")
            else:
                wait = min(3 ** attempt, 30)
                print(f"  LLM call failed (attempt {attempt+1}/8): {msg[:100]}. Retry in {wait}s...")
            time.sleep(wait)
    raise RuntimeError("LLM call failed after 8 attempts")


# ── Node: language_detect ────────────────────────────────────────────────────

def language_detect(state: AgentState) -> Dict:
    """Detect question language. Translate to English if Arabic."""
    question = state["question"]
    language = "en"

    try:
        from langdetect import detect
        lang = detect(question)
        if lang == "ar":
            language = "ar"
    except Exception:
        pass

    translated = question
    if language == "ar":
        translated = _call_llm_text(TRANSLATE_TO_ENGLISH_PROMPT.format(question=question))

    trace = state.get("trace", {})
    trace["language"] = language
    trace["translated_question"] = translated

    return {
        "language": language,
        "translated_question": translated,
        "retrieved_chunks": [],
        "metadata_results": {},
        "contradiction_results": [],
        "critique_round": 0,
        "trace": trace,
    }


# ── Node: planner ────────────────────────────────────────────────────────────

def planner(state: AgentState) -> Dict:
    """Produce a retrieval and answering plan."""
    question = state.get("translated_question") or state["question"]
    plan = _call_llm_text(PLANNER_PROMPT.format(question=question))

    trace = state.get("trace", {})
    trace["plan"] = plan

    # Initialise message thread with system prompt + first human message
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Question: {question}\n\nPlan:\n{plan}\n\nNow use your tools to research and answer this question. When done, say FINAL_ANSWER_READY."),
    ]

    return {"plan": plan, "messages": messages, "trace": trace}


# ── Node: agent_loop ─────────────────────────────────────────────────────────

def agent_loop(state: AgentState) -> Dict:
    """
    LLM decides which tools to call. Runs until LLM says FINAL_ANSWER_READY
    or max iterations reached.
    """
    llm = _get_llm()
    llm_with_tools = llm.bind_tools(TOOLS)

    messages = list(state["messages"])
    retrieved_chunks = list(state.get("retrieved_chunks", []))
    metadata_results = dict(state.get("metadata_results", {}))
    contradiction_results = list(state.get("contradiction_results", []))

    trace = state.get("trace", {})
    tool_call_log = trace.get("tool_calls", [])

    max_iterations = 10
    for iteration in range(max_iterations):
        for attempt in range(8):
            try:
                wait_for_slot()
                response = llm_with_tools.invoke(messages)
                break
            except Exception as e:
                msg = str(e)
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    wait = _parse_retry_after(msg)
                    print(f"  Agent loop rate limited, waiting {wait:.0f}s (attempt {attempt+1}/8)...")
                else:
                    wait = min(3 ** attempt, 30)
                    print(f"  Agent loop LLM failed (attempt {attempt+1}/8): {msg[:80]}. Retry in {wait}s...")
                time.sleep(wait)
        else:
            break

        messages.append(response)

        # Check if LLM is done
        content = _extract_text(response.content or "")
        if "FINAL_ANSWER_READY" in content and not response.tool_calls:
            break

        # Execute tool calls
        if response.tool_calls:
            for tc in response.tool_calls:
                tool_name = tc["name"]
                tool_args = tc["args"]
                tool_id = tc["id"]

                tool_call_log.append({
                    "iteration": iteration,
                    "tool": tool_name,
                    "args": tool_args,
                })

                # Find and execute tool
                tool_fn = next((t for t in TOOLS if t.name == tool_name), None)
                if tool_fn is None:
                    result = f"Tool {tool_name} not found"
                else:
                    try:
                        result = tool_fn.invoke(tool_args)
                    except Exception as e:
                        result = f"Tool error: {e}"

                tool_call_log[-1]["result_preview"] = str(result)[:300]

                # Parse and accumulate results
                try:
                    parsed = json.loads(result)
                    if tool_name == "retrieve" and isinstance(parsed, list):
                        retrieved_chunks.extend(parsed)
                    elif tool_name == "get_document_metadata" and isinstance(parsed, dict):
                        doc_id = parsed.get("doc_id", "")
                        if doc_id:
                            metadata_results[doc_id] = parsed
                    elif tool_name == "check_contradictions" and isinstance(parsed, dict):
                        if parsed.get("has_contradiction"):
                            contradiction_results.append(parsed)
                except (json.JSONDecodeError, TypeError):
                    pass

                messages.append(
                    ToolMessage(content=str(result), tool_call_id=tool_id)
                )
        elif not response.tool_calls:
            # LLM responded without tool calls and without FINAL_ANSWER_READY
            # Give it one more nudge
            if iteration < max_iterations - 1:
                messages.append(
                    HumanMessage(content="Continue your research. Use tools to retrieve more information, then say FINAL_ANSWER_READY when done.")
                )
            else:
                break

    trace["tool_calls"] = tool_call_log

    return {
        "messages": messages,
        "retrieved_chunks": retrieved_chunks,
        "metadata_results": metadata_results,
        "contradiction_results": contradiction_results,
        "trace": trace,
    }


# ── Node: mandatory_contradiction_check ─────────────────────────────────────

def mandatory_contradiction_check(state: AgentState) -> Dict:
    """
    After agent_loop: do a wide sweep of the same query to catch docs that were
    just outside the top-k, then run check_contradictions with all found doc_ids.
    This is the safety net that catches contradictions the LLM may have missed.
    """
    from agent.tools import check_contradictions
    from agent.retriever import hybrid_search

    chunks = list(state.get("retrieved_chunks", []))
    question = state.get("translated_question") or state["question"]
    contradiction_results = list(state.get("contradiction_results", []))
    trace = state.get("trace", {})

    # Wide sweep: top_k=20, no category filter — catch any nearby docs
    try:
        wide_results = hybrid_search(query=question, top_k=20, exclude_superseded=True)
        for r in wide_results:
            chunks.append({
                "chunk_id": r["chunk_id"],
                "doc_id": r["doc_id"],
                "text": r["text"],
                "section_title": r.get("section_title", ""),
                "title": r.get("metadata", {}).get("title", ""),
                "metadata": r.get("metadata", {}),
            })
    except Exception:
        pass

    # Collect unique doc_ids
    seen = set()
    unique_doc_ids = []
    for c in chunks:
        doc_id = c.get("doc_id", "")
        if doc_id and doc_id not in seen:
            seen.add(doc_id)
            unique_doc_ids.append(doc_id)

    if len(unique_doc_ids) >= 2:
        result_json = check_contradictions.invoke({
            "doc_ids": unique_doc_ids,
            "question": question,
        })
        try:
            result = json.loads(result_json)
            if result.get("has_contradiction"):
                if result not in contradiction_results:
                    contradiction_results.append(result)
            trace["mandatory_contradiction_check"] = result
        except Exception:
            pass

    return {
        "retrieved_chunks": chunks,
        "contradiction_results": contradiction_results,
        "trace": trace,
    }


# ── Node: drafter ────────────────────────────────────────────────────────────

def drafter(state: AgentState) -> Dict:
    """Compose a draft answer from all retrieved chunks."""
    question = state.get("translated_question") or state["question"]
    chunks = state.get("retrieved_chunks", [])
    contradictions = state.get("contradiction_results", [])

    # Deduplicate chunks by chunk_id
    seen = set()
    unique_chunks = []
    for c in chunks:
        cid = c.get("chunk_id", "")
        if cid not in seen:
            seen.add(cid)
            unique_chunks.append(c)

    chunks_text = "\n\n".join(
        f"[{c['doc_id']} / {c.get('section_title','')}]\n{c['text']}"
        for c in unique_chunks
    ) if unique_chunks else "No relevant chunks found."

    contradictions_text = json.dumps(contradictions, indent=2) if contradictions else "None detected."

    prompt = DRAFTER_PROMPT.format(
        question=question,
        language="Arabic" if state.get("language") == "ar" else "English",
        chunks=chunks_text,
        contradictions=contradictions_text,
    )

    draft = _call_llm_text(prompt)

    trace = state.get("trace", {})
    trace["draft"] = draft
    trace["chunks_used"] = len(unique_chunks)

    return {"draft_answer": draft, "retrieved_chunks": unique_chunks, "trace": trace}


# ── Node: critic ─────────────────────────────────────────────────────────────

def critic(state: AgentState) -> Dict:
    """Verify every sentence in the draft is grounded in retrieved chunks."""
    question = state.get("translated_question") or state["question"]
    draft = state.get("draft_answer", "")
    chunks = state.get("retrieved_chunks", [])

    chunks_text = "\n\n".join(
        f"[{c['doc_id']} / {c.get('section_title','')}]\n{c['text']}"
        for c in chunks
    ) if chunks else "No chunks available."

    prompt = CRITIC_PROMPT.format(
        question=question,
        chunks=chunks_text,
        draft=draft,
    )

    result_text = _call_llm_text(prompt)

    # Parse JSON critique
    try:
        if result_text.startswith("```"):
            result_text = result_text.split("```")[1]
            if result_text.startswith("json"):
                result_text = result_text[4:]
        critique_data = json.loads(result_text.strip())
    except Exception:
        critique_data = {"unsupported_sentences": [], "all_supported": True, "notes": "Parse error"}

    trace = state.get("trace", {})
    round_num = state.get("critique_round", 0)
    trace[f"critique_round_{round_num}"] = critique_data

    return {
        "critique": json.dumps(critique_data),
        "critique_round": round_num + 1,
        "trace": trace,
    }


# ── Node: reviser ────────────────────────────────────────────────────────────

def reviser(state: AgentState) -> Dict:
    """Remove or qualify unsupported sentences from the draft."""
    question = state.get("translated_question") or state["question"]
    draft = state.get("draft_answer", "")
    chunks = state.get("retrieved_chunks", [])

    try:
        critique_data = json.loads(state.get("critique", "{}"))
        unsupported = critique_data.get("unsupported_sentences", [])
    except Exception:
        unsupported = []

    if not unsupported:
        return {}  # nothing to revise

    chunks_text = "\n\n".join(
        f"[{c['doc_id']} / {c.get('section_title','')}]\n{c['text']}"
        for c in chunks
    )

    prompt = REVISER_PROMPT.format(
        question=question,
        chunks=chunks_text,
        draft=draft,
        unsupported="\n".join(f"- {s}" for s in unsupported),
    )

    revised = _call_llm_text(prompt)

    trace = state.get("trace", {})
    trace["revised_draft"] = revised

    return {"draft_answer": revised, "trace": trace}


# ── Node: finalizer ──────────────────────────────────────────────────────────

def finalizer(state: AgentState) -> Dict:
    """Build citations, compute confidence, set final_answer."""
    draft = state.get("draft_answer", "")
    chunks = state.get("retrieved_chunks", [])
    contradictions = state.get("contradiction_results", [])

    # Build citations: only include chunks whose doc_id is referenced in the draft answer
    import re as _re
    cited_doc_ids = set(_re.findall(r"POL-[A-Za-z0-9\-]+", draft))

    # If no explicit citations in draft, fall back to top-scored chunks
    if not cited_doc_ids and chunks:
        cited_doc_ids = {c["doc_id"] for c in chunks[:3]}

    citations = []
    seen_docs = set()
    for chunk in chunks:
        doc_id = chunk.get("doc_id", "")
        if doc_id in cited_doc_ids and doc_id not in seen_docs:
            seen_docs.add(doc_id)
            text_preview = chunk.get("text", "")[:120].replace("\n", " ")
            citations.append({
                "doc_id": doc_id,
                "title": chunk.get("title", ""),
                "section_title": chunk.get("section_title", ""),
                "chunk_id": chunk.get("chunk_id", ""),
                "quote": text_preview,
            })

    # Compute confidence
    try:
        critique_data = json.loads(state.get("critique", "{}"))
        all_supported = critique_data.get("all_supported", True)
        unsupported = critique_data.get("unsupported_sentences", [])
    except Exception:
        all_supported = True
        unsupported = []

    is_refusal = "cannot find an authoritative answer" in draft.lower()
    has_contradiction = bool(contradictions)

    if is_refusal:
        confidence = "low"
    elif has_contradiction:
        confidence = "medium"
    elif not all_supported or unsupported:
        confidence = "medium"
    elif len(chunks) >= 2:
        confidence = "high"
    elif len(chunks) == 1:
        confidence = "medium"
    else:
        confidence = "low"

    trace = state.get("trace", {})
    trace["final_citations"] = len(citations)
    trace["confidence"] = confidence

    return {
        "final_answer": draft,
        "citations": citations,
        "confidence": confidence,
        "trace": trace,
    }


# ── Node: language_output ────────────────────────────────────────────────────

def language_output(state: AgentState) -> Dict:
    """Translate final answer to Arabic if the original question was Arabic."""
    if state.get("language") != "ar":
        return {}

    answer = state.get("final_answer", "")
    if not answer:
        return {}

    translated = _call_llm_text(TRANSLATE_TO_ARABIC_PROMPT.format(answer=answer))

    trace = state.get("trace", {})
    trace["arabic_translation"] = True

    return {"final_answer": translated, "trace": trace}


# ── Routing functions ─────────────────────────────────────────────────────────

def should_revise(state: AgentState) -> str:
    """Route: if critique found unsupported sentences AND we haven't revised too many times, revise."""
    try:
        critique_data = json.loads(state.get("critique", "{}"))
        unsupported = critique_data.get("unsupported_sentences", [])
    except Exception:
        unsupported = []

    round_num = state.get("critique_round", 0)

    if unsupported and round_num <= 2:
        return "revise"
    return "finalize"
