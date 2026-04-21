"""
CLI entry point for the Meridian Policy Advisor.

Usage:
    python ask.py "What is the standard notice period?"
    python ask.py --json "How many days paternity leave?"
    python ask.py "ما هي إجازة الحداد؟"
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path

# Ensure UTF-8 output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from dotenv import load_dotenv
load_dotenv()


def format_answer(state: dict, json_output: bool = False) -> str:
    if json_output:
        output = {
            "question": state.get("question"),
            "answer": state.get("final_answer"),
            "citations": state.get("citations", []),
            "confidence": state.get("confidence"),
            "language": state.get("language"),
            "trace": state.get("trace", {}),
        }
        return json.dumps(output, ensure_ascii=False, indent=2)

    lines = []
    lines.append("=" * 70)
    lines.append(f"QUESTION: {state.get('question')}")
    if state.get("language") == "ar":
        lines.append(f"(Translated: {state.get('translated_question')})")
    lines.append("")
    lines.append("ANSWER:")
    lines.append(state.get("final_answer", "No answer generated."))
    lines.append("")

    citations = state.get("citations", [])
    if citations:
        lines.append("CITATIONS:")
        for i, c in enumerate(citations, 1):
            title = c.get("title") or c.get("doc_id")
            section = c.get("section_title", "")
            doc_id = c.get("doc_id", "")
            lines.append(f"  [{i}] {doc_id} — {title}" + (f" (§{section})" if section else ""))
        lines.append("")

    lines.append(f"CONFIDENCE: {state.get('confidence', 'unknown').upper()}")
    lines.append("")

    # Show condensed trace
    trace = state.get("trace", {})
    if trace.get("plan"):
        lines.append("PLAN:")
        for line in trace["plan"].splitlines()[:6]:
            lines.append(f"  {line}")
        lines.append("")

    tool_calls = trace.get("tool_calls", [])
    if tool_calls:
        lines.append(f"TOOL CALLS ({len(tool_calls)}):")
        for tc in tool_calls:
            args_preview = str(tc.get("args", {}))[:80]
            lines.append(f"  • {tc['tool']}({args_preview})")
        lines.append("")

    critique_0 = trace.get("critique_round_0", {})
    if critique_0:
        if critique_0.get("all_supported"):
            lines.append("CRITIQUE: All sentences grounded in source documents. [OK]")
        else:
            unsupported = critique_0.get("unsupported_sentences", [])
            lines.append(f"CRITIQUE: {len(unsupported)} sentence(s) revised for groundedness.")
        lines.append("")

    lines.append("=" * 70)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Meridian Policy Advisor CLI")
    parser.add_argument("question", help="The policy question to answer")
    parser.add_argument("--json", action="store_true", dest="json_output",
                        help="Output machine-readable JSON")
    parser.add_argument("--corpus", default=None,
                        help="Override corpus path (sets CORPUS_PATH env var)")
    args = parser.parse_args()

    if args.corpus:
        os.environ["CORPUS_PATH"] = args.corpus

    # Validate API key
    if not os.getenv("GEMINI_API_KEY"):
        print("ERROR: GEMINI_API_KEY not set. Create a .env file or export the variable.")
        sys.exit(1)

    # Validate stores are ready
    from store import chroma_store, bm25_store
    if chroma_store.count() == 0 or not bm25_store.index_exists():
        print("ERROR: Corpus not indexed. Run: python ingest.py")
        sys.exit(1)

    from agent.graph import run_agent

    if not args.json_output:
        print(f"\nProcessing: {args.question!r}")
        print("(This may take 15-30 seconds for multi-step reasoning...)\n")

    state = run_agent(args.question)
    print(format_answer(state, json_output=args.json_output))


if __name__ == "__main__":
    main()
