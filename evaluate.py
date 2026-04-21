"""
Evaluation harness: runs all 15 questions through the agent and writes results.json.

Usage:
    python evaluate.py
    python evaluate.py --questions ./policy_corpus/eval_questions.json --output results.json
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from pathlib import Path

# Ensure UTF-8 output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

from dotenv import load_dotenv
load_dotenv()


def detect_language(text: str) -> str:
    try:
        from langdetect import detect
        return detect(text)
    except Exception:
        return "en"


def main():
    parser = argparse.ArgumentParser(description="Evaluate the policy advisor against eval_questions.json")
    parser.add_argument("--questions", default=None,
                        help="Path to eval_questions.json (default: ./policy_corpus/eval_questions.json)")
    parser.add_argument("--output", default="results.json",
                        help="Output file path (default: results.json)")
    parser.add_argument("--corpus", default=None,
                        help="Override corpus path")
    args = parser.parse_args()

    if args.corpus:
        os.environ["CORPUS_PATH"] = args.corpus

    corpus_path = Path(os.getenv("CORPUS_PATH", "./policy_corpus"))
    questions_path = Path(args.questions) if args.questions else corpus_path / "eval_questions.json"

    if not questions_path.exists():
        print(f"ERROR: Questions file not found: {questions_path}")
        sys.exit(1)

    # Validate API key
    if not os.getenv("GEMINI_API_KEY"):
        print("ERROR: GEMINI_API_KEY not set.")
        sys.exit(1)

    # Validate stores
    from store import chroma_store, bm25_store
    if chroma_store.count() == 0 or not bm25_store.index_exists():
        print("ERROR: Corpus not indexed. Run: python ingest.py")
        sys.exit(1)

    with open(questions_path, encoding="utf-8") as f:
        eval_data = json.load(f)

    questions = eval_data["questions"]
    print(f"Loaded {len(questions)} evaluation questions")
    print(f"Output: {args.output}\n")

    from agent.graph import run_agent

    results = []
    for i, q in enumerate(questions, 1):
        qid = q["id"]
        qtype = q["type"]
        question_text = q["question"]
        expected_lang = q.get("expected_language", "en")

        print(f"[{i}/{len(questions)}] {qid} ({qtype}): {question_text[:60]}...")

        start_time = time.time()
        try:
            state = run_agent(question_text)
            elapsed = time.time() - start_time

            final_answer = state.get("final_answer", "")
            answer_lang = detect_language(final_answer) if final_answer else "en"

            result = {
                "id": qid,
                "type": qtype,
                "question": question_text,
                "answer": final_answer,
                "citations": state.get("citations", []),
                "confidence": state.get("confidence", "low"),
                "language": state.get("language", "en"),
                "language_match": answer_lang == expected_lang,
                "elapsed_seconds": round(elapsed, 1),
                "trace": {
                    "plan": state.get("trace", {}).get("plan", ""),
                    "tool_calls": state.get("trace", {}).get("tool_calls", []),
                    "draft": state.get("trace", {}).get("draft", ""),
                    "critique_round_0": state.get("trace", {}).get("critique_round_0", {}),
                    "chunks_used": state.get("trace", {}).get("chunks_used", 0),
                    "has_contradiction": bool(state.get("contradiction_results")),
                },
                "error": None,
            }
            print(f"  [OK] Confidence: {result['confidence']} | Citations: {len(result['citations'])} | {elapsed:.1f}s")

        except Exception as e:
            elapsed = time.time() - start_time
            print(f"  [FAIL] ERROR: {e}")
            result = {
                "id": qid,
                "type": qtype,
                "question": question_text,
                "answer": "",
                "citations": [],
                "confidence": "low",
                "language": expected_lang,
                "language_match": False,
                "elapsed_seconds": round(elapsed, 1),
                "trace": {},
                "error": str(e),
            }

        results.append(result)

        # Brief pause between questions to respect rate limits
        if i < len(questions):
            time.sleep(2)

    # Write results
    output = {
        "version": "1.0",
        "model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        "total_questions": len(results),
        "results": results,
        "summary": {
            "high_confidence": sum(1 for r in results if r["confidence"] == "high"),
            "medium_confidence": sum(1 for r in results if r["confidence"] == "medium"),
            "low_confidence": sum(1 for r in results if r["confidence"] == "low"),
            "language_matches": sum(1 for r in results if r["language_match"]),
            "errors": sum(1 for r in results if r["error"]),
        },
    }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"\n=== Evaluation complete ===")
    print(f"  High confidence: {output['summary']['high_confidence']}/{len(results)}")
    print(f"  Medium confidence: {output['summary']['medium_confidence']}/{len(results)}")
    print(f"  Low confidence: {output['summary']['low_confidence']}/{len(results)}")
    print(f"  Language matches: {output['summary']['language_matches']}/{len(results)}")
    print(f"  Errors: {output['summary']['errors']}/{len(results)}")
    print(f"  Results written to: {args.output}")


if __name__ == "__main__":
    main()
