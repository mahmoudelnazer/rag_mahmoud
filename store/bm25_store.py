"""
BM25 keyword index backed by rank-bm25, persisted as a pickle file.
"""
from __future__ import annotations
import os
import pickle
from pathlib import Path
from typing import List, Dict, Optional

BM25_PATH = os.getenv("BM25_INDEX_PATH", str(Path(__file__).parent.parent / ".bm25_index.pkl"))


def _tokenize(text: str) -> List[str]:
    return text.lower().split()


def build_index(chunks: List[Dict]):
    """Build BM25 index from chunks and persist to disk."""
    from rank_bm25 import BM25Okapi

    corpus = [_tokenize(c["text"]) for c in chunks]
    chunk_ids = [c["chunk_id"] for c in chunks]
    doc_ids = [c["doc_id"] for c in chunks]
    texts = [c["text"] for c in chunks]
    sections = [c.get("section_title", "") for c in chunks]
    metadatas = [c.get("metadata", {}) or {} for c in chunks]

    bm25 = BM25Okapi(corpus)

    index_data = {
        "bm25": bm25,
        "chunk_ids": chunk_ids,
        "doc_ids": doc_ids,
        "texts": texts,
        "sections": sections,
        "metadatas": metadatas,
    }

    with open(BM25_PATH, "wb") as f:
        pickle.dump(index_data, f)

    print(f"  BM25 index saved: {len(chunks)} chunks -> {BM25_PATH}")


def _load_index() -> Dict:
    if not Path(BM25_PATH).exists():
        raise FileNotFoundError(f"BM25 index not found at {BM25_PATH}. Run ingest.py first.")
    with open(BM25_PATH, "rb") as f:
        return pickle.load(f)


def search(
    query: str,
    top_k: int = 10,
    exclude_superseded_ids: Optional[set] = None,
) -> List[Dict]:
    """BM25 keyword search. Returns list of result dicts ranked by BM25 score."""
    data = _load_index()
    bm25 = data["bm25"]
    tokenized_query = _tokenize(query)
    scores = bm25.get_scores(tokenized_query)

    # Pair scores with indices, sort descending
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)

    results = []
    for idx, score in ranked:
        if score <= 0:
            continue
        chunk_id = data["chunk_ids"][idx]
        doc_id = data["doc_ids"][idx]

        if exclude_superseded_ids and doc_id in exclude_superseded_ids:
            continue

        results.append({
            "chunk_id": chunk_id,
            "doc_id": doc_id,
            "text": data["texts"][idx],
            "section_title": data["sections"][idx],
            "metadata": data["metadatas"][idx],
            "bm25_score": float(score),
        })

        if len(results) >= top_k:
            break

    return results


def index_exists() -> bool:
    return Path(BM25_PATH).exists()
