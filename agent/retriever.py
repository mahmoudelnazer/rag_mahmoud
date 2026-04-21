"""
Hybrid retrieval: dense (ChromaDB) + keyword (BM25) fused via Reciprocal Rank Fusion (RRF).
"""
from __future__ import annotations
import json
import os
from pathlib import Path
from typing import List, Dict, Optional, Set

from ingestion.embedder import embed_query
from store import chroma_store, bm25_store

METADATA_PATH = Path(os.getenv("CORPUS_PATH", "./policy_corpus")) / "metadata.json"

_metadata_cache: Dict = {}


def _load_metadata() -> Dict:
    global _metadata_cache
    if not _metadata_cache:
        with open(METADATA_PATH, encoding="utf-8") as f:
            data = json.load(f)
        _metadata_cache = data["documents"]
    return _metadata_cache


def _get_superseded_doc_ids() -> Set[str]:
    """Return doc_ids that have been superseded (have a superseded_by value)."""
    meta = _load_metadata()
    return {doc_id for doc_id, info in meta.items() if info.get("superseded_by")}


def _rrf_fuse(
    dense_results: List[Dict],
    bm25_results: List[Dict],
    k: int = 60,
) -> List[Dict]:
    """
    Reciprocal Rank Fusion.
    score(d) = Σ 1 / (k + rank_i(d))
    """
    scores: Dict[str, float] = {}
    chunk_map: Dict[str, Dict] = {}

    for rank, item in enumerate(dense_results):
        cid = item["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
        chunk_map[cid] = item

    for rank, item in enumerate(bm25_results):
        cid = item["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
        if cid not in chunk_map:
            chunk_map[cid] = item

    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    results = []
    for cid, score in fused:
        item = dict(chunk_map[cid])
        item["rrf_score"] = score
        results.append(item)
    return results


def hybrid_search(
    query: str,
    top_k: int = 5,
    exclude_superseded: bool = True,
    category_filter: Optional[str] = None,
) -> List[Dict]:
    """
    Hybrid dense + BM25 search with RRF fusion.
    Returns top_k chunks, each with doc_id, text, section_title, metadata, rrf_score.
    """
    superseded_ids = _get_superseded_doc_ids() if exclude_superseded else set()

    # Build Chroma where-filter
    chroma_where = None
    filters = []
    if exclude_superseded:
        filters.append({"superseded_by": {"$eq": ""}})
    if category_filter:
        filters.append({"category": {"$eq": category_filter}})

    if len(filters) == 1:
        chroma_where = filters[0]
    elif len(filters) > 1:
        chroma_where = {"$and": filters}

    # Dense search
    query_emb = embed_query(query)
    dense_results = chroma_store.query(
        embedding=query_emb,
        top_k=top_k * 3,
        where=chroma_where,
    )

    # BM25 search
    bm25_results = bm25_store.search(
        query=query,
        top_k=top_k * 3,
        exclude_superseded_ids=superseded_ids if exclude_superseded else None,
    )

    # Post-filter BM25 by category if needed
    if category_filter:
        bm25_results = [r for r in bm25_results if r.get("metadata", {}).get("category") == category_filter]

    # Fuse
    fused = _rrf_fuse(dense_results, bm25_results)
    return fused[:top_k]
