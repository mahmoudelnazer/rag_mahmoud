"""
ChromaDB persistent vector store wrapper.
Stores chunks with embeddings and full metadata for filtered retrieval.
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import List, Dict, Optional
import chromadb
from chromadb.config import Settings


CHROMA_PATH = os.getenv("CHROMA_PATH", str(Path(__file__).parent.parent / ".chroma"))
COLLECTION_NAME = "policy_corpus"


def _get_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def upsert_chunks(chunks: List[Dict], embeddings: List[List[float]]):
    """Upsert chunks with pre-computed embeddings. Idempotent by chunk_id."""
    collection = _get_collection()

    ids = [c["chunk_id"] for c in chunks]
    documents = [c["text"] for c in chunks]
    metadatas = [
        {
            "doc_id": c["doc_id"],
            "section_title": c["section_title"],
            "chunk_index": c["chunk_index"],
            # Flatten doc metadata fields
            "title": c.get("title", ""),
            "category": c.get("category", ""),
            "department": c.get("department", ""),
            "effective_date": c.get("effective_date", ""),
            "superseded_by": c.get("superseded_by") or "",
            "supersedes": c.get("supersedes") or "",
            "format": c.get("format", ""),
        }
        for c in chunks
    ]

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )


def query(
    embedding: List[float],
    top_k: int = 10,
    where: Optional[Dict] = None,
) -> List[Dict]:
    """Dense vector search. Returns list of result dicts."""
    collection = _get_collection()

    kwargs = {"query_embeddings": [embedding], "n_results": min(top_k, collection.count() or top_k)}
    if where:
        kwargs["where"] = where

    results = collection.query(**kwargs)

    output = []
    if results["ids"] and results["ids"][0]:
        for i, chunk_id in enumerate(results["ids"][0]):
            output.append({
                "chunk_id": chunk_id,
                "doc_id": results["metadatas"][0][i]["doc_id"],
                "text": results["documents"][0][i],
                "section_title": results["metadatas"][0][i]["section_title"],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i] if results.get("distances") else 0.0,
            })
    return output


def get_chunks_by_doc_id(doc_id: str) -> List[Dict]:
    """Retrieve all chunks for a specific document."""
    collection = _get_collection()
    results = collection.get(
        where={"doc_id": doc_id},
        include=["documents", "metadatas"],
    )
    output = []
    for i, chunk_id in enumerate(results["ids"]):
        output.append({
            "chunk_id": chunk_id,
            "doc_id": doc_id,
            "text": results["documents"][i],
            "section_title": results["metadatas"][i]["section_title"],
            "metadata": results["metadatas"][i],
        })
    return output


def chunk_exists(chunk_id: str) -> bool:
    collection = _get_collection()
    result = collection.get(ids=[chunk_id])
    return len(result["ids"]) > 0


def count() -> int:
    return _get_collection().count()
