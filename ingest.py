"""
Ingestion pipeline: parse → chunk → embed → store.
Idempotent: safe to re-run without duplicating data.

Usage:
    python ingest.py
    python ingest.py --corpus ./policy_corpus --force
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

CORPUS_PATH = Path(os.getenv("CORPUS_PATH", "./policy_corpus"))
METADATA_FILE = "metadata.json"

# Extension map: metadata format → file extension(s) to look for
FORMAT_EXTENSIONS = {
    "markdown": [".md"],
    "pdf": [".pdf"],
    "docx": [".docx"],
}


def find_document_path(corpus_dir: Path, doc_id: str, fmt: str) -> Path | None:
    """Find the actual file for a doc_id given its format."""
    extensions = FORMAT_EXTENSIONS.get(fmt, [f".{fmt}"])
    for ext in extensions:
        candidate = corpus_dir / f"{doc_id}{ext}"
        if candidate.exists():
            return candidate
    return None


def main():
    parser = argparse.ArgumentParser(description="Ingest policy corpus into vector + BM25 stores.")
    parser.add_argument("--corpus", default=str(CORPUS_PATH), help="Path to policy_corpus directory")
    parser.add_argument("--force", action="store_true", help="Rebuild BM25 index even if it exists")
    args = parser.parse_args()

    corpus_dir = Path(args.corpus)
    if not corpus_dir.exists():
        print(f"ERROR: Corpus directory not found: {corpus_dir}")
        sys.exit(1)

    # Load metadata
    metadata_path = corpus_dir / METADATA_FILE
    with open(metadata_path, encoding="utf-8") as f:
        metadata = json.load(f)
    documents = metadata["documents"]
    print(f"Found {len(documents)} documents in metadata.json")

    from ingestion.parsers import parse_document
    from ingestion.chunker import chunk_document
    from ingestion.embedder import embed_texts
    from store import chroma_store, bm25_store

    all_chunks: list[dict] = []
    new_chunks: list[dict] = []  # only chunks not yet in Chroma

    print("\n--- Parsing and chunking ---")
    for doc_id, doc_meta in documents.items():
        fmt = doc_meta.get("format", "markdown")
        doc_path = find_document_path(corpus_dir, doc_id, fmt)

        if doc_path is None:
            print(f"  WARNING: File not found for {doc_id} (format={fmt}), skipping")
            continue

        try:
            sections = parse_document(doc_path)
        except Exception as e:
            print(f"  WARNING: Failed to parse {doc_path.name}: {e}")
            continue

        chunks = chunk_document(doc_id, sections)

        # Attach document metadata to each chunk
        for chunk in chunks:
            chunk.update({
                "title": doc_meta.get("title", ""),
                "category": doc_meta.get("category", ""),
                "department": doc_meta.get("department", ""),
                "effective_date": doc_meta.get("effective_date", ""),
                "superseded_by": doc_meta.get("superseded_by") or "",
                "supersedes": doc_meta.get("supersedes") or "",
                "format": fmt,
                "metadata": {
                    "doc_id": doc_id,
                    "title": doc_meta.get("title", ""),
                    "category": doc_meta.get("category", ""),
                    "department": doc_meta.get("department", ""),
                    "effective_date": doc_meta.get("effective_date", ""),
                    "superseded_by": doc_meta.get("superseded_by") or "",
                    "supersedes": doc_meta.get("supersedes") or "",
                    "format": fmt,
                    "section_title": "",  # filled per chunk
                },
            })
            # fix section_title in nested metadata
            chunk["metadata"]["section_title"] = chunk["section_title"]

        all_chunks.extend(chunks)

        # Check which chunks are new (not yet in Chroma)
        doc_new = [c for c in chunks if not chroma_store.chunk_exists(c["chunk_id"])]
        new_chunks.extend(doc_new)
        status = f"{len(doc_new)} new" if doc_new else "already indexed"
        print(f"  {doc_id}: {len(chunks)} chunks ({status})")

    print(f"\nTotal chunks: {len(all_chunks)} | New to embed: {len(new_chunks)}")

    if new_chunks:
        print("\n--- Embedding new chunks ---")
        texts = [c["text"] for c in new_chunks]
        print(f"  Embedding {len(texts)} chunks with {os.getenv('GEMINI_EMBEDDING_MODEL', 'models/text-embedding-004')}...")
        embeddings = embed_texts(texts)
        print(f"  Upserting to ChromaDB...")
        chroma_store.upsert_chunks(new_chunks, embeddings)
        print(f"  ChromaDB now has {chroma_store.count()} chunks")
    else:
        print("  All chunks already in ChromaDB — skipping embedding")

    # Always rebuild BM25 if forced or missing
    if args.force or not bm25_store.index_exists():
        print("\n--- Building BM25 index ---")
        bm25_store.build_index(all_chunks)
    else:
        print("\n  BM25 index already exists — skipping (use --force to rebuild)")

    print("\n=== Ingestion complete ===")
    print(f"  ChromaDB: {chroma_store.count()} chunks")
    print(f"  BM25 index: {bm25_store.index_exists()}")


if __name__ == "__main__":
    main()
