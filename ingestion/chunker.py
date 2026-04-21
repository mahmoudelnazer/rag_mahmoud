"""
Token-aware chunker: splits sections into ~400-token chunks with 50-token overlap.
Uses simple whitespace-based approximation (1 token ≈ 4 chars) to avoid heavy tokenizer deps.
"""
from __future__ import annotations
from typing import List, Dict


CHUNK_SIZE = 400   # target tokens per chunk
OVERLAP = 50       # overlap tokens between adjacent chunks
CHARS_PER_TOKEN = 4


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // CHARS_PER_TOKEN)


def _split_to_words(text: str) -> List[str]:
    return text.split()


def chunk_section(doc_id: str, section_title: str, text: str) -> List[Dict]:
    """Split a section into overlapping chunks. Returns list of chunk dicts."""
    words = _split_to_words(text)
    if not words:
        return []

    chunk_words = CHUNK_SIZE * CHARS_PER_TOKEN // 5   # approx words per chunk (avg 5 chars/word)
    overlap_words = OVERLAP * CHARS_PER_TOKEN // 5

    chunks = []
    start = 0
    chunk_idx = 0

    while start < len(words):
        end = min(start + chunk_words, len(words))
        chunk_text = " ".join(words[start:end])
        chunks.append({
            "chunk_id": f"{doc_id}::chunk_{chunk_idx}",
            "doc_id": doc_id,
            "section_title": section_title,
            "text": chunk_text,
            "chunk_index": chunk_idx,
        })
        chunk_idx += 1
        if end == len(words):
            break
        start = end - overlap_words

    return chunks


def chunk_document(doc_id: str, sections: List[Dict]) -> List[Dict]:
    """Chunk all sections of a document. Each chunk preserves section_title context."""
    all_chunks = []
    global_idx = 0
    for section in sections:
        raw_chunks = chunk_section(doc_id, section["section_title"], section["text"])
        for c in raw_chunks:
            c["chunk_id"] = f"{doc_id}::chunk_{global_idx}"
            c["chunk_index"] = global_idx
            global_idx += 1
            all_chunks.append(c)
    return all_chunks
