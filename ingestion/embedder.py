"""
Embed text chunks using Gemini gemini-embedding-001 via google.genai SDK.
Free tier limit: 100 req/min. We embed individually with rate limiting.
"""
from __future__ import annotations
import os
import re
import time
from typing import List

from google import genai
from google.genai import types


EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
# 100 RPM free tier → 0.65s/req gives ~92 RPM (safe margin)
REQUEST_INTERVAL = float(os.getenv("EMBED_REQUEST_INTERVAL", "0.65"))


def _get_client():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable not set")
    return genai.Client(api_key=api_key)


def _embed_single(client, text: str, task_type: str = "RETRIEVAL_DOCUMENT") -> List[float]:
    """Embed one text string with retry on rate limit."""
    for attempt in range(8):
        try:
            result = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=[text],
                config=types.EmbedContentConfig(task_type=task_type),
            )
            return result.embeddings[0].values
        except Exception as e:
            msg = str(e)
            # Try to parse retry-after from error
            m = re.search(r"retry.*?(\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
            wait = float(m.group(1)) + 1 if m else (2 ** attempt)
            wait = min(wait, 65)  # cap at 65s
            if attempt < 7:
                print(f"  Embed retry {attempt+1}/7 in {wait:.1f}s: {msg[:80]}")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Embedding failed after 8 attempts")


def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a list of texts, one at a time with rate limiting."""
    client = _get_client()
    embeddings = []
    for i, text in enumerate(texts):
        if i > 0:
            time.sleep(REQUEST_INTERVAL)
        if i % 20 == 0 and i > 0:
            print(f"  Embedded {i}/{len(texts)}...")
        emb = _embed_single(client, text, "RETRIEVAL_DOCUMENT")
        embeddings.append(emb)
    return embeddings


def embed_query(text: str) -> List[float]:
    """Embed a single query string."""
    client = _get_client()
    return _embed_single(client, text, "RETRIEVAL_QUERY")
