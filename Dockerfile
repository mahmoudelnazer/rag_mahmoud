FROM python:3.11-slim

WORKDIR /app

# Install system deps for pdfplumber
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# policy_corpus is NOT included in the image — mount it at runtime
# Example:
#   docker run -e GEMINI_API_KEY=... \
#     -v $(pwd)/policy_corpus:/app/policy_corpus \
#     -v $(pwd)/.chroma:/app/.chroma \
#     meridian-rag python ingest.py

ENV CORPUS_PATH=/app/policy_corpus
ENV CHROMA_PATH=/app/.chroma
ENV BM25_INDEX_PATH=/app/.bm25_index.pkl

CMD ["python", "ask.py", "--help"]
