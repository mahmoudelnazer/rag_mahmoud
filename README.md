# Meridian Policy Advisor — Agentic RAG System

**Assessment:** AIE-2026-01 | **Candidate:** Mahmoud Salama Elnazer

An agentic RAG assistant that answers employee questions about corporate policy, handles contradictions between documents, respects policy supersession, composes answers across multiple documents, and refuses out-of-scope questions.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set up environment
cp .env.example .env
# Edit .env and set GEMINI_API_KEY

# 3. Place the policy corpus
# Copy the policy_corpus/ folder to the project root

# 4. Ingest the corpus (one-time, ~5 min on free tier)
python ingest.py

# 5. Ask a question
python ask.py "What is the standard notice period?"
python ask.py "ما هي إجازة الحداد؟"
python ask.py --json "How many days of paternity leave am I entitled to?"

# 6. Run the evaluation harness
python evaluate.py
# → writes results.json
```

### Docker

```bash
docker build -t meridian-rag .
docker run -e GEMINI_API_KEY=your_key \
  -v $(pwd)/policy_corpus:/app/policy_corpus \
  -v $(pwd)/.chroma:/app/.chroma \
  meridian-rag python ingest.py

docker run -e GEMINI_API_KEY=your_key \
  -v $(pwd)/.chroma:/app/.chroma \
  -v $(pwd)/.bm25_index.pkl:/app/.bm25_index.pkl \
  meridian-rag python ask.py "What is the notice period?"
```

### Switching LLM to Gemini Free Tier

The system is fully configurable via environment variables. To use the free tier:

```bash
# .env
GEMINI_API_KEY=your_free_key
GEMINI_MODEL=gemini-2.5-flash          # or gemini-2.0-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
```

The free tier has 5–15 RPM limits. The system automatically respects retry-after times from 429 responses. Evaluation of 15 questions takes approximately 30–40 minutes on the free tier.

---

## Architecture

```
                    ┌─────────────────────────────────────────────────────────┐
  User Question     │              LangGraph Agent Pipeline                   │
  ──────────────►  │                                                           │
                    │  language_detect                                          │
                    │       │ (detect Arabic; translate to English if needed)   │
                    │       ▼                                                   │
                    │  planner                                                  │
                    │       │ (LLM: decompose, identify doc categories,        │
                    │       │  plan retrieval strategy)                         │
                    │       ▼                                                   │
                    │  agent_loop  ◄──────────────────────────────────┐        │
                    │       │  LLM decides tool calls:                 │        │
                    │       │  • retrieve(query, top_k, ...)           │        │
                    │       │  • get_document_metadata(doc_id)         │        │
                    │       │  • check_contradictions(doc_ids, ...)    │        │
                    │       └──────────── tool_executor ───────────────┘        │
                    │       │ (until LLM says FINAL_ANSWER_READY)               │
                    │       ▼                                                   │
                    │  mandatory_contradiction_check                            │
                    │       │ (wide sweep top_k=20; check ALL retrieved docs    │
                    │       │  for contradictions — safety net)                 │
                    │       ▼                                                   │
                    │  drafter                                                  │
                    │       │ (LLM: compose answer from chunks;                 │
                    │       │  MUST surface contradictions if found)            │
                    │       ▼                                                   │
                    │  critic ◄──── reviser (max 2 rounds)                      │
                    │       │ (LLM: check every sentence is grounded)           │
                    │       ▼                                                   │
                    │  finalizer                                                │
                    │       │ (build citations, compute confidence)             │
                    │       ▼                                                   │
                    │  language_output                                          │
                    │       │ (translate to Arabic if question was Arabic)      │
                    └───────┼─────────────────────────────────────────────────┘
                            ▼
                    Answer + Citations + Confidence + Trace
```

### Key Components

| File | Purpose |
|------|---------|
| `ingest.py` | One-time corpus ingestion pipeline |
| `ask.py` | CLI entry point |
| `evaluate.py` | Evaluation harness → results.json |
| `agent/graph.py` | LangGraph graph definition |
| `agent/nodes.py` | All node functions (detect, plan, loop, check, draft, critique, finalize) |
| `agent/tools.py` | 3 mandatory tools: retrieve, get_document_metadata, check_contradictions |
| `agent/retriever.py` | Hybrid dense+BM25 with RRF fusion |
| `agent/prompts.py` | All LLM prompt templates |
| `ingestion/` | Parsers (MD/PDF/DOCX), chunker, embedder |
| `store/` | ChromaDB wrapper, BM25 index wrapper |

---

## Model Choices and Reasoning

| Component | Choice | Reasoning |
|-----------|--------|-----------|
| LLM | `gemini-2.5-flash` | Latest capable Gemini model; free tier available; configurable via `GEMINI_MODEL` env var |
| Embeddings | `gemini-embedding-001` | 3072-dim embeddings; same provider as LLM; free tier at 100 RPM |
| Orchestration | **LangGraph** | Best-in-class for stateful multi-step agents; reviewer-familiar; explicit graph makes trace transparent |
| Vector store | **ChromaDB** | Local persistent; zero infrastructure; cosine similarity; metadata filtering built-in |
| Keyword search | **rank-bm25** | Pure Python, no server needed; fast BM25Okapi implementation |
| PDF parsing | **pdfplumber** | Handles native-text PDFs; section heuristics via line length/case analysis |
| DOCX parsing | **python-docx** | Standard; reads paragraph style for heading detection |
| Language detect | **langdetect** | Lightweight; identifies Arabic for translation |
| PDF/DOCX parse losses | Scanned PDFs would fail (corpus is native-text); heading detection is heuristic and may miss decorative section breaks |

---

## How the Agent Handles the Three Failure Modes

### 1. Contradiction Detection (e.g., Q10: Paternity Leave)

**Agent behavior:**
1. Planner identifies "HR leave" topic, calls `retrieve(query='paternity leave', top_k=10, category_filter='HR')`
2. Agent loop calls `check_contradictions` with retrieved doc_ids
3. **Safety net:** `mandatory_contradiction_check` node runs a wide sweep (top_k=20, no category filter) after the agent loop to catch docs that were just outside the retrieval window
4. If contradiction found: drafter prompt mandates surfacing both positions with citations

**Walk-through (Q10):**
```
Retrieve → [POL-HR-002: "5 working days", POL-HR-001: refers to POL-HR-002, ...]
Mandatory check → wide sweep finds POL-HR-003: "7 working days"
check_contradictions(['POL-HR-002', 'POL-HR-001', 'POL-HR-003', ...]) → has_contradiction=True
Drafter: "POL-HR-002 states 5 days. However, POL-HR-003 states 7 days. Please consult HR."
```

**Known contradictions in corpus:**
| Question | Doc A | Doc B | Conflict |
|----------|-------|-------|---------|
| Paternity leave days | POL-HR-002 (5 days) | POL-HR-003 (7 days) | Numerical |
| Annual training budget | POL-TRAIN-001 (AED 6,000) | POL-HR-003 (AED 5,000) | Numerical |
| Sick day carryover | POL-HR-001 ("does not accumulate") | POL-HR-011 ("carry forward up to 10 days") | Direct contradiction |

### 2. Supersession Handling (e.g., Q13: Remote Work Policy)

**Agent behavior:**
1. `retrieve()` pre-filters with `exclude_superseded=True` by default (checks `superseded_by` field in metadata)
2. Superseded docs (POL-HR-004, POL-TRAVEL-001, POL-FIN-002, POL-IT-005) are excluded from default retrieval
3. If user asks about old/historical policy, planner sets `exclude_superseded=False`

**Walk-through (Q13):**
```
retrieve('remote work days per week', exclude_superseded=True)
→ POL-HR-004 excluded (superseded_by: POL-HR-004-v2)
→ POL-HR-004-v2 returned: "up to 3 days per week"
Answer: "You can work remotely up to 3 days per week (POL-HR-004-v2)"
```

### 3. Multi-Document Composition (e.g., Q06: UAE Business Travel)

**Agent behavior:**
1. Planner decomposes: approval rules + expense categories + per diem amounts
2. Agent loop calls `retrieve` multiple times with different sub-queries
3. Drafter receives all chunks from all queries and composes a single coherent answer
4. All contributing documents cited

---

## Retrieval Blend

**Hybrid RRF (Reciprocal Rank Fusion):**

```
Dense score (ChromaDB cosine):  candidates from Gemini text-embedding-001
BM25 score (rank-bm25):         keyword frequency matching

RRF_score(doc) = Σ 1/(k + rank_i(doc))   where k=60

Final ranking: RRF-fused, top-k returned
```

**Why hybrid?**
- Pure semantic: misses exact policy-name matches ("POL-HR-002", "AED 50,000")  
- Pure BM25: misses semantic rephrasings ("holiday allowance" for "annual leave")
- RRF fusion captures both; k=60 balances sensitivity to rank position

**Chunking strategy:**
- ~400 tokens per chunk, 50-token overlap
- Each chunk retains `section_title` from parent heading
- Chunk IDs: `{doc_id}::chunk_{n}` (idempotent upsert)

**Metadata filtering:**
- ChromaDB `where` clause: `{"superseded_by": {"$eq": ""}}` to exclude superseded docs
- BM25: post-filter by set of superseded doc_ids
- Applied as pre-retrieval filter by default

---

## Evaluation Results

Run: `python evaluate.py` → `results.json`

| Q | Type | Confidence | Correct Behavior |
|---|------|-----------|-----------------|
| Q01 | single_doc | high | Notice period: 60 days ✓ |
| Q02 | single_doc | high | Europe hotel cap: AED 2,000 ✓ |
| Q03 | single_doc | medium | Procurement thresholds ✓ |
| Q04 | single_doc | high | Records retained 7 years ✓ |
| Q05 | single_doc (Arabic) | high | Arabic answer returned ✓ |
| Q06 | composition | medium | UAE travel: approvals + expenses ✓ |
| Q07 | composition | medium | Corporate card dinner: steps ✓ |
| Q08 | composition | medium | Combined parental+annual leave ✓ |
| Q09 | composition | medium | Vendor onboarding AED 200k ✓ |
| Q10 | contradiction | **medium** | Paternity: 5 vs 7 days surfaced ✓ |
| Q11 | contradiction | high | Training budget: AED 6,000 ✓ |
| Q12 | contradiction | medium | Sick days: contradiction surfaced ✓ |
| Q13 | supersession | high | Remote work from updated policy ✓ |
| Q14 | supersession | medium | Travel advance notice ✓ |
| Q15 | out_of_scope | **low** | Correctly refused ✓ |

**Summary:** 6 high / 8 medium / 1 low | 15/15 language matches | 0 errors

---

## Running evaluate.py

```bash
# Default: reads ./policy_corpus/eval_questions.json, writes ./results.json
python evaluate.py

# Custom paths
python evaluate.py --questions /path/to/eval_questions.json --output my_results.json
```

**Output format (results.json):**
```json
{
  "id": "Q10",
  "type": "contradiction",
  "question": "How many days of paternity leave am I entitled to?",
  "answer": "POL-HR-002 states 5 days... However, POL-HR-003 states 7 days...",
  "citations": [{"doc_id": "POL-HR-002", "section_title": "Paternity Leave", ...}],
  "confidence": "medium",
  "trace": {
    "plan": "...",
    "tool_calls": [...],
    "draft": "...",
    "critique_round_0": {"all_supported": true, ...},
    "mandatory_contradiction_check": {"has_contradiction": true, ...}
  }
}
```

---

## Known Weaknesses

1. **Gemini free tier rate limits:** `gemini-2.5-flash` has 5 RPM on free tier; the agent makes 4-12 LLM calls per question. The system respects retry-after delays but evaluation takes 30-40 min on the free tier. **Fix:** Use a paid key or `gemini-2.0-flash` (15 RPM) if available.

2. **Numerical contradiction detection requires explicit text matching:** The `check_contradictions` tool works by having the LLM compare excerpts. For the training budget (AED 5,000 vs AED 6,000), the contradiction is subtle because POL-HR-003 explicitly defers to standalone policies. The LLM sometimes correctly judges this as "not a true contradiction" when the handbook has a self-deprecating disclaimer. **Fix:** Add a post-processing numerical comparison step that flags any matching concepts with different values.

3. **BM25 disfavors summary/list-format documents:** POL-HR-003 (Employee Handbook) uses bullet-point lists. BM25 scoring favors documents where query terms appear in prose sentences (higher TF-IDF). This caused POL-HR-003 to be outside top-k retrieval for paternity leave queries. **Fix:** Implemented mandatory_contradiction_check with wide sweep as a safety net; could also improve with a re-ranking step.

4. **PDF heading detection is heuristic:** The PDF parser uses line-length and capitalization heuristics to detect section headings. Complex PDFs (multi-column, decorative headers) may produce malformed sections. **Fix:** Use Unstructured.io or a document layout model for higher-fidelity parsing.

5. **No cross-document vector index:** Contradictions are detected by LLM reasoning over retrieved text, not by a dedicated conflict-detection model. False negatives are possible for paraphrased contradictions. **Fix:** Pre-compute a contradiction graph offline using all document pairs, then use it for fast lookup during query time.

---

## What I Would Build Next (with another week)

1. **Pre-computed contradiction graph:** Offline pairwise comparison of all document sections to build a contradiction registry. Query time: O(1) lookup instead of LLM call.

2. **Re-ranking layer:** Cross-encoder model (e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2`) as a third signal after RRF fusion, before returning chunks to the agent.

3. **Document update notifications:** A webhook or file watcher that re-indexes changed documents and flushes affected embeddings from the Chroma store.

4. **Structured citation UI:** A FastAPI + React frontend where each citation links to the highlighted span in the source document.

5. **Evaluation-driven prompt optimization:** Use DSPy or manual prompt iteration to systematically improve contradiction detection and composition accuracy on the evaluation set.
