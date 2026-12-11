# Enterprise Document Intelligence Engine

Upload your documents (PDF, DOCX, TXT, MD, CSV, JSON, LOG), ask questions in **English or Hinglish** (even with typos or partial prompts), and get streaming answers anchored to exact source chunks with a live **Verified Source Inspector**. If the answer isn't in your vault, the engine declines instead of hallucinating.

**Runs on free tiers only:** Groq API for LLM generation, plus local CPU open-source models for embeddings and cross-encoder reranking. No billing required.

## What's New in This Version

- **Hybrid Retrieval + RRF Fusion:** Combines dense semantic search (`all-MiniLM-L6-v2` in ChromaDB) with lexical keyword search (`rank-bm25`) using **Reciprocal Rank Fusion (RRF)** so exact IDs, roll numbers, dates, and semantic concepts are all retrieved.
- **Cross-Encoder Reranking:** Reranks fused candidates locally using `cross-encoder/ms-marco-MiniLM-L-6-v2` with sigmoid-normalized relevance scoring and a configurable `min_relevance` gate.
- **Hinglish, Typo & Filename-Aware Query Engine:** Rewrites conversational/Hinglish/typo queries with multi-turn chat history, fuzzy-matches document filenames (`_doc_overview`), and supports DOCX header/section extraction.
- **Interactive 3D RAG UI (Zero External CDNs):**
  - **3-Layer Hybrid RAG Tensor Engine** (`BM25 + Dense -> RRF -> Cross-Encoder`) with drag-to-rotate 3D chunk arcs.
  - **3D Isometric Rerank Score Matrix** in the Knowledge Vault showing live chunk scores and the `min_relevance` threshold plane.
  - **Frameless Light-First Editorial Interface** over a full-screen ambient video background (`bg-ai.mp4`), 3 theme modes (`Mist`, `Amber`, `Obsidian`), clickable `[S1]`/`[S2]` **Source Inspector Drawer**, live latency/confidence telemetry, and `Ctrl+K` / `/` / `Esc` shortcuts.

## Architecture

```
Browser (Frameless 3D SPA + Source Inspector Drawer, zero external CDNs)
   │  drag & drop upload · SSE streaming Q&A · 3D RAG visualizations
   ▼
FastAPI ── SecurityHeaders (strict CSP) ── CORS ── SlowAPI rate limiter
   │
   ├─ POST /api/documents    → magic-byte check → sanitize name → parse (PDF/DOCX/text)
   │                           → chunk → embed (all-MiniLM-L6-v2) → ChromaDB
   ├─ POST /api/chat/stream  → prompt-injection filter → Hinglish/context query rewrite
   │                           → Hybrid Search (Vector + BM25 via RRF)
   │                           → Cross-Encoder Rerank → relevance gate / _doc_overview
   │                           → Groq LLM (strict grounded prompt) → SSE cited answer
   ├─ GET  /api/documents    → per-tenant vault listing
   └─ DELETE /api/documents/{id}
```

| Layer | Choice |
|---|---|
| LLM | Groq (`openai/gpt-oss-20b` / configurable) via `langchain-groq` |
| Embeddings | `all-MiniLM-L6-v2` (local CPU) via `langchain-huggingface` |
| Lexical Search | `rank-bm25` (BM25Okapi) fused via Reciprocal Rank Fusion (RRF) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` (local CPU) |
| Vector Store | ChromaDB, persistent in `data/vault/` |
| Backend | FastAPI + SlowAPI |
| Frontend | Single-file HTML/CSS/JS + Canvas 3D + `bg-ai.mp4` |

### Hallucination Control (Defence in Depth)
1. **Relevance & Rerank Gate:** Cross-encoder probability scores filter weak matches (`min_relevance`), with filename-aware overview fallback when documents exist.
2. **Strict Grounded System Prompt:** Answers only from `[S1]`, `[S2]` context chunks, or outputs a `NOT_FOUND` sentinel converted to a safe decline.
3. **Mandatory Inline Citations:** Claims link directly to verifiable source chunks inspectable in the slide-over Source Inspector Drawer.
4. **Temperature 0:** Deterministic, non-speculative generation.

### Security
- **Upload Hardening:** Extension allow-list (`.pdf`, `.docx`, `.txt`, `.md`, `.csv`, `.json`, `.log`), magic-byte verification, DOCX zip-bomb guard (`200 MB`), UTF-8 validation, `15 MB` size cap, and UUID filenames deleted after indexing.
- **Rate Limiting & Injection Guard:** SlowAPI rate limits (`15/min` chat, `6/min` uploads), prompt-injection screening on both queries and retrieved document chunks.
- **Strict Headers & Tenant Isolation:** HMAC-signed `HttpOnly`, `SameSite=Strict` session cookies isolate each user's vault; strict `Content-Security-Policy` (`script-src 'self' 'unsafe-inline'`), `X-Frame-Options`, `no-store` on API responses, and HTML-escaped rendering.

## Setup

```bash
git clone https://github.com/swaraj963/enterprise-document-intelligence-engine.git
cd enterprise-document-intelligence-engine
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your free GROQ_API_KEY and SESSION_SECRET
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. The first launch downloads the local embedding and cross-encoder models once.
