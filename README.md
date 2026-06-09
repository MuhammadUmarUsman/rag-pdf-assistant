# RAG PDF Assistant

A learning project that compares **four different RAG (Retrieval-Augmented Generation) strategies** on the same PDF documents. Upload a PDF, ask questions, and see how each approach retrieves context and generates answers — side-by-side with timing metrics.

Built with **FastAPI**, **React**, **Qdrant** (Docker), and **SentenceTransformers**.

---

## What this project does

1. You upload a PDF.
2. The backend indexes it using the selected **strategy** (chunking, embedding, retrieval differ per strategy).
3. You ask a question; the strategy retrieves relevant text and sends it to an LLM.
4. The frontend shows the answer, sources, citations (hybrid), and response times.

Use **Compare all** in the UI to run the same question through every strategy in parallel and benchmark them.

---

## Project structure

```
RAG/
├── backend/
│   ├── app.py                 # FastAPI entry point — routes dispatch by ?strategy=
│   ├── config.py              # LLM + Qdrant settings, paths
│   ├── requirements.txt
│   ├── .env.example
│   └── strategies/            # One module per RAG approach
│       ├── __init__.py        # Strategy registry
│       ├── shared.py          # PDF helpers, LLM client
│       ├── custom.py
│       ├── langchain.py
│       ├── page_index.py
│       └── hybrid.py
│
└── frontend/
    ├── src/
    │   ├── App.jsx            # UI — strategy picker, chat, benchmarks
    │   ├── strategies.js      # Strategy list (mirrors backend IDs)
    │   └── apiClient.js       # API calls with strategy param
    └── vite.config.js         # Proxies /api → localhost:8000
```

**Runtime data** (gitignored) lives in `backend/data/{strategy}/`:
- `uploads/` — saved PDF files
- `corpus.json` — BM25 keyword index (hybrid only)

**Vector data** lives in **Qdrant Docker** — one collection per strategy (`rag_custom`, `rag_langchain`, etc.).

---

## Architecture overview

All strategies share the same high-level RAG loop:

```
PDF → extract text → index (chunk/embed/store) → retrieve on question → LLM answer
```

They differ in **how** text is split, **how** retrieval works, and **which libraries** orchestrate the pipeline.

```
┌─────────────┐     ┌──────────────────┐     ┌─────────────┐
│   Frontend  │────▶│  FastAPI (app.py) │────▶│  Strategy   │
│  React/Vite │     │  ?strategy=custom │     │  module     │
└─────────────┘     └──────────────────┘     └──────┬──────┘
                                                    │
                    ┌───────────────────────────────┼───────────────────────────────┐
                    ▼                               ▼                               ▼
              Qdrant (Docker)                  Local uploads                   LLM (Groq/OpenAI)
              rag_{strategy}                   backend/data/                   via API
```

---

## Strategy 1: Custom (`custom`)

**File:** `backend/strategies/custom.py`

Hand-rolled pipeline — no LangChain. Every step is a plain Python function.

```
PDF
 └─▶ extract full text (pypdf)
 └─▶ split into 800-char overlapping chunks
 └─▶ embed with SentenceTransformers (all-MiniLM-L6-v2)
 └─▶ store vectors in Qdrant (collection: rag_custom)
     
Question
 └─▶ embed question
 └─▶ vector search (top 4 chunks)
 └─▶ join chunks as context
 └─▶ LLM generates answer
```

| Component | Library |
|-----------|---------|
| PDF | pypdf |
| Chunking | Custom character splitter |
| Embeddings | SentenceTransformers |
| Vector store | Qdrant client (direct) |
| LLM | OpenAI-compatible API |

**Best for learning:** see each RAG step explicitly without framework abstraction.

---

## Strategy 2: LangChain (`langchain`)

**File:** `backend/strategies/langchain.py`

Same workflow, but every step uses LangChain abstractions.

```
PDF
 └─▶ PyPDFLoader
 └─▶ RecursiveCharacterTextSplitter (800 / 150 overlap)
 └─▶ HuggingFaceEmbeddings → QdrantVectorStore.add_documents()
     (collection: rag_langchain)

Question
 └─▶ create_retrieval_chain()
       retriever → stuff docs into prompt → ChatOpenAI
 └─▶ answer + source documents returned by chain
```

| Component | Library |
|-----------|---------|
| PDF | LangChain PyPDFLoader |
| Chunking | RecursiveCharacterTextSplitter |
| Embeddings | HuggingFaceEmbeddings |
| Vector store | QdrantVectorStore |
| Retrieval + LLM | create_retrieval_chain + create_stuff_documents_chain |

**Best for learning:** how LangChain composes loaders, splitters, retrievers, and chains.

---

## Strategy 3: Page Index (`page_index`)

**File:** `backend/strategies/page_index.py`

No text chunking — **one vector per PDF page**.

```
PDF
 └─▶ extract each page separately (pypdf)
 └─▶ embed whole page text
 └─▶ store one point per page in Qdrant (collection: rag_page_index)

Question
 └─▶ vector search (top 3 pages)
 └─▶ context labeled [Page 1], [Page 2], ...
 └─▶ LLM generates answer
```

| Component | Library |
|-----------|---------|
| PDF | pypdf (page-by-page) |
| Index unit | 1 page = 1 vector |
| Embeddings | SentenceTransformers |
| Retrieval | Vector search only |

**Trade-off:** preserves page boundaries (simple, fast indexing) but may miss fine-grained detail within long pages.

---

## Strategy 4: Hybrid (`hybrid`)

**File:** `backend/strategies/hybrid.py`

Most advanced pipeline — combines page structure, chunk-level embeddings, keyword + vector search, reranking, and citations.

```
PDF
 └─▶ extract pages (pypdf)
 └─▶ split each page into 400-char chunks
 └─▶ embed chunks → Qdrant (collection: rag_hybrid)
 └─▶ save chunk texts → corpus.json (for BM25)

Question
 └─▶ vector search (top 20)  ─┐
 └─▶ BM25 search (top 20)    ─┼─▶ Reciprocal Rank Fusion (RRF)
                               └─▶ cross-encoder rerank → top 4
 └─▶ context with numbered citations [1], [2], ...
 └─▶ LLM answer with inline citations
```

| Component | Library |
|-----------|---------|
| Page → chunks | Custom splitter (inside pages) |
| Vector search | SentenceTransformers + Qdrant |
| Keyword search | rank-bm25 (local corpus.json) |
| Fusion | Reciprocal Rank Fusion |
| Reranking | CrossEncoder (ms-marco-MiniLM-L-6-v2) |
| Citations | Numbered context + LLM prompt |

**Best for:** production-like retrieval where keyword + semantic search complement each other.

---

## Quick comparison

| Strategy | Index unit | Retrieval | Reranking | Citations |
|----------|-----------|-----------|-----------|-----------|
| Custom | 800-char chunks | Vector only | No | No |
| LangChain | LangChain chunks | Retriever chain | No | No |
| Page Index | Whole page | Vector only | No | No |
| Hybrid | Page → 400-char chunks | BM25 + Vector + RRF | Cross-encoder | Yes |

---

## Prerequisites

- Python 3.11+
- Node.js 18+
- Docker (for Qdrant)
- API key for an OpenAI-compatible LLM (defaults to [Groq](https://groq.com))

---

## Setup

### 1. Start Qdrant (Docker)

```bash
docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant
```

Dashboard: http://localhost:6333/dashboard

Collections are created automatically on first upload (`rag_custom`, `rag_langchain`, `rag_page_index`, `rag_hybrid`).

### 2. Backend

```bash
cd backend
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env   # then edit .env with your API key
uvicorn app:app --reload --port 8000
```

### 3. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173

---

## Environment variables

Create `backend/.env` from `.env.example`:

```env
OPENAI_API_KEY=your-groq-or-openai-key
OPENAI_BASE_URL=https://api.groq.com/openai/v1
LLM_MODEL=llama-3.1-8b-instant

QDRANT_HOST=localhost
QDRANT_PORT=6333
```

Works with any OpenAI-compatible endpoint — change `OPENAI_BASE_URL` and `LLM_MODEL` for OpenAI, Groq, etc.

---

## API

| Method | Endpoint | Params |
|--------|----------|--------|
| GET | `/` | — |
| GET | `/strategies` | — |
| POST | `/upload` | `strategy`, `file` (PDF) |
| POST | `/chat` | `strategy`, `question` |

Example:

```bash
curl -X POST "http://localhost:8000/upload?strategy=custom" -F "file=@document.pdf"
curl -X POST "http://localhost:8000/chat?strategy=custom&question=What is this document about?"
```

---

## Adding a new strategy

1. Create `backend/strategies/my_strategy.py` with:
   - `ID`, `LABEL`, `DESCRIPTION`
   - `upload(path, filename) -> dict`
   - `chat(question) -> dict`
2. Register it in `backend/strategies/__init__.py`
3. Add an entry to `frontend/src/strategies.js`

Each strategy gets its own Qdrant collection (`rag_{id}`) and upload folder automatically via `config.py`.

---

## License

MIT — use freely for learning and experimentation.
