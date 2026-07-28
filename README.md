# Production RAG Application

A Retrieval-Augmented Generation API built with **FastAPI**, **FAISS**, and **Gemini** (both for
embeddings and generation).

## Architecture

```
app/
├── main.py                  # FastAPI app, lifespan startup, router mounting
├── config/
│   ├── settings.py           # Typed settings (env-driven, via pydantic-settings)
│   └── logging.py            # Centralized logging configuration
├── utils/
│   ├── exceptions.py         # Domain exceptions + FastAPI exception handlers
│   └── batching.py           # Generic helpers (e.g. list chunking)
├── ingestion/
│   ├── document_loader.py    # PDF / DOCX / TXT / MD -> plain text
│   ├── text_splitter.py      # Recursive character chunking with overlap
│   └── pipeline.py           # Orchestrates load -> split -> embed -> store
├── retrieval/
│   ├── embedding_service.py  # Gemini embedding API wrapper
│   ├── vector_store.py       # FAISS index + docstore, with persistence
│   └── retriever.py          # Embeds query, over-fetches, delegates to reranker
├── reranker/
│   ├── base.py                # BaseReranker interface
│   └── identity_reranker.py   # Default no-op reranker (swap in a real one here)
├── llm/
│   └── llm_service.py        # Gemini generation API wrapper (streaming)
├── prompts/
│   └── templates.py          # System instruction + prompt assembly
├── evaluation/
│   ├── schemas.py             # EvalCase / EvalResult data structures
│   └── evaluator.py           # Retrieval quality harness (recall@k, MRR)
└── api/
    ├── schemas/               # Pydantic request/response models
    └── v1/
        ├── router.py           # Aggregates endpoint routers
        └── endpoints/
            ├── health.py       # GET  /api/v1/health
            ├── ingest.py       # POST /api/v1/ingest
            └── query.py        # POST /api/v1/query  (streams via SSE)
```

**Flow:** `ingestion.pipeline` parses a document, splits it into overlapping chunks, embeds each
chunk with Gemini, and stores the vectors in a FAISS index (persisted to `data/faiss_index/`).
`retrieval.retriever` embeds the incoming question, over-fetches candidates from the vector store,
and hands them to a `reranker` before returning the final context. `llm.llm_service` then streams a
grounded answer from Gemini back to the client over Server-Sent Events, alongside the source chunks
used. `evaluation` provides a small harness for checking retrieval quality against a labeled set of
questions.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+.

```bash
# Install dependencies
uv sync

# Configure environment
cp .env.example .env
# then edit .env and set GEMINI_API_KEY

# Run the dev server
uv run uvicorn app.main:app --reload
```

The API docs are available at `http://localhost:8000/docs` once running.

## Usage

**Ingest a document:**

```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -F "file=@/path/to/document.pdf"
```

**Ask a question (streamed):**

```bash
curl -N -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is this document about?"}'
```

## Testing

```bash
uv run pytest
```

## Notes on scale

The default vector store uses `faiss.IndexFlatIP` (exact search), suited for small/medium
collections (roughly up to a few million vectors depending on memory). For larger corpora, swap
`FAISSVectorStore` in `app/retrieval/vector_store.py` to an IVF/PQ index type — the rest of the
pipeline is unaffected since it only depends on the `add`/`search` interface.

## Extending

- **Reranking:** implement `app.reranker.base.BaseReranker` and pass it to
  `Retriever(reranker=...)` in `app/retrieval/retriever.py` (e.g. a cross-encoder or a hosted
  reranking API) instead of the default `IdentityReranker`.
- **Evaluation:** build a list of `app.evaluation.schemas.EvalCase` and run
  `app.evaluation.evaluator.evaluate_retrieval` to get `recall_at_k` / `mean_reciprocal_rank`
  against your retriever.
