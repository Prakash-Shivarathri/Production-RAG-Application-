# Production RAG Application

A production-style Retrieval-Augmented Generation (RAG) service built with **FastAPI**, **FAISS**,
and **Google Gemini** (for both embeddings and generation). It ingests documents (PDF/DOCX/TXT/MD),
answers questions grounded in those documents with inline citations streamed over SSE, and includes
a batch evaluation pipeline (RAGAS + DeepEval) to measure retrieval and answer quality.

## Table of contents

- [Features](#features)
- [Architecture](#architecture)
- [Prerequisites](#prerequisites)
- [Setup](#setup)
- [Configuration](#configuration)
- [Running the app](#running-the-app)
- [API reference](#api-reference)
  - [Health](#health)
  - [Ingest a document](#ingest-a-document)
  - [Ask a question](#ask-a-question-streamed)
  - [Batch evaluation](#batch-evaluation)
- [Reranking](#reranking)
- [Evaluation (RAGAS + DeepEval)](#evaluation-ragas--deepeval)
- [Docker](#docker)
- [CI/CD](#cicd)
- [Testing](#testing)
- [Scaling notes](#scaling-notes)
- [Extending](#extending)

## Features

- **Document ingestion** for PDF, DOCX, TXT, and Markdown, with structure-aware chunking that
  preserves section headings (DOCX/Markdown) or page numbers (PDF) so a chunk never loses the
  context that gave it meaning.
- **Vector retrieval** via FAISS (`IndexFlatIP`, cosine similarity), with an optional local
  cross-encoder reranker (`BAAI/bge-reranker-base`) to improve result ordering.
- **Grounded, cited answers** — every context chunk is numbered in the prompt, and the model is
  instructed to cite `[n]` inline; the API returns the source list alongside the streamed answer.
- **Streaming responses** over Server-Sent Events (SSE), so the client sees tokens as they're
  generated instead of waiting for the full answer.
- **Batch evaluation API** that runs a labeled Q&A dataset through the live pipeline and scores it
  with 7 metrics across two frameworks (RAGAS + DeepEval), with built-in rate limiting to respect
  Gemini API quotas, and results delivered as downloadable CSV.
- **Dockerized**, with a GitHub Actions CI pipeline (lint, test, Docker build) out of the box.

## Architecture

```
app/
├── main.py                  # FastAPI app, lifespan startup, router mounting
├── config/
│   ├── settings.py           # Typed settings (env-driven, via pydantic-settings)
│   └── logging.py            # Centralized logging configuration
├── utils/
│   ├── exceptions.py         # Domain exceptions + FastAPI exception handlers
│   ├── batching.py           # Generic helpers (e.g. list chunking)
│   └── rate_limiter.py       # Async sliding-window rate limiter
├── ingestion/
│   ├── document_loader.py    # PDF / DOCX / TXT / MD -> structured sections (heading/page aware)
│   ├── text_splitter.py      # Recursive character chunking with overlap
│   └── pipeline.py           # Orchestrates load -> chunk -> tag -> embed -> store
├── retrieval/
│   ├── embedding_service.py  # Gemini embedding API wrapper
│   ├── vector_store.py       # FAISS index + docstore, with persistence
│   └── retriever.py          # Embeds query, over-fetches, delegates to reranker
├── reranker/
│   ├── base.py                # BaseReranker interface
│   ├── identity_reranker.py   # Default no-op reranker (pass-through)
│   └── bge_reranker.py        # BAAI/bge-reranker-base cross-encoder (optional dependency)
├── llm/
│   └── llm_service.py        # Gemini generation API wrapper (streaming)
├── prompts/
│   └── templates.py          # System instruction + citation-aware prompt assembly
├── evaluation/
│   ├── schemas.py             # EvalCase / EvalRowResult / EvalRun data structures
│   ├── datasets.py            # Loads the labeled Q&A dataset from .xlsx
│   ├── judge_llm.py           # Gemini-backed judge models for RAGAS / DeepEval
│   ├── ragas_evaluator.py     # Faithfulness, Context Precision/Recall, Answer Correctness
│   ├── deepeval_evaluator.py  # Hallucination, Answer Relevancy, Bias
│   ├── rate_limit.py          # Shared rate limiter for all evaluation-time Gemini calls
│   ├── jobs.py                # In-memory registry of background evaluation runs
│   └── runner.py              # Orchestrates a full evaluation run, writes CSV incrementally
└── api/
    ├── schemas/               # Pydantic request/response models
    └── v1/
        ├── router.py           # Aggregates endpoint routers
        └── endpoints/
            ├── health.py       # GET  /api/v1/health
            ├── ingest.py       # POST /api/v1/ingest
            ├── query.py        # POST /api/v1/query     (streams via SSE)
            └── evaluate.py     # POST /api/v1/evaluate, GET status/download

data/
├── uploads/                  # (gitignored) raw uploaded files, if ever persisted
├── faiss_index/              # (gitignored) persisted FAISS index + docstore
└── evaluation/                # (gitignored) CSV output from evaluation runs
```

**Request flow:**

1. **Ingest** (`POST /api/v1/ingest`) — `ingestion.document_loader` parses the file into structured
   sections (headings/pages where detectable), `ingestion.text_splitter` chunks each section,
   `ingestion.pipeline` tags every chunk with a breadcrumb (`Document: X | Section: Y | Page: Z`)
   before embedding, then stores the vectors + text in the FAISS-backed `vector_store`.
2. **Query** (`POST /api/v1/query`) — `retrieval.retriever` embeds the question, searches FAISS,
   optionally reranks candidates, then `llm.llm_service` streams a Gemini-generated answer with
   inline `[n]` citations tied to the numbered source list, all sent to the client over SSE.
3. **Evaluate** (`POST /api/v1/evaluate`) — for each row in the labeled dataset, runs the exact same
   retrieval + generation pipeline, then scores the result with RAGAS and DeepEval metrics,
   writing one CSV row per question as it completes.

## Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) — dependency and virtualenv manager
- A [Gemini API key](https://aistudio.google.com/apikey)
- (Optional) Docker, if you want to run it containerized

## Setup

```bash
git clone https://github.com/Prakash-Shivarathri/Production-RAG-Application-.git
cd Production-RAG-Application-

# Install base dependencies
uv sync

# Configure environment
cp .env.example .env
# then edit .env and set GEMINI_API_KEY to your real key
```

Optional dependency groups (kept separate from the base install since they pull in heavy
packages — `torch`, `ragas`, `deepeval` — not needed just to serve traffic):

```bash
# Enables ENABLE_RERANKER=true (local cross-encoder reranking)
uv sync --extra reranker

# Enables POST /api/v1/evaluate (RAGAS + DeepEval)
uv sync --extra evaluation

# Both
uv sync --extra reranker --extra evaluation
```

## Configuration

All configuration is via environment variables (loaded from `.env` in development). See
`.env.example` for the full list with defaults. Key settings:

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | *(required)* | Your Gemini API key |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Model used for embeddings |
| `LLM_MODEL` | `gemini-3.6-flash` | Model used for answer generation and as the evaluation judge |
| `EMBEDDING_DIMENSION` | `3072` | Must match the embedding model's output size |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Text splitter parameters |
| `TOP_K` | `4` | Number of chunks retrieved per query |
| `ENABLE_RERANKER` | `false` | Turns on the BGE cross-encoder reranker (requires `--extra reranker`) |
| `RERANK_CANDIDATE_MULTIPLIER` | `4` | Over-fetch factor before reranking down to `TOP_K` |
| `UPLOAD_DIR` / `FAISS_INDEX_DIR` | `data/uploads` / `data/faiss_index` | Storage paths |
| `EVAL_DATASET_PATH` | `Q&A.xlsx` | Labeled dataset for `POST /api/v1/evaluate` |
| `EVAL_RESULTS_DIR` | `data/evaluation` | Where evaluation CSVs are written |
| `EVAL_REQUESTS_PER_MINUTE` | `5` | Shared cap on **all** Gemini calls during an evaluation run |
| `LOG_LEVEL` | `INFO` | Root logger level |

> **Gemini quotas:** free-tier keys often have both a per-minute *and* a per-day request cap (check
> yours at [ai.dev/rate-limit](https://ai.dev/rate-limit)). `EVAL_REQUESTS_PER_MINUTE` only protects
> against the per-minute limit — a full evaluation run can still exhaust a small daily quota, since
> each question costs roughly 10-13 Gemini calls once every RAGAS/DeepEval metric's internal
> sub-calls are counted. Use the `limit` query param (see below) to cap how many rows you evaluate
> in one run if your daily quota is small.

## Running the app

```bash
uv run uvicorn app.main:app --reload
```

Interactive API docs (Swagger UI): **http://localhost:8000/docs**

## API reference

### Health

```bash
curl http://localhost:8000/api/v1/health
```
```json
{"status": "ok", "vectors_indexed": 42}
```

### Ingest a document

```bash
curl -X POST http://localhost:8000/api/v1/ingest \
  -F "file=@/path/to/document.pdf"
```
```json
{"filename": "document.pdf", "chunks_added": 12, "total_vectors": 12}
```
Supported types: `.pdf`, `.docx`, `.txt`, `.md`. There's no bulk endpoint — loop over files
client-side and call this once per file. The index is persisted to `FAISS_INDEX_DIR` after every
ingest, so it survives restarts.

### Ask a question (streamed)

```bash
curl -N -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is this document about?"}'
```

Response is a stream of Server-Sent Events:

```
event: sources
data: {"sources": [{"text": "...", "source": "document.pdf", "heading": "Overview", "page": 1, "score": 0.83}]}

event: token
data: {"text": "This document"}

event: token
data: {"text": " describes..."}

event: done
data: {}
```

An `error` event (instead of `done`) is sent if retrieval or generation fails mid-stream — by that
point the HTTP status is already committed, so errors can't become a normal error response.

### Batch evaluation

Requires `uv sync --extra evaluation` and a labeled dataset at `EVAL_DATASET_PATH` (an `.xlsx` file
with columns: `ID`, `Question`, `Question Type`, `Difficulty`, `Expected Answer / Evaluation
Criteria`, `Primary Document`).

**Start a run** (optionally capped to the first N rows — useful with a small daily quota):

```bash
curl -X POST "http://localhost:8000/api/v1/evaluate?limit=5"
```
```json
{"run_id": "29c1f242fd29", "status": "queued", "total_cases": 0}
```

**Check progress:**

```bash
curl http://localhost:8000/api/v1/evaluate/29c1f242fd29
```
```json
{"run_id": "29c1f242fd29", "status": "running", "total_cases": 5, "completed_cases": 2, "error": null}
```

**Download results as CSV** (works even mid-run — rows are flushed as they complete):

```bash
curl http://localhost:8000/api/v1/evaluate/29c1f242fd29/download -o results.csv
```

CSV columns: `id, question, question_type, difficulty, primary_document, expected_answer,
generated_answer, retrieved_sources`, then the 7 metric scores below, then an `error` column for
any row that failed outright (e.g. a quota 429 on the generation call itself).

Runs execute as a background task since a full pass can take minutes — a synchronous HTTP request
would likely time out.

## Reranking

Reranking is implemented but **off by default** (`ENABLE_RERANKER=false`). When enabled:

1. `retriever.retrieve()` over-fetches `TOP_K * RERANK_CANDIDATE_MULTIPLIER` candidates from FAISS.
2. `BGEReranker` (a local `BAAI/bge-reranker-base` cross-encoder, via `sentence-transformers`)
   scores each `(query, chunk)` pair and returns the top `TOP_K`.
3. The model (~280MB) downloads and loads lazily on first use — nothing loads at startup unless
   the flag is on.

To swap in a different reranker (a hosted API, a different cross-encoder), implement
`app.reranker.base.BaseReranker` and pass an instance to `Retriever(reranker=...)` in
`app/retrieval/retriever.py`.

## Evaluation (RAGAS + DeepEval)

Two frameworks, seven metrics, all scored against the **live** retriever + generator (not mocked):

| Framework | Metric | Needs ground truth? | What it measures |
|---|---|---|---|
| RAGAS | Faithfulness | No | Is the answer grounded in the retrieved context? |
| RAGAS | Context Precision | Yes | Are the retrieved chunks actually relevant? |
| RAGAS | Context Recall | Yes | Does retrieved context cover what the reference answer needs? |
| RAGAS | Answer Correctness | Yes | Factual + semantic similarity to the reference answer |
| DeepEval | Hallucination | No | Does the answer contradict the provided context? |
| DeepEval | Answer Relevancy | No | Does the answer actually address the question? |
| DeepEval | Bias | No | Does the answer contain biased language? |

**Design notes:**

- Both frameworks use Gemini as the judge LLM (via `langchain-google-genai` for RAGAS,
  a small `DeepEvalBaseLLM` adapter for DeepEval) — no OpenAI key needed.
- **Rate limiting is unified**, not per-framework: Gemini's `generate_content` quota is tracked
  per-project-per-model regardless of how many rate-limiter *objects* your code has. Every Gemini
  call made during a run — your own pipeline, RAGAS's judge calls, DeepEval's judge calls — shares
  one limiter (`app.evaluation.rate_limit.eval_rate_limiter`), set via `EVAL_REQUESTS_PER_MINUTE`.
- A metric that errors (bad judge response, transient failure) scores `None` for that row rather
  than failing the whole run; a row that fails before generation even starts (e.g. a 429) is
  recorded with the failure in the `error` column, and the run continues to the next row.
- `ragas==0.3.9` is pinned deliberately — newer versions have a broken top-level import
  ([ragas#2745](https://github.com/vibrantlabsai/ragas/issues/2745)); a compatibility shim
  (`app/evaluation/_ragas_compat.py`) patches around it either way.

## Docker

```bash
docker build -t production-rag-application .
docker run -p 8000:8000 --env-file .env production-rag-application
```

Mount `data/` as a volume in production so the FAISS index and uploads persist across container
restarts:

```bash
docker run -p 8000:8000 --env-file .env -v "$(pwd)/data:/app/data" production-rag-application
```

## CI/CD

`.github/workflows/ci.yml` runs on every push and pull request to `main`:

1. **`lint-and-test`** — `ruff check` + `pytest` (using a dummy API key, no real secrets needed)
2. **`docker-build`** — builds the Docker image (gated on the first job passing), confirming the
   app containerizes cleanly

There's no CD (deployment) step yet — that needs a hosting target (Render, Fly.io, a cloud
provider) to be chosen first.

## Testing

```bash
uv run pytest
```

## Scaling notes

The default vector store uses `faiss.IndexFlatIP` (exact search), suited for small/medium
collections (roughly up to a few million vectors depending on memory). For larger corpora, swap
`FAISSVectorStore` in `app/retrieval/vector_store.py` to an IVF/PQ index type — the rest of the
pipeline is unaffected since it only depends on the `add`/`search` interface.

The in-memory job registry for evaluation runs (`app/evaluation/jobs.py`) is single-process —
fine for one worker, but a multi-worker deployment would need it backed by a shared store
(e.g. Redis) instead.

## Extending

- **Reranking:** see [Reranking](#reranking) above.
- **Evaluation:** add new metrics by following the pattern in `ragas_evaluator.py` /
  `deepeval_evaluator.py` — each exposes an `async def evaluate_*(...) -> dict[str, float | None]`
  that the runner merges into its CSV row.
- **New file types:** add a loader function to `app/ingestion/document_loader.py` and register it
  in `EXTENSION_LOADERS`.
