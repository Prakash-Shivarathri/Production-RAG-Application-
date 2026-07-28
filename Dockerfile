# --- Build stage: resolve and install dependencies with uv ---
FROM python:3.11-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Copy dependency manifests first so this layer is cached unless they change.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev

COPY . .
RUN uv sync --frozen --no-dev

# --- Runtime stage: copy the built venv + app into a clean image ---
FROM python:3.11-slim

WORKDIR /app

COPY --from=builder /app /app
ENV PATH="/app/.venv/bin:$PATH"

# Uploaded documents and the FAISS index live here; mount a volume in
# production so they persist across container restarts.
RUN mkdir -p data/uploads data/faiss_index

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
