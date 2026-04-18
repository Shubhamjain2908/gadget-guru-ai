# Gadget Guru AI

**Gadget Guru AI** is a retrieval-augmented (RAG) assistant for electronics: a FastAPI backend, a simple web chat UI, **ChromaDB** for vectors, and **Google Vertex AI** (Gemini + `text-embedding-004`) for generation and embeddings. Ingest PDF manuals from `data/pdfs`, index them, then ask product questions grounded in your documents.

## Features

- **Intent routing** — Classifies queries (product vs. small talk vs. off-topic) before retrieval.
- **Multi-query retrieval** — Gemini rewrites the user question; each variant is embedded and queried against Chroma.
- **LLM reranking** — Top chunks are reranked with Gemini before the final answer.
- **Grounded answers** — Final response uses only retrieved context, with a clear fallback when context is insufficient.

## Architecture

```
Web UI (static) → FastAPI /chat → Vertex AI (embed + Gemini)
                        ↓
                 ChromaDB (HTTP, gadget_guru_v1)
```

Optional: `app/qlora.py` is a separate, Colab-oriented QLoRA fine-tuning example (not required to run the RAG app).

## Prerequisites

- **Python 3.11+**
- **Docker** (for ChromaDB; `docker compose` v2)
- **Google Cloud project** with Vertex AI API enabled
- **Application Default Credentials** — e.g. `gcloud auth application-default login`

## Quick start

### 1. Clone and environment

```bash
git clone <your-repo-url>
cd gadget-guru-ai
python3.11 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure `.env`

Create a `.env` file in the project root (it is gitignored):

```env
GCP_PROJECT_ID=your-gcp-project-id
```

### 3. Start ChromaDB

```bash
docker compose up -d chroma
```

This exposes Chroma on **localhost:8000**.

### 4. Verify setup

```bash
python scripts/check_setup.py
```

Checks ADC, Vertex AI, Chroma heartbeat, and a short Gemini call.

### 5. Ingest documents

Place PDFs under `data/pdfs/`, then:

```bash
python scripts/ingest.py
```

Uses the same collection name as the API: `gadget_guru_v1`.

### 6. Run the API

From the repo root (with Chroma still running):

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8001
```

Open **http://localhost:8001/** for the chat UI. Interactive API docs: **http://localhost:8001/docs**.

## Configuration (code defaults)

In `app/main.py` you can adjust:

| Setting | Default |
|--------|---------|
| `GCP_LOCATION` | `us-central1` |
| `CHROMA_HOST` / `CHROMA_PORT` | `localhost` / `8000` |
| `COLLECTION_NAME` | `gadget_guru_v1` |
| `EMBEDDING_MODEL_NAME` | `text-embedding-004` |
| `GENERATIVE_MODEL_NAME` | `gemini-1.5-flash` |

`scripts/ingest.py` uses the same Chroma host/port and collection unless you edit it there.

## Docker (API + Chroma)

```bash
docker compose up --build
```

The API image listens on **port 8001** (mapped to container port 80). Ensure `.env` exists for the build (see `Dockerfile`). Mount or configure credentials as needed for Vertex in containers (see `docker-compose.yml` for an example using `~/.config/gcloud`).

## API

- **`POST /chat`** — Body: `{ "query": "...", "top_k": 15 }`. Returns `answer` and `context` (retrieved strings).

## Project layout

| Path | Role |
|------|------|
| `app/main.py` | FastAPI app, RAG pipeline, static mount |
| `app/static/` | Chat UI |
| `scripts/ingest.py` | PDF → chunk → embed → Chroma |
| `scripts/check_setup.py` | Environment smoke test |
| `docker-compose.yml` | Chroma + optional API service |
| `requirements.txt` | Python dependencies |

## License

Add a license file if you open-source this repository.
