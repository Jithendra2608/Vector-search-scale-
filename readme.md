# Lumen Search Lab

A visual lab for semantic search. Load documents, watch each processing step, ask a question, then compare how **accuracy**, **speed**, and **memory** trade off.

This is the friendlier product layer over a FastAPI + Qdrant + Next.js stack. Technical names (HNSW, quantization, embeddings) stay available behind “Show technical names”.

## What you can do

1. **Add documents** — generate a sample library or upload CSV/JSON.
2. **Ask a question** — see matching snippets ranked by meaning, not keywords.
3. **Run a speed & accuracy test** — watch the search map rebuild, then compare full / compact / tiny memory modes.

Every action shows a live step list so you can explain the pipeline in an interview.

## Run locally

You need Docker, Python 3.11+, and Node.js 20+.

```bash
# 1. Search database
docker compose up -d

# 2. API
cd backend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# 3. UI
cd frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). The API is [http://localhost:8000/health](http://localhost:8000/health).

Optional: copy `.env.example` to `backend/.env` for local overrides. Do not commit `.env` or real credentials.

## Architecture

- **Frontend:** Next.js dashboard with a light palette and live pipeline steps.
- **Backend:** FastAPI routes for ingest, search, and benchmarking.
- **Store:** Qdrant for nearest-neighbor search.

No secrets are stored in this repository.
