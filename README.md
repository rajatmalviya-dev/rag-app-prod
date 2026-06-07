# Production RAG API

A production-grade Retrieval-Augmented Generation API.

**Stack:** FastAPI · Google Gemini · Qdrant Cloud · Render

## Local Development

1. Copy `.env.example` to `.env` and fill in your keys
2. `uv venv && .venv\Scripts\Activate.ps1`
3. `uv pip install -r requirements.txt`
4. `python ingest.py` (run once to load documents)
5. `uvicorn app.main:app --reload --port 8000`

## Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | API info |
| GET | `/health` | Health + model info |
| POST | `/ask` | Ask a question |