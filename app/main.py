"""
app/main.py — Production FastAPI application.

Production improvements over the beginner version:
- Lifespan context manager (replaces deprecated @app.on_event)
- RAG chain stored in app state, not a global variable
- CORS middleware for frontend access
- Structured JSON error responses
- /health endpoint with model and vector store info
- Proper logging throughout
"""

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, field_validator
from app.config import settings
from app.rag import build_rag_chain, query_rag

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
log = logging.getLogger("main")


# ---------------------------------------------------------------------------
# Lifespan: runs on startup and shutdown
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    log.info("Starting up — building RAG chain...")
    app.state.rag_chain = build_rag_chain()
    log.info("Startup complete")
    yield
    # Shutdown
    log.info("Shutting down")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Production RAG API",
    description="Retrieval-Augmented Generation API powered by Gemini + Qdrant",
    version="2.0.0",
    lifespan=lifespan,
)

# CORS — allows any origin in dev; tighten for production by replacing "*"
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Global error handler — returns structured JSON instead of HTML error pages
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    log.error("Unhandled exception: %s", exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "detail": str(exc)},
    )


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class QuestionRequest(BaseModel):
    question: str

    @field_validator("question")
    @classmethod
    def question_must_not_be_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Question must not be empty or whitespace")
        return v.strip()


class AnswerResponse(BaseModel):
    question: str
    answer: str


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "name": "Production RAG API",
        "version": "2.0.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "chat_model": settings.gemini_chat_model,
        "embedding_model": settings.gemini_embedding_model,
        "vector_store": settings.qdrant_collection_name,
        "qdrant_url": settings.qdrant_url,
    }


@app.post("/ask", response_model=AnswerResponse)
def ask(request: QuestionRequest):
    log.info("Question received: %s", request.question)
    try:
        answer = query_rag(app.state.rag_chain, request.question)
        log.info("Answer generated successfully")
        return AnswerResponse(question=request.question, answer=answer)
    except Exception as exc:
        log.error("Error generating answer: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))