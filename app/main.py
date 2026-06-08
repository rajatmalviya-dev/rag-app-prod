"""
app/main.py — Production FastAPI application with API key authentication and LangSmith tracing.
"""

import os
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request, Security, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, field_validator
from app.config import settings
from app.rag import build_rag_chain, query_rag

# ---------------------------------------------------------------------------
# LangSmith — must be set before any LangChain imports are used
# ---------------------------------------------------------------------------
os.environ["LANGCHAIN_TRACING_V2"] = str(settings.langchain_tracing_v2).lower()
os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key
os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
log = logging.getLogger("main")


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
api_key_header = APIKeyHeader(name="Authorization", auto_error=False)


def verify_api_key(authorization: str = Security(api_key_header)):
    if not authorization:
        raise HTTPException(
            status_code=401,
            detail="Missing Authorization header. Expected: Bearer <api-key>",
        )
    scheme, _, key = authorization.partition(" ")
    if scheme.lower() != "bearer" or key != settings.api_key:
        raise HTTPException(
            status_code=401,
            detail="Invalid API key.",
        )
    return key


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("Starting up — building RAG chain...")
    app.state.rag_chain = build_rag_chain()
    log.info("Startup complete")
    yield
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

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Global error handler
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
        "langsmith_project": settings.langchain_project,
    }


@app.post("/ask", response_model=AnswerResponse, dependencies=[Depends(verify_api_key)])
def ask(request: QuestionRequest):
    log.info("Question received: %s", request.question)
    try:
        answer = query_rag(app.state.rag_chain, request.question)
        log.info("Answer generated successfully")
        return AnswerResponse(question=request.question, answer=answer)
    except Exception as exc:
        log.error("Error generating answer: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))