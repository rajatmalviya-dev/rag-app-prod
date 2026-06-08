"""
app/main.py — Production FastAPI application with API key authentication,
LangSmith tracing, streaming responses, and conversation memory.
"""

import os
import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator
from fastapi import FastAPI, HTTPException, Request, Security, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, field_validator
from app.config import settings
from app.rag import (
    build_rag_chain,
    build_conversational_chain,
    query_rag,
    query_rag_with_memory,
    stream_rag,
    clear_session_memory,
)

# ---------------------------------------------------------------------------
# LangSmith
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
    log.info("Starting up — building RAG chains...")
    app.state.rag_chain = build_rag_chain()
    app.state.conversational_chain = build_conversational_chain()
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


class ChatRequest(BaseModel):
    question: str
    session_id: str

    @field_validator("question")
    @classmethod
    def question_must_not_be_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Question must not be empty or whitespace")
        return v.strip()

    @field_validator("session_id")
    @classmethod
    def session_id_must_not_be_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("session_id must not be empty or whitespace")
        return v.strip()


class AnswerResponse(BaseModel):
    question: str
    answer: str


class ChatResponse(BaseModel):
    question: str
    answer: str
    session_id: str


class SessionClearResponse(BaseModel):
    session_id: str
    cleared: bool


# ---------------------------------------------------------------------------
# SSE helper
# ---------------------------------------------------------------------------
async def token_generator(question: str) -> AsyncGenerator[str, None]:
    try:
        for token in stream_rag(question):
            yield f"data: {token}\n\n"
        yield "data: [DONE]\n\n"
    except Exception as exc:
        log.error("Streaming error: %s", exc, exc_info=True)
        yield f"data: [ERROR] {str(exc)}\n\n"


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
    """Standard stateless endpoint — returns the full answer as JSON."""
    log.info("Question received: %s", request.question)
    try:
        answer = query_rag(app.state.rag_chain, request.question)
        log.info("Answer generated successfully")
        return AnswerResponse(question=request.question, answer=answer)
    except Exception as exc:
        log.error("Error generating answer: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/ask/stream", dependencies=[Depends(verify_api_key)])
def ask_stream(request: QuestionRequest):
    """Streaming stateless endpoint — returns tokens via SSE as Gemini generates them."""
    log.info("Streaming question received: %s", request.question)
    return StreamingResponse(
        token_generator(request.question),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/ask/chat", response_model=ChatResponse, dependencies=[Depends(verify_api_key)])
def ask_chat(request: ChatRequest):
    """
    Memory-enabled endpoint — maintains conversation history per session.
    Include the same session_id across requests to continue a conversation.
    Start a new conversation by using a different session_id.
    """
    log.info("Chat question received — session: %s | question: %s",
             request.session_id, request.question)
    try:
        answer = query_rag_with_memory(
            app.state.conversational_chain,
            request.question,
            request.session_id,
        )
        return ChatResponse(
            question=request.question,
            answer=answer,
            session_id=request.session_id,
        )
    except Exception as exc:
        log.error("Error in chat endpoint: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@app.delete("/ask/chat/{session_id}", response_model=SessionClearResponse,
            dependencies=[Depends(verify_api_key)])
def clear_chat(session_id: str):
    """
    Clears the conversation memory for a given session.
    Call this when the user explicitly starts a new conversation.
    """
    cleared = clear_session_memory(session_id)
    log.info("Session %s cleared: %s", session_id, cleared)
    return SessionClearResponse(session_id=session_id, cleared=cleared)