"""
app/rag.py — RAG chain that connects to a persistent Qdrant Cloud vector store.
Provides both a standard query and a streaming query function.
"""

import logging
from typing import Generator
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_qdrant import QdrantVectorStore
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from app.config import settings
from langsmith import traceable

log = logging.getLogger("rag")

PROMPT_TEMPLATE = """You are a helpful assistant. Use only the context below to answer the question.
If the answer is not in the context, say "I don't have enough information to answer that."
Do not make up information.

Context:
{context}

Question:
{question}

Answer:"""


def _get_embeddings():
    return GoogleGenerativeAIEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key=settings.google_api_key,
    )


def _get_vector_store(embeddings):
    log.info("Connecting to Qdrant Cloud...")
    vector_store = QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        collection_name=settings.qdrant_collection_name,
    )
    log.info("Connected to Qdrant collection: '%s'", settings.qdrant_collection_name)
    return vector_store


def _get_llm(streaming: bool = False):
    return ChatGoogleGenerativeAI(
        model=settings.gemini_chat_model,
        google_api_key=settings.google_api_key,
        temperature=0,
        streaming=streaming,
    )


def _get_prompt():
    return PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )


def build_rag_chain():
    """
    Builds the standard (non-streaming) RetrievalQA chain.
    Called once at app startup and stored in app.state.
    """
    embeddings = _get_embeddings()
    vector_store = _get_vector_store(embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    chain = RetrievalQA.from_chain_type(
        llm=_get_llm(streaming=False),
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": _get_prompt()},
        return_source_documents=False,
    )

    log.info("RAG chain ready")
    return chain


def build_streaming_components():
    """
    Builds and returns the retriever and streaming LLM separately.
    Used by the streaming endpoint — called fresh per request.
    """
    embeddings = _get_embeddings()
    vector_store = _get_vector_store(embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    llm = _get_llm(streaming=True)
    prompt = _get_prompt()
    return retriever, llm, prompt


def query_rag(chain, question: str) -> str:
    """Standard (non-streaming) query — returns the full answer as a string."""
    result = chain.invoke({"query": question})
    return result["result"]


@traceable(name="stream_rag")
def stream_rag(question: str) -> Generator[str, None, None]:
    """
    Streaming query — yields answer tokens one by one as Gemini generates them.
    Retrieves context from Qdrant, builds the prompt, then streams the LLM response.
    """
    retriever, llm, prompt = build_streaming_components()

    # Step 1 — retrieve relevant chunks from Qdrant
    docs = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)

    # Step 2 — build the prompt with the retrieved context
    filled_prompt = prompt.format(context=context, question=question)

    # Step 3 — stream tokens from Gemini
    log.info("Streaming response for question: %s", question)
    for chunk in llm.stream(filled_prompt):
        token = chunk.content
        if token:
            yield token

    log.info("Streaming complete")