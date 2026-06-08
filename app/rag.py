"""
app/rag.py — RAG chain that connects to a persistent Qdrant Cloud vector store.
Provides standard query, streaming query, and memory-enabled chat functions.
"""

import logging
from typing import Generator
from langsmith import traceable
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_qdrant import QdrantVectorStore
from langchain_classic.chains import RetrievalQA, ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferWindowMemory
from langchain_core.prompts import PromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate, ChatPromptTemplate
from app.config import settings

log = logging.getLogger("rag")

PROMPT_TEMPLATE = """You are a helpful assistant. Use only the context below to answer the question.
If the answer is not in the context, say "I don't have enough information to answer that."
Do not make up information.

Context:
{context}

Question:
{question}

Answer:"""

# ---------------------------------------------------------------------------
# Session memory store — one memory object per session ID
# ---------------------------------------------------------------------------
_session_memories: dict[str, ConversationBufferWindowMemory] = {}


def get_session_memory(session_id: str) -> ConversationBufferWindowMemory:
    """
    Returns the memory for a given session ID.
    Creates a new one if the session doesn't exist yet.
    Keeps the last 5 exchanges (10 messages) to avoid context bloat.
    """
    if session_id not in _session_memories:
        _session_memories[session_id] = ConversationBufferWindowMemory(
            k=5,
            memory_key="chat_history",
            return_messages=True,
            output_key="answer",
        )
        log.info("Created new memory for session: %s", session_id)
    return _session_memories[session_id]


def clear_session_memory(session_id: str) -> bool:
    """Clears the memory for a given session. Returns True if session existed."""
    if session_id in _session_memories:
        del _session_memories[session_id]
        log.info("Cleared memory for session: %s", session_id)
        return True
    return False


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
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


def _get_retriever():
    embeddings = _get_embeddings()
    vector_store = _get_vector_store(embeddings)
    return vector_store.as_retriever(search_kwargs={"k": 4})


# ---------------------------------------------------------------------------
# Standard RAG chain (stateless)
# ---------------------------------------------------------------------------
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


def query_rag(chain, question: str) -> str:
    """Standard (non-streaming) query — returns the full answer as a string."""
    result = chain.invoke({"query": question})
    return result["result"]


# ---------------------------------------------------------------------------
# Streaming RAG (stateless)
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Conversational RAG with memory (stateful per session)
# ---------------------------------------------------------------------------
def build_conversational_chain():
    """
    Builds a ConversationalRetrievalChain.
    Called once at app startup and stored in app.state.
    Memory is injected per request using the session ID.
    """
    retriever = _get_retriever()

    system_prompt = SystemMessagePromptTemplate.from_template(
        """You are a helpful assistant. Use only the provided context to answer.
If the answer is not in the context, say "I don't have enough information to answer that."
Do not make up information.

Context:
{context}"""
    )
    human_prompt = HumanMessagePromptTemplate.from_template("{question}")
    chat_prompt = ChatPromptTemplate.from_messages([system_prompt, human_prompt])

    chain = ConversationalRetrievalChain.from_llm(
        llm=_get_llm(streaming=False),
        retriever=retriever,
        combine_docs_chain_kwargs={"prompt": chat_prompt},
        return_source_documents=False,
        verbose=False,
    )

    log.info("Conversational RAG chain ready")
    return chain


def query_rag_with_memory(chain, question: str, session_id: str) -> str:
    """
    Memory-enabled query. Loads chat history for the session,
    runs the chain, and saves the exchange back to memory.
    """
    memory = get_session_memory(session_id)
    chat_history = memory.load_memory_variables({})["chat_history"]

    log.info("Session %s — question: %s", session_id, question)

    result = chain.invoke({
        "question": question,
        "chat_history": chat_history,
    })

    answer = result["answer"]

    # Save this exchange to memory
    memory.save_context({"input": question}, {"answer": answer})
    log.info("Session %s — answer saved to memory", session_id)

    return answer