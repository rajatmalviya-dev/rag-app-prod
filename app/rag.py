"""
app/rag.py — RAG chain that connects to a persistent Qdrant Cloud vector store.
The chain is initialised once at application startup via the lifespan event.
"""

import logging
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_qdrant import QdrantVectorStore
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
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


def build_rag_chain():
    """
    Connects to the existing Qdrant collection and builds the RetrievalQA chain.
    Must be called AFTER ingest.py has been run at least once.
    """
    log.info("Connecting to Qdrant Cloud...")
    embeddings = GoogleGenerativeAIEmbeddings(
        model=settings.gemini_embedding_model,
        google_api_key=settings.google_api_key,
    )

    vector_store = QdrantVectorStore.from_existing_collection(
        embedding=embeddings,
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        collection_name=settings.qdrant_collection_name,
    )
    log.info("Connected to Qdrant collection: '%s'", settings.qdrant_collection_name)

    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_chat_model,
        google_api_key=settings.google_api_key,
        temperature=0,
    )

    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )

    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=False,
    )

    log.info("RAG chain ready")
    return chain


def query_rag(chain, question: str) -> str:
    """Run a question through the RAG chain and return the answer string."""
    result = chain.invoke({"query": question})
    return result["result"]