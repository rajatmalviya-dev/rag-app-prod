"""
ingest.py — Run this script once locally to embed your documents
and push them to Qdrant Cloud.

Usage:
    python ingest.py
"""

import logging
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.document_loaders import BaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

load_dotenv()

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
log = logging.getLogger("ingest")

DATA_DIR = os.path.join("app", "data")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "rag_documents")
EMBEDDING_DIM = 3072  # gemini-embedding-2 outputs 3072-dimensional vectors


# ---------------------------------------------------------------------------
# Standalone TextLoader — no langchain-community dependency
# ---------------------------------------------------------------------------
class TextLoader(BaseLoader):
    def __init__(self, path: str, encoding: str = "utf-8"):
        self.path = path
        self.encoding = encoding

    def lazy_load(self):
        text = Path(self.path).read_text(encoding=self.encoding)
        yield Document(page_content=text, metadata={"source": self.path})


# ---------------------------------------------------------------------------
# Ingestion steps
# ---------------------------------------------------------------------------
def load_documents():
    docs = []
    for filename in os.listdir(DATA_DIR):
        if filename.endswith(".txt"):
            path = os.path.join(DATA_DIR, filename)
            loader = TextLoader(path, encoding="utf-8")
            loaded = list(loader.lazy_load())
            docs.extend(loaded)
            log.info(f"Loaded: {filename} ({len(loaded)} doc(s))")
    return docs


def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    chunks = splitter.split_documents(docs)
    log.info(f"Split into {len(chunks)} chunks")
    return chunks


def get_embeddings():
    return GoogleGenerativeAIEmbeddings(
        model=os.getenv("GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-2"),
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )


def create_collection_if_not_exists(client: QdrantClient):
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
        log.info(f"Created Qdrant collection: '{COLLECTION_NAME}'")
    else:
        log.info(f"Collection '{COLLECTION_NAME}' already exists — will upsert")


def ingest():
    log.info("=== Starting ingestion ===")

    docs = load_documents()
    if not docs:
        log.error(f"No .txt files found in {DATA_DIR}. Add documents and retry.")
        return

    chunks = split_documents(docs)
    embeddings = get_embeddings()

    client = QdrantClient(
        url=os.getenv("QDRANT_URL"),
        api_key=os.getenv("QDRANT_API_KEY"),
    )

    create_collection_if_not_exists(client)

    log.info("Embedding chunks and uploading to Qdrant Cloud...")
    QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        url=os.getenv("QDRANT_URL"),
        api_key=os.getenv("QDRANT_API_KEY"),
        collection_name=COLLECTION_NAME,
    )

    log.info(f"=== Ingestion complete: {len(chunks)} chunks stored in Qdrant ===")


if __name__ == "__main__":
    ingest()