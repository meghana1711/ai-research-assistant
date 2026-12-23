import os

from dotenv import load_dotenv

load_dotenv()


EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)

CHUNK_MAX_TOKENS = int(
    os.getenv(
        "CHUNK_MAX_TOKENS",
        "256",
    )
)

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen3:4b",
)

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434",
)

QDRANT_PATH = os.getenv(
    "QDRANT_PATH",
    "data/qdrant",
)

QDRANT_COLLECTION = os.getenv(
    "QDRANT_COLLECTION",
    "ai_research",
)

RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL",
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
)

RETRIEVAL_FETCH_K = int(os.getenv("RETRIEVAL_FETCH_K", "10"))

RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "5"))

DOCUMENT_DB_PATH = os.getenv(
    "DOCUMENT_DB_PATH",
    "data/documents.db",
)

LOG_LEVEL = os.getenv(
    "LOG_LEVEL",
    "INFO",
).upper()
