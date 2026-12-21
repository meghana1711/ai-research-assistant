from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import (
    QdrantVectorStore,
    RetrievalMode,
)
from qdrant_client import QdrantClient

from ai_research_assistant.core.config import (
    EMBEDDING_MODEL,
    QDRANT_COLLECTION,
    QDRANT_PATH,
)
from ai_research_assistant.models.document import (
    DocumentChunk,
)

from functools import lru_cache

@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={
            "normalize_embeddings": True,
        },
    )

def get_qdrant_client() -> QdrantClient:
    """
    Return a client connected to the local
    persistent Qdrant database.
    """

    return QdrantClient(
        path=QDRANT_PATH,
    )


def collection_exists() -> bool:
    """
    Check whether the configured Qdrant
    collection already exists.
    """

    client = get_qdrant_client()

    return client.collection_exists(
        collection_name=QDRANT_COLLECTION,
    )


def chunk_to_document(
    chunk: DocumentChunk,
) -> Document:
    """
    Convert the application's DocumentChunk model
    into a LangChain Document for vector storage.
    """

    return Document(
        page_content=chunk.text,
        metadata={
            "chunk_id": str(chunk.id),
            "document_id": str(
                chunk.document_id
            ),
            "chunk_index": (
                chunk.chunk_index
            ),
            "page_numbers": (
                chunk.page_numbers
            ),
            "section": chunk.section,
            "headings": chunk.headings,
            **chunk.metadata,
        },
    )


def load_vector_store() -> QdrantVectorStore:
    """
    Connect to the existing Qdrant collection.
    """

    if not collection_exists():
        raise RuntimeError(
            f"Qdrant collection "
            f"'{QDRANT_COLLECTION}' does not exist."
        )

    return QdrantVectorStore.from_existing_collection(
        embedding=get_embeddings(),
        path=QDRANT_PATH,
        collection_name=QDRANT_COLLECTION,
        retrieval_mode=RetrievalMode.DENSE,
    )


def index_chunks(
    chunks: list[DocumentChunk],
) -> list[str]:
    """
    Index normalized document chunks.

    If the collection does not yet exist,
    create it using the first batch.

    Otherwise add chunks without deleting
    previously indexed documents.
    """

    if not chunks:
        return []

    documents = [
        chunk_to_document(chunk)
        for chunk in chunks
    ]

    if not collection_exists():
        QdrantVectorStore.from_documents(
            documents=documents,
            embedding=get_embeddings(),
            path=QDRANT_PATH,
            collection_name=QDRANT_COLLECTION,
            retrieval_mode=RetrievalMode.DENSE,
        )

        return []

    vector_store = load_vector_store()

    return vector_store.add_documents(
        documents=documents,
    )