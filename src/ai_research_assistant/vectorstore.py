import atexit
from functools import lru_cache
from uuid import UUID

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import (
    QdrantVectorStore,
    RetrievalMode,
)
from qdrant_client import QdrantClient, models

from ai_research_assistant.core.config import (
    EMBEDDING_MODEL,
    QDRANT_COLLECTION,
    QDRANT_PATH,
)
from ai_research_assistant.models.document import (
    DocumentChunk,
)


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:

    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        encode_kwargs={
            "normalize_embeddings": True,
        },
    )


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    """
    Reuse a single local Qdrant client.
    """

    return QdrantClient(
        path=QDRANT_PATH,
    )


def collection_exists() -> bool:

    return get_qdrant_client().collection_exists(
        collection_name=QDRANT_COLLECTION,
    )


def ensure_collection() -> None:
    """
    Create the collection only if it does not exist.
    """

    if collection_exists():
        return

    embeddings = get_embeddings()

    vector_size = len(embeddings.embed_query("dimension check"))

    get_qdrant_client().create_collection(
        collection_name=QDRANT_COLLECTION,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE,
        ),
    )


def chunk_to_document(
    chunk: DocumentChunk,
) -> Document:

    return Document(
        id=str(chunk.id),
        page_content=chunk.text,
        metadata={
            **chunk.metadata,
            "chunk_id": str(chunk.id),
            "document_id": str(chunk.document_id),
            "chunk_index": chunk.chunk_index,
            "page_numbers": chunk.page_numbers,
            "section": chunk.section,
            "headings": chunk.headings,
        },
    )


def load_vector_store() -> QdrantVectorStore:

    if not collection_exists():
        raise RuntimeError(f"Qdrant collection '{QDRANT_COLLECTION}' does not exist.")

    return QdrantVectorStore(
        client=get_qdrant_client(),
        embedding=get_embeddings(),
        collection_name=QDRANT_COLLECTION,
        retrieval_mode=RetrievalMode.DENSE,
    )


def index_chunks(
    chunks: list[DocumentChunk],
) -> list[str]:
    """
    Index chunks using deterministic point IDs.
    """

    if not chunks:
        return []

    documents = [chunk_to_document(chunk) for chunk in chunks]

    ids = [str(chunk.id) for chunk in chunks]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs in indexing batch.")

    ensure_collection()

    vector_store = load_vector_store()

    return vector_store.add_documents(
        documents=documents,
        ids=ids,
    )


def delete_document_chunks(
    document_id: UUID,
) -> None:
    """
    Delete vectors belonging to one document only.
    Used for retry and recovery.
    """

    if not collection_exists():
        return

    get_qdrant_client().delete(
        collection_name=QDRANT_COLLECTION,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="metadata.document_id",
                        match=models.MatchValue(
                            value=str(document_id),
                        ),
                    )
                ]
            )
        ),
        wait=True,
    )


@atexit.register
def close_qdrant_client() -> None:
    """
    Close the cached Qdrant client on normal shutdown.
    """

    if get_qdrant_client.cache_info().currsize == 0:
        return

    try:
        get_qdrant_client().close()

    finally:
        get_qdrant_client.cache_clear()
