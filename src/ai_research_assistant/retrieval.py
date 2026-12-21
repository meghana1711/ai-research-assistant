from uuid import UUID

from langchain_core.documents import Document
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchAny,
)
from ai_research_assistant.core.config import (
    RETRIEVAL_FETCH_K,
)
from ai_research_assistant.vectorstore import (
    load_vector_store,
)


def retrieve_candidates(
    question: str,
    fetch_k: int = RETRIEVAL_FETCH_K,
    document_ids: list[UUID] | None = None,
) -> list[Document]:
    """
    Retrieve candidate document chunks from Qdrant.

    This function performs retrieval only.
    Reranking is handled separately.
    """

    question = question.strip()

    if not question:
        raise ValueError(
            "Question cannot be empty."
        )

    if fetch_k <= 0:
        raise ValueError(
            "fetch_k must be greater than 0."
        )

    vector_store = load_vector_store()

    qdrant_filter = None

    if document_ids:
        qdrant_filter = Filter(
            must=[
                FieldCondition(
                    key="metadata.document_id",
                    match=MatchAny(
                        any=[
                            str(document_id)
                            for document_id in document_ids
                        ]
                    ),
                )
            ]
        )

    return vector_store.similarity_search(
        query=question,
        k=fetch_k,
        filter=qdrant_filter,
    )