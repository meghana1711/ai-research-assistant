from uuid import UUID

from ai_research_assistant.generation import (
    generate_answer,
)
from ai_research_assistant.models.query import (
    QueryFailure,
    QueryResult,
    SourceReference,
)
from ai_research_assistant.reranker import (
    rerank,
)
from ai_research_assistant.retrieval import (
    retrieve_candidates,
)
from ai_research_assistant.core.config import (
    RETRIEVAL_FETCH_K,
    RETRIEVAL_TOP_K,
)


def answer_question(
    question: str,
    document_ids: list[UUID] | None = None,
    fetch_k: int = RETRIEVAL_FETCH_K,
    k: int = RETRIEVAL_TOP_K,
) -> QueryResult | QueryFailure:
    """
    Complete question-answering pipeline.

    Flow:
    validate
    -> retrieve
    -> rerank
    -> generate
    -> normalize sources
    """

    question = question.strip()

    if not question:
        return QueryFailure(
            question=question,
            error_code="EMPTY_QUESTION",
            error_message=(
                "Question cannot be empty."
            ),
        )

    try:
        candidates = retrieve_candidates(
            question=question,
            fetch_k=fetch_k,
            document_ids=document_ids,
        )

        if not candidates:
            return QueryResult(
                question=question,
                answer=(
                    "The indexed research documents "
                    "do not contain enough information "
                    "to answer this question."
                ),
                sources=[],
            )

        documents = rerank(
            question=question,
            documents=candidates,
            k=k,
        )

        if not documents:
            return QueryResult(
                question=question,
                answer=(
                    "The indexed research documents "
                    "do not contain enough information "
                    "to answer this question."
                ),
                sources=[],
            )

        answer = generate_answer(
            question=question,
            documents=documents,
        )

        sources: list[SourceReference] = []

        for index, document in enumerate(
            documents,
            start=1,
        ):
            metadata = document.metadata

            document_id = metadata.get(
                "document_id"
            )

            chunk_id = metadata.get(
                "chunk_id"
            )

            sources.append(
                SourceReference(
                    citation_id=index,
                    document_id=(
                        UUID(document_id)
                        if document_id
                        else None
                    ),
                    chunk_id=(
                        UUID(chunk_id)
                        if chunk_id
                        else None
                    ),
                    file_name=metadata.get(
                        "file_name",
                        metadata.get(
                            "source",
                        ),
                    ),
                    page_numbers=metadata.get(
                        "page_numbers",
                        [],
                    ),
                    section=metadata.get(
                        "section",
                    ),
                    headings=metadata.get(
                        "headings",
                        [],
                    ),
                )
            )

        return QueryResult(
            question=question,
            answer=answer,
            sources=sources,
        )

    except Exception as exc:
        return QueryFailure(
            question=question,
            error_code="QUERY_FAILED",
            error_message=str(exc),
        )

    