import logging
from uuid import UUID

from ai_research_assistant.core.config import (
    RETRIEVAL_FETCH_K,
    RETRIEVAL_TOP_K,
)
from ai_research_assistant.core.observability import (
    observe_stage,
)
from ai_research_assistant.generation import (
    generate_answer,
)
from ai_research_assistant.models.document import (
    DocumentStatus,
    PipelineStage,
)
from ai_research_assistant.models.query import (
    QueryFailure,
    QueryResult,
    SourceReference,
)
from ai_research_assistant.repositories.document_repository import (
    DocumentRepository,
)
from ai_research_assistant.reranker import rerank
from ai_research_assistant.retrieval import retrieve_candidates

logger = logging.getLogger(__name__)


INSUFFICIENT_CONTEXT = (
    "The indexed research documents do not contain "
    "enough information to answer this question."
)


def answer_question(
    question: str,
    document_ids: list[UUID] | None = None,
    fetch_k: int = RETRIEVAL_FETCH_K,
    k: int = RETRIEVAL_TOP_K,
) -> QueryResult | QueryFailure:

    question = question.strip()

    # 1. Validate question
    if not question:
        return QueryFailure(
            question=question,
            error_code="EMPTY_QUESTION",
            error_message="Question cannot be empty.",
        )

    # 2. Validate retrieval parameters
    if fetch_k <= 0 or k <= 0 or k > fetch_k:
        return QueryFailure(
            question=question,
            error_code="INVALID_RETRIEVAL_PARAMETERS",
            error_message=(
                "fetch_k and k must be positive, and k must not exceed fetch_k."
            ),
        )

    if document_ids is not None and not document_ids:
        return QueryFailure(
            question=question,
            error_code="EMPTY_DOCUMENT_SELECTION",
            error_message="No documents were selected.",
        )

    error_code = "DOCUMENT_LOOKUP_FAILED"
    error_message = "Unable to access document metadata."

    try:
        # 3. Resolve eligible documents
        repository = DocumentRepository()

        if document_ids is None:
            eligible_ids = repository.list_ready_ids()

        else:
            eligible_ids = []

            try:
                requested_ids = list(
                    dict.fromkeys(UUID(str(item)) for item in document_ids)
                )

            except (ValueError, TypeError):
                return QueryFailure(
                    question=question,
                    error_code="INVALID_DOCUMENT_ID",
                    error_message="Invalid document UUID.",
                )

            for document_id in requested_ids:
                record = repository.find_by_id(document_id)

                if record is None:
                    return QueryFailure(
                        question=question,
                        error_code="DOCUMENT_NOT_FOUND",
                        error_message=(f"Document {document_id} does not exist."),
                    )

                if (
                    record.status != DocumentStatus.READY
                    or record.stage != PipelineStage.COMPLETE
                    or record.chunk_count <= 0
                ):
                    return QueryFailure(
                        question=question,
                        error_code="DOCUMENT_NOT_READY",
                        error_message=(f"Document {document_id} is not ready."),
                    )

                eligible_ids.append(document_id)

        if not eligible_ids:
            return QueryFailure(
                question=question,
                error_code="NO_READY_DOCUMENTS",
                error_message=("Upload and index a document before asking questions."),
            )

        # 4. Retrieve relevant chunks
        error_code = "RETRIEVAL_FAILED"
        error_message = "Unable to retrieve document chunks."

        with observe_stage(logger, "retrieval"):
            candidates = retrieve_candidates(
                question=question,
                fetch_k=fetch_k,
                document_ids=eligible_ids,
            )

        if not candidates:
            return QueryResult(
                question=question,
                answer=INSUFFICIENT_CONTEXT,
                sources=[],
            )

        # 5. Rerank retrieved chunks
        error_code = "RERANKING_FAILED"
        error_message = "Unable to rerank retrieved chunks."
        with observe_stage(logger, "reranking"):
            documents = rerank(
                question=question,
                documents=candidates,
                k=k,
            )

        if not documents:
            return QueryResult(
                question=question,
                answer=INSUFFICIENT_CONTEXT,
                sources=[],
            )

        # 6. Generate answer
        error_code = "GENERATION_FAILED"
        error_message = (
            "Answer generation failed. Check Ollama and the configured model."
        )
        with observe_stage(logger, "generation"):
            answer = generate_answer(
                question=question,
                documents=documents,
            )

        if not answer.strip():
            return QueryFailure(
                question=question,
                error_code="EMPTY_GENERATION",
                error_message="The model returned an empty answer.",
            )

        # 7. Build source references
        error_code = "SOURCE_NORMALIZATION_FAILED"
        error_message = "Unable to construct source references."

        sources: list[SourceReference] = []

        for index, document in enumerate(
            documents,
            start=1,
        ):
            metadata = document.metadata

            document_id = metadata.get("document_id")
            chunk_id = metadata.get("chunk_id")

            sources.append(
                SourceReference(
                    citation_id=index,
                    document_id=(UUID(str(document_id)) if document_id else None),
                    chunk_id=(UUID(str(chunk_id)) if chunk_id else None),
                    file_name=metadata.get(
                        "file_name",
                        metadata.get("source"),
                    ),
                    page_numbers=metadata.get("page_numbers", []),
                    section=metadata.get("section"),
                    headings=metadata.get("headings", []),
                )
            )

        return QueryResult(
            question=question,
            answer=answer,
            sources=sources,
        )

    except Exception:
        logger.exception(
            "Query pipeline failed with error code %s.",
            error_code,
        )

        return QueryFailure(
            question=question,
            error_code=error_code,
            error_message=error_message,
        )
