import logging
from pathlib import Path
from uuid import uuid4

from ai_research_assistant.core.config import (
    EMBEDDING_MODEL,
)
from ai_research_assistant.core.observability import (
    observe_pipeline,
    observe_stage,
)
from ai_research_assistant.ingestion.hashing import (
    calculate_file_hash,
)
from ai_research_assistant.ingestion.normalizer import (
    normalize_chunks,
)
from ai_research_assistant.ingestion.parser import (
    parse_document,
)
from ai_research_assistant.ingestion.validator import (
    DocumentValidationError,
    validate_document,
)
from ai_research_assistant.models.document import (
    DocumentRecord,
    DocumentStatus,
    IngestionFailure,
    IngestionResult,
    PipelineStage,
    utc_now,
)
from ai_research_assistant.repositories.document_repository import (
    DocumentRepository,
)
from ai_research_assistant.vectorstore import (
    delete_document_chunks,
    index_chunks,
)

logger = logging.getLogger(__name__)

repository: DocumentRepository | None = None


@observe_pipeline("ingestion")
def ingest_document(
    file_path: str | Path,
    *,
    retry_failed: bool = False,
) -> IngestionResult | IngestionFailure:

    document_id = uuid4()
    current_stage = PipelineStage.VALIDATION

    document: DocumentRecord | None = None
    record_saved = False
    retrying = False

    error_code = "VALIDATION_FAILED"

    try:
        # 1. Validate the document
        with observe_stage(logger, "validation"):
            path = validate_document(file_path)

        # 2. Calculate content hash
        error_code = "HASHING_FAILED"
        with observe_stage(logger, "hashing"):
            content_hash = calculate_file_hash(path)

        content_hash = calculate_file_hash(path)

        # 3. Check for duplicate documents
        error_code = "DOCUMENT_LOOKUP_FAILED"
        repository = DocumentRepository()
        existing_document = repository.find_by_hash(content_hash)

        if existing_document is not None:
            document_id = existing_document.id

            if (
                existing_document.status == DocumentStatus.READY
                and existing_document.stage == PipelineStage.COMPLETE
                and existing_document.chunk_count > 0
            ):
                return IngestionResult(
                    document_id=existing_document.id,
                    file_name=existing_document.file_name,
                    status=existing_document.status,
                    stage=existing_document.stage,
                    chunk_count=existing_document.chunk_count,
                )

            if existing_document.status != DocumentStatus.FAILED:
                return IngestionFailure(
                    document_id=existing_document.id,
                    status=existing_document.status,
                    stage=existing_document.stage,
                    error_code="DOCUMENT_NOT_AVAILABLE",
                    error_message="Document is not available for ingestion.",
                )

            if not retry_failed:
                return IngestionFailure(
                    document_id=existing_document.id,
                    stage=existing_document.stage,
                    error_code=(
                        existing_document.error_code or "PREVIOUS_INGESTION_FAILED"
                    ),
                    error_message=(
                        existing_document.error_message
                        or "Previous ingestion attempt failed."
                    ),
                )

            # Retry the failed document using its existing ID.
            current_stage = PipelineStage.PARSING
            error_code = "RETRY_CLAIM_FAILED"

            document = existing_document.model_copy(
                update={
                    "file_name": path.name,
                    "size_bytes": path.stat().st_size,
                    "status": DocumentStatus.PROCESSING,
                    "stage": current_stage,
                    "chunk_count": 0,
                    "parser_version": "docling-v1",
                    "chunking_version": "hybrid-v1",
                    "embedding_model": EMBEDDING_MODEL,
                    "error_code": None,
                    "error_message": None,
                    "updated_at": utc_now(),
                }
            )

            if not repository.claim_failed(document):
                latest = repository.find_by_id(document_id)

                return IngestionFailure(
                    document_id=document_id,
                    status=(
                        latest.status if latest is not None else DocumentStatus.FAILED
                    ),
                    stage=(latest.stage if latest is not None else current_stage),
                    error_code="RETRY_CONFLICT",
                    error_message=("Document state changed before retry could start."),
                )

            record_saved = True
            retrying = True

            logger.info(
                "Retrying ingestion for document %s.",
                document_id,
            )

        else:
            # Create a new document record.
            current_stage = PipelineStage.PARSING
            error_code = "METADATA_SAVE_FAILED"

            document = DocumentRecord(
                id=document_id,
                content_hash=content_hash,
                file_name=path.name,
                size_bytes=path.stat().st_size,
                status=DocumentStatus.PROCESSING,
                stage=current_stage,
                parser_version="docling-v1",
                chunking_version="hybrid-v1",
                embedding_model=EMBEDDING_MODEL,
            )

            repository.save(document)
            record_saved = True

        # 5. Parse the document
        error_code = "PARSING_FAILED"

        with observe_stage(logger, "parsing"):
            documents = parse_document(path)

            documents = [item for item in documents if item.page_content.strip()]

            if not documents:
                error_code = "EMPTY_PARSED_DOCUMENT"

                raise ValueError("No usable text was extracted from the document.")

        # 6. Normalize chunks
        current_stage = PipelineStage.CHUNKING
        error_code = "METADATA_UPDATE_FAILED"

        document.stage = current_stage
        document.updated_at = utc_now()

        repository.update(document)

        error_code = "CHUNKING_FAILED"

        with observe_stage(logger, "chunking"):
            chunks = normalize_chunks(
                documents=documents,
                document_id=document.id,
            )

        if not chunks:
            error_code = "EMPTY_CHUNKS"

            raise ValueError("No chunks were produced during normalization.")

        # 7. Index document chunks
        current_stage = PipelineStage.INDEXING
        error_code = "METADATA_UPDATE_FAILED"

        document.stage = current_stage
        document.updated_at = utc_now()

        repository.update(document)

        if retrying:
            error_code = "RETRY_CLEANUP_FAILED"

            with observe_stage(logger, "retry_cleanup"):
                delete_document_chunks(document.id)

        error_code = "INDEXING_FAILED"
        with observe_stage(logger, "indexing"):
            index_chunks(chunks)

        # 8. Mark ingestion as complete
        error_code = "METADATA_UPDATE_FAILED"

        document.status = DocumentStatus.READY
        document.stage = PipelineStage.COMPLETE
        document.chunk_count = len(chunks)
        document.error_code = None
        document.error_message = None
        document.updated_at = utc_now()

        repository.update(document)

        logger.info(
            "Document %s successfully indexed with %d chunks.",
            document.id,
            document.chunk_count,
        )

        return IngestionResult(
            document_id=document.id,
            file_name=document.file_name,
            status=document.status,
            stage=document.stage,
            chunk_count=document.chunk_count,
        )

    except DocumentValidationError as exc:
        logger.warning(
            "Document validation failed: %s",
            exc,
        )

        return IngestionFailure(
            document_id=document_id,
            stage=PipelineStage.VALIDATION,
            error_code="DOCUMENT_VALIDATION_ERROR",
            error_message=str(exc),
        )

    except Exception as exc:
        logger.exception(
            "Ingestion failed for document %s at stage %s.",
            document_id,
            current_stage.value,
        )

        if document is not None and repository is not None and record_saved:
            document.status = DocumentStatus.FAILED
            document.stage = current_stage
            document.chunk_count = 0
            document.error_code = error_code
            document.error_message = str(exc)
            document.updated_at = utc_now()

            try:
                repository.update(document)

            except Exception:
                logger.exception(
                    "Failed to persist failure status for document %s.",
                    document.id,
                )

        return IngestionFailure(
            document_id=document_id,
            stage=current_stage,
            error_code=error_code,
            error_message=str(exc),
        )
