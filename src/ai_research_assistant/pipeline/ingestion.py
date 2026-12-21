from pathlib import Path
from uuid import uuid4

from ai_research_assistant.core.config import (
    EMBEDDING_MODEL,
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
    index_chunks,
)


repository = DocumentRepository()


def ingest_document(
    file_path: str | Path,
) -> IngestionResult | IngestionFailure:

    document_id = uuid4()
    current_stage = PipelineStage.VALIDATION
    document: DocumentRecord | None = None

    try:
        path = validate_document(
            file_path
        )

        content_hash = calculate_file_hash(
            path
        )

        existing_document = repository.find_by_hash(
            content_hash
        )

        if existing_document is not None:
            return IngestionResult(
                document_id=existing_document.id,
                file_name=existing_document.file_name,
                status=existing_document.status,
                stage=existing_document.stage,
                chunk_count=existing_document.chunk_count,
            )

        current_stage = PipelineStage.PARSING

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

        repository.save(
            document
        )

        documents = parse_document(
            path
        )

        current_stage = PipelineStage.CHUNKING
        document.stage = current_stage
        document.updated_at = utc_now()
        repository.update(document)

        chunks = normalize_chunks(
            documents=documents,
            document_id=document.id,
        )

        current_stage = PipelineStage.INDEXING
        document.stage = current_stage
        document.updated_at = utc_now()
        repository.update(document)

        index_chunks(
            chunks
        )

        document.status = DocumentStatus.READY
        document.stage = PipelineStage.COMPLETE
        document.chunk_count = len(chunks)
        document.updated_at = utc_now()

        repository.update(
            document
        )

        return IngestionResult(
            document_id=document.id,
            file_name=document.file_name,
            status=document.status,
            stage=document.stage,
            chunk_count=document.chunk_count,
        )

    except DocumentValidationError as exc:
        return IngestionFailure(
            document_id=document_id,
            stage=PipelineStage.VALIDATION,
            error_code="DOCUMENT_VALIDATION_ERROR",
            error_message=str(exc),
        )

    except Exception as exc:
        if document is not None:
            document.status = DocumentStatus.FAILED
            document.stage = current_stage
            document.error_code = "INGESTION_FAILED"
            document.error_message = str(exc)
            document.updated_at = utc_now()

            repository.update(
                document
            )

        return IngestionFailure(
            document_id=document_id,
            stage=current_stage,
            error_code="INGESTION_FAILED",
            error_message=str(exc),
        )