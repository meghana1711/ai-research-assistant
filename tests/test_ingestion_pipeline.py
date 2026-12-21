from pathlib import Path

from ai_research_assistant.models.document import (
    DocumentStatus,
    IngestionFailure,
    IngestionResult,
    PipelineStage,
)
from ai_research_assistant.pipeline.ingestion import (
    ingest_document,
)


TEST_PDF = Path(
    "data/raw/2005.11401v4.pdf"
)


def test_ingest_valid_document():
    result = ingest_document(
        TEST_PDF
    )

    assert isinstance(
        result,
        IngestionResult,
    )

    assert result.status == (
        DocumentStatus.READY
    )

    assert result.stage == (
        PipelineStage.COMPLETE
    )

    assert result.chunk_count > 0


def test_duplicate_document_returns_existing_record():
    first = ingest_document(
        TEST_PDF
    )

    second = ingest_document(
        TEST_PDF
    )

    assert isinstance(
        first,
        IngestionResult,
    )

    assert isinstance(
        second,
        IngestionResult,
    )

    assert (
        first.document_id
        == second.document_id
    )

    assert (
        first.chunk_count
        == second.chunk_count
    )


def test_invalid_document_fails():
    result = ingest_document(
        "data/raw/does_not_exist.pdf"
    )

    assert isinstance(
        result,
        IngestionFailure,
    )

    assert result.status == (
        DocumentStatus.FAILED
    )

    assert result.stage == (
        PipelineStage.VALIDATION
    )

    assert (
        result.error_code
        == "DOCUMENT_VALIDATION_ERROR"
    )