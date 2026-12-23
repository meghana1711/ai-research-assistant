from unittest.mock import Mock

import pytest
from langchain_core.documents import Document

from ai_research_assistant.models.document import (
    DocumentStatus,
    IngestionFailure,
    IngestionResult,
    PipelineStage,
)
from ai_research_assistant.pipeline import ingestion
from ai_research_assistant.repositories.document_repository import (
    DocumentRepository,
)


@pytest.fixture
def ingestion_context(tmp_path, monkeypatch):

    repository = DocumentRepository(database_path=tmp_path / "documents.db")

    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 test content")

    monkeypatch.setattr(
        ingestion,
        "DocumentRepository",
        lambda: repository,
    )

    monkeypatch.setattr(
        ingestion,
        "delete_document_chunks",
        Mock(),
    )

    monkeypatch.setattr(
        ingestion,
        "parse_document",
        Mock(return_value=[Document(page_content="Research paper content")]),
    )

    monkeypatch.setattr(
        ingestion,
        "index_chunks",
        Mock(return_value=[]),
    )

    return pdf, repository


def test_empty_parsed_document(
    ingestion_context,
    monkeypatch,
):

    pdf, repository = ingestion_context

    monkeypatch.setattr(
        ingestion,
        "parse_document",
        Mock(return_value=[]),
    )

    result = ingestion.ingest_document(pdf)

    assert isinstance(result, IngestionFailure)
    assert result.status == DocumentStatus.FAILED
    assert result.stage == PipelineStage.PARSING
    assert result.error_code == "EMPTY_PARSED_DOCUMENT"

    record = repository.find_by_id(result.document_id)

    assert record is not None
    assert record.status == DocumentStatus.FAILED

    ingestion.index_chunks.assert_not_called()


def test_parsing_failure(
    ingestion_context,
    monkeypatch,
):

    pdf, repository = ingestion_context

    monkeypatch.setattr(
        ingestion,
        "parse_document",
        Mock(side_effect=RuntimeError("Parser unavailable")),
    )

    result = ingestion.ingest_document(pdf)

    assert isinstance(result, IngestionFailure)
    assert result.error_code == "PARSING_FAILED"

    record = repository.find_by_id(result.document_id)

    assert record is not None
    assert record.status == DocumentStatus.FAILED


def test_empty_chunks(
    ingestion_context,
    monkeypatch,
):

    pdf, _ = ingestion_context

    monkeypatch.setattr(
        ingestion,
        "normalize_chunks",
        Mock(return_value=[]),
    )

    result = ingestion.ingest_document(pdf)

    assert isinstance(result, IngestionFailure)
    assert result.stage == PipelineStage.CHUNKING
    assert result.error_code == "EMPTY_CHUNKS"

    ingestion.index_chunks.assert_not_called()


def test_indexing_failure(
    ingestion_context,
    monkeypatch,
):

    pdf, repository = ingestion_context

    monkeypatch.setattr(
        ingestion,
        "index_chunks",
        Mock(side_effect=RuntimeError("Qdrant unavailable")),
    )

    result = ingestion.ingest_document(pdf)

    assert isinstance(result, IngestionFailure)
    assert result.status == DocumentStatus.FAILED
    assert result.stage == PipelineStage.INDEXING
    assert result.error_code == "INDEXING_FAILED"

    record = repository.find_by_id(result.document_id)

    assert record is not None
    assert record.status == DocumentStatus.FAILED


def test_failed_document_is_not_returned_as_success(
    ingestion_context,
    monkeypatch,
):

    pdf, _ = ingestion_context

    monkeypatch.setattr(
        ingestion,
        "parse_document",
        Mock(side_effect=RuntimeError("Parsing failed")),
    )

    first = ingestion.ingest_document(pdf)
    second = ingestion.ingest_document(pdf)

    assert isinstance(first, IngestionFailure)
    assert isinstance(second, IngestionFailure)
    assert first.document_id == second.document_id

    ingestion.parse_document.assert_called_once()


def test_successful_document_is_not_indexed_twice(
    ingestion_context,
):

    pdf, _ = ingestion_context

    first = ingestion.ingest_document(pdf)
    second = ingestion.ingest_document(pdf)

    assert isinstance(first, IngestionResult)
    assert isinstance(second, IngestionResult)
    assert first.document_id == second.document_id

    ingestion.index_chunks.assert_called_once()


def test_metadata_save_failure(
    ingestion_context,
    monkeypatch,
):

    pdf, repository = ingestion_context

    monkeypatch.setattr(
        repository,
        "save",
        Mock(side_effect=RuntimeError("Database unavailable")),
    )

    update_mock = Mock()

    monkeypatch.setattr(
        repository,
        "update",
        update_mock,
    )

    result = ingestion.ingest_document(pdf)

    assert isinstance(result, IngestionFailure)
    assert result.error_code == "METADATA_SAVE_FAILED"

    update_mock.assert_not_called()


def test_retry_failed_document(ingestion_context):

    pdf, repository = ingestion_context

    ingestion.index_chunks.side_effect = RuntimeError("Temporary indexing failure")

    first = ingestion.ingest_document(pdf)

    assert isinstance(first, IngestionFailure)

    # Simulate the vector database becoming available.
    ingestion.index_chunks.side_effect = None

    second = ingestion.ingest_document(
        pdf,
        retry_failed=True,
    )

    assert isinstance(second, IngestionResult)
    assert second.status == DocumentStatus.READY
    assert second.document_id == first.document_id

    record = repository.find_by_id(second.document_id)

    assert record is not None
    assert record.status == DocumentStatus.READY
    assert record.error_code is None
    assert record.error_message is None

    ingestion.delete_document_chunks.assert_called_once_with(first.document_id)


def test_retry_cleanup_failure(ingestion_context):

    pdf, repository = ingestion_context

    ingestion.index_chunks.side_effect = RuntimeError("Initial indexing failure")

    first = ingestion.ingest_document(pdf)

    assert isinstance(first, IngestionFailure)

    ingestion.index_chunks.side_effect = None
    ingestion.index_chunks.reset_mock()

    ingestion.delete_document_chunks.side_effect = RuntimeError(
        "Unable to remove previous vectors"
    )

    second = ingestion.ingest_document(
        pdf,
        retry_failed=True,
    )

    assert isinstance(second, IngestionFailure)
    assert second.document_id == first.document_id
    assert second.error_code == "RETRY_CLEANUP_FAILED"

    record = repository.find_by_id(second.document_id)

    assert record is not None
    assert record.status == DocumentStatus.FAILED

    ingestion.index_chunks.assert_not_called()
