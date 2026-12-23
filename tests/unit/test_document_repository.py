import sqlite3
from uuid import uuid4

import pytest

from ai_research_assistant.models.document import (
    DocumentRecord,
    DocumentStatus,
    PipelineStage,
)
from ai_research_assistant.repositories.document_repository import (
    DocumentRepository,
)


def create_record(status):

    document_id = uuid4()

    return DocumentRecord(
        id=document_id,
        content_hash=document_id.hex * 2,
        file_name="test.pdf",
        size_bytes=100,
        status=status,
        stage=(
            PipelineStage.COMPLETE
            if status == DocumentStatus.READY
            else PipelineStage.INDEXING
        ),
        chunk_count=(1 if status == DocumentStatus.READY else 0),
        parser_version="test",
        chunking_version="test",
        embedding_model="test",
    )


def test_connection_is_closed(tmp_path):

    repository = DocumentRepository(tmp_path / "documents.db")

    with repository._connect() as connection:
        connection.execute("SELECT 1")

    with pytest.raises(sqlite3.ProgrammingError):
        connection.execute("SELECT 1")


def test_transaction_rollback(tmp_path):

    repository = DocumentRepository(tmp_path / "documents.db")

    record = create_record(DocumentStatus.READY)

    repository.save(record)

    with pytest.raises(RuntimeError):
        with repository._connect() as connection:
            connection.execute(
                "UPDATE documents SET status = ? WHERE id = ?",
                (
                    DocumentStatus.FAILED.value,
                    str(record.id),
                ),
            )

            raise RuntimeError("Simulated failure")

    saved = repository.find_by_id(record.id)

    assert saved is not None
    assert saved.status == DocumentStatus.READY


def test_recover_interrupted_document(tmp_path):

    repository = DocumentRepository(tmp_path / "documents.db")

    record = create_record(DocumentStatus.PROCESSING)

    repository.save(record)

    assert repository.mark_interrupted(record.id)

    saved = repository.find_by_id(record.id)

    assert saved is not None
    assert saved.status == DocumentStatus.FAILED
    assert saved.error_code == "INGESTION_INTERRUPTED"


def test_recovery_does_not_modify_ready_document(tmp_path):

    repository = DocumentRepository(tmp_path / "documents.db")

    record = create_record(DocumentStatus.READY)

    repository.save(record)

    assert not repository.mark_interrupted(record.id)

    saved = repository.find_by_id(record.id)

    assert saved is not None
    assert saved.status == DocumentStatus.READY
