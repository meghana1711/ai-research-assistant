from unittest.mock import Mock
from uuid import uuid4

import pytest
from langchain_core.documents import Document

from ai_research_assistant.models.document import (
    DocumentRecord,
    DocumentStatus,
    PipelineStage,
)
from ai_research_assistant.models.query import (
    QueryFailure,
    QueryResult,
)
from ai_research_assistant.pipeline import query
from ai_research_assistant.repositories.document_repository import (
    DocumentRepository,
)


@pytest.fixture
def query_context(tmp_path, monkeypatch):

    repository = DocumentRepository(tmp_path / "documents.db")

    ready_id = uuid4()
    failed_id = uuid4()

    for document_id, status, stage in [
        (
            ready_id,
            DocumentStatus.READY,
            PipelineStage.COMPLETE,
        ),
        (
            failed_id,
            DocumentStatus.FAILED,
            PipelineStage.INDEXING,
        ),
    ]:
        repository.save(
            DocumentRecord(
                id=document_id,
                content_hash=document_id.hex * 2,
                file_name="paper.pdf",
                size_bytes=100,
                status=status,
                stage=stage,
                chunk_count=(1 if status == DocumentStatus.READY else 0),
                parser_version="test",
                chunking_version="test",
                embedding_model="test",
            )
        )

    monkeypatch.setattr(
        query,
        "DocumentRepository",
        lambda: repository,
    )

    monkeypatch.setattr(
        query,
        "retrieve_candidates",
        Mock(return_value=[]),
    )

    monkeypatch.setattr(
        query,
        "rerank",
        Mock(),
    )

    monkeypatch.setattr(
        query,
        "generate_answer",
        Mock(),
    )

    return ready_id, failed_id


def test_empty_question():

    result = query.answer_question(" ")

    assert isinstance(result, QueryFailure)
    assert result.error_code == "EMPTY_QUESTION"


def test_invalid_retrieval_parameters():

    result = query.answer_question(
        "What is RAG?",
        fetch_k=3,
        k=5,
    )

    assert isinstance(result, QueryFailure)
    assert result.error_code == "INVALID_RETRIEVAL_PARAMETERS"


def test_empty_document_selection():

    result = query.answer_question(
        "What is RAG?",
        document_ids=[],
    )

    assert isinstance(result, QueryFailure)
    assert result.error_code == "EMPTY_DOCUMENT_SELECTION"


def test_unknown_document(query_context):

    result = query.answer_question(
        "What is RAG?",
        document_ids=[uuid4()],
    )

    assert isinstance(result, QueryFailure)
    assert result.error_code == "DOCUMENT_NOT_FOUND"

    query.retrieve_candidates.assert_not_called()


def test_failed_document(query_context):

    _, failed_id = query_context

    result = query.answer_question(
        "What is RAG?",
        document_ids=[failed_id],
    )

    assert isinstance(result, QueryFailure)
    assert result.error_code == "DOCUMENT_NOT_READY"

    query.retrieve_candidates.assert_not_called()


def test_only_ready_documents_are_retrieved(query_context):

    ready_id, _ = query_context

    result = query.answer_question("What is RAG?")

    assert isinstance(result, QueryResult)

    assert query.retrieve_candidates.call_args.kwargs["document_ids"] == [ready_id]

    query.generate_answer.assert_not_called()


def test_retrieval_failure(query_context):

    query.retrieve_candidates.side_effect = RuntimeError("Qdrant unavailable")

    result = query.answer_question("What is RAG?")

    assert isinstance(result, QueryFailure)
    assert result.error_code == "RETRIEVAL_FAILED"


def test_generation_failure(query_context):

    ready_id, _ = query_context

    documents = [
        Document(
            page_content="RAG retrieves external knowledge.",
            metadata={
                "document_id": str(ready_id),
                "chunk_id": str(uuid4()),
            },
        )
    ]

    query.retrieve_candidates.return_value = documents
    query.rerank.return_value = documents

    query.generate_answer.side_effect = ConnectionError("Ollama unavailable")

    result = query.answer_question("What is RAG?")

    assert isinstance(result, QueryFailure)
    assert result.error_code == "GENERATION_FAILED"
