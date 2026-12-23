import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from ai_research_assistant import vectorstore
from ai_research_assistant.models.document import (
    DocumentStatus,
    IngestionFailure,
    IngestionResult,
    PipelineStage,
)
from ai_research_assistant.models.query import (
    QueryFailure,
    QueryResult,
)
from ai_research_assistant.pipeline import ingestion, query

pytestmark = pytest.mark.integration


class FakeEmbeddings(Embeddings):
    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:

        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(
        self,
        text: str,
    ) -> list[float]:

        return [1.0, 0.0, 0.0]


def create_test_document(path, lines):

    path.write_text("%PDF-1.4\n" + "\n".join(lines))

    return path


def fake_parse(path):

    return [
        Document(
            page_content=line,
            metadata={
                "source": path.name,
            },
        )
        for line in path.read_text().splitlines()[1:]
        if line.strip()
    ]


@pytest.fixture
def integration_pipeline(
    isolated_pipeline,
    monkeypatch,
):

    monkeypatch.setattr(
        vectorstore,
        "get_embeddings",
        lambda: FakeEmbeddings(),
    )

    monkeypatch.setattr(
        ingestion,
        "parse_document",
        fake_parse,
    )

    monkeypatch.setattr(
        query,
        "rerank",
        lambda question, documents, k: documents[:k],
    )

    monkeypatch.setattr(
        query,
        "generate_answer",
        lambda question, documents: documents[0].page_content + " [1]",
    )

    return isolated_pipeline


def test_multi_document_pipeline(
    integration_pipeline,
    tmp_path,
):

    pipeline, repository, client = integration_pipeline

    paper_a = create_test_document(
        tmp_path / "rag.pdf",
        [
            "RAG retrieves external knowledge.",
            "RAG combines retrieval and generation.",
        ],
    )

    paper_b = create_test_document(
        tmp_path / "cnn.pdf",
        [
            "CNN uses convolutional layers.",
            "CNN extracts spatial features.",
        ],
    )

    first = pipeline.ingest(paper_a)
    second = pipeline.ingest(paper_b)

    assert isinstance(first, IngestionResult)
    assert isinstance(second, IngestionResult)

    assert first.status == DocumentStatus.READY
    assert second.status == DocumentStatus.READY

    assert first.document_id != second.document_id

    assert first.chunk_count == 2
    assert second.chunk_count == 2

    count = client.count(
        collection_name=vectorstore.QDRANT_COLLECTION,
        exact=True,
    ).count

    assert count == 4

    duplicate = pipeline.ingest(paper_a)

    assert isinstance(duplicate, IngestionResult)
    assert duplicate.document_id == first.document_id

    assert (
        client.count(
            collection_name=vectorstore.QDRANT_COLLECTION,
            exact=True,
        ).count
        == 4
    )

    result = pipeline.ask(
        question="What is RAG?",
        document_ids=[first.document_id],
    )

    assert isinstance(result, QueryResult)

    assert result.sources
    assert "RAG" in result.answer
    assert "CNN" not in result.answer

    assert all(source.document_id == first.document_id for source in result.sources)


def test_partial_indexing_failure_and_retry(
    integration_pipeline,
    tmp_path,
    monkeypatch,
):

    pipeline, repository, client = integration_pipeline

    paper_a = create_test_document(
        tmp_path / "ready.pdf",
        [
            "Ready document, first chunk.",
            "Ready document, second chunk.",
        ],
    )

    paper_b = create_test_document(
        tmp_path / "failed.pdf",
        [
            "Failed document, first chunk.",
            "Failed document, second chunk.",
        ],
    )

    ready = pipeline.ingest(paper_a)

    assert isinstance(ready, IngestionResult)

    real_index = ingestion.index_chunks

    def partial_failure(chunks):

        # Actually write one vector before failing.
        real_index(chunks[:1])

        raise RuntimeError("Simulated partial indexing failure")

    monkeypatch.setattr(
        ingestion,
        "index_chunks",
        partial_failure,
    )

    failed = pipeline.ingest(paper_b)

    assert isinstance(failed, IngestionFailure)
    assert failed.error_code == "INDEXING_FAILED"

    assert (
        client.count(
            collection_name=vectorstore.QDRANT_COLLECTION,
            exact=True,
        ).count
        == 3
    )

    # Failed documents must not be searchable.
    result = pipeline.ask("What does this document describe?")

    assert isinstance(result, QueryResult)
    assert result.sources

    assert all(source.document_id == ready.document_id for source in result.sources)

    restricted = pipeline.ask(
        "What does this document describe?",
        document_ids=[failed.document_id],
    )

    assert isinstance(restricted, QueryFailure)
    assert restricted.error_code == "DOCUMENT_NOT_READY"

    # Restore the actual indexing implementation.
    monkeypatch.setattr(
        ingestion,
        "index_chunks",
        real_index,
    )

    recovered = pipeline.ingest(
        paper_b,
        retry_failed=True,
    )

    assert isinstance(recovered, IngestionResult)
    assert recovered.status == DocumentStatus.READY

    assert recovered.document_id == failed.document_id

    record = repository.find_by_id(recovered.document_id)

    assert record is not None
    assert record.status == DocumentStatus.READY
    assert record.stage == PipelineStage.COMPLETE
    assert record.error_code is None

    assert (
        client.count(
            collection_name=vectorstore.QDRANT_COLLECTION,
            exact=True,
        ).count
        == 4
    )


def test_query_without_documents(
    integration_pipeline,
):

    pipeline, _, _ = integration_pipeline

    result = pipeline.ask("What is RAG?")

    assert isinstance(result, QueryFailure)
    assert result.error_code == "NO_READY_DOCUMENTS"


def test_invalid_document(
    integration_pipeline,
    tmp_path,
):

    pipeline, _, _ = integration_pipeline

    result = pipeline.ingest(tmp_path / "missing.pdf")

    assert isinstance(result, IngestionFailure)
    assert result.error_code == "DOCUMENT_VALIDATION_ERROR"
