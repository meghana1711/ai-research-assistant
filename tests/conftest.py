import pytest
from qdrant_client import QdrantClient

from ai_research_assistant import vectorstore
from ai_research_assistant.pipeline import (
    ResearchAssistantPipeline,
    ingestion,
    query,
)
from ai_research_assistant.repositories.document_repository import (
    DocumentRepository,
)


@pytest.fixture
def isolated_pipeline(tmp_path, monkeypatch):

    repository = DocumentRepository(tmp_path / "documents.db")

    client = QdrantClient(path=str(tmp_path / "qdrant"))

    monkeypatch.setattr(
        ingestion,
        "DocumentRepository",
        lambda: repository,
    )

    monkeypatch.setattr(
        query,
        "DocumentRepository",
        lambda: repository,
    )

    monkeypatch.setattr(
        vectorstore,
        "get_qdrant_client",
        lambda: client,
    )

    monkeypatch.setattr(
        vectorstore,
        "QDRANT_COLLECTION",
        "test_collection",
    )

    try:
        yield ResearchAssistantPipeline(), repository, client

    finally:
        client.close()
