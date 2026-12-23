from uuid import uuid4

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient

from ai_research_assistant import vectorstore
from ai_research_assistant.ingestion.normalizer import (
    normalize_chunks,
)


class TestEmbeddings(Embeddings):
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


def test_idempotent_indexing(monkeypatch):

    client = QdrantClient(":memory:")

    monkeypatch.setattr(
        vectorstore,
        "get_qdrant_client",
        lambda: client,
    )

    monkeypatch.setattr(
        vectorstore,
        "get_embeddings",
        lambda: TestEmbeddings(),
    )

    try:
        document_id = uuid4()

        documents = [
            Document(page_content="Introduction"),
            Document(page_content="Methodology"),
        ]

        first_chunks = normalize_chunks(
            documents,
            document_id,
        )

        second_chunks = normalize_chunks(
            documents,
            document_id,
        )

        first_ids = vectorstore.index_chunks(first_chunks)

        second_ids = vectorstore.index_chunks(second_chunks)

        assert first_ids == second_ids

        count = client.count(
            collection_name=vectorstore.QDRANT_COLLECTION,
            exact=True,
        ).count

        assert count == 2

        # Index a different document.
        another_document = uuid4()

        other_chunks = normalize_chunks(
            documents,
            another_document,
        )

        vectorstore.index_chunks(other_chunks)

        count = client.count(
            collection_name=vectorstore.QDRANT_COLLECTION,
            exact=True,
        ).count

        assert count == 4

        # Delete only the first document.
        vectorstore.delete_document_chunks(document_id)

        count = client.count(
            collection_name=vectorstore.QDRANT_COLLECTION,
            exact=True,
        ).count

        assert count == 2

    finally:
        client.close()
