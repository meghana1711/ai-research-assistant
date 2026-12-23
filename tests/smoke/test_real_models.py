import os
from pathlib import Path

import pytest

from ai_research_assistant.models.document import (
    DocumentStatus,
    IngestionResult,
)
from ai_research_assistant.models.query import QueryResult


@pytest.mark.smoke
def test_real_model_pipeline(isolated_pipeline):

    if os.getenv("RUN_REAL_MODELS") != "1":
        pytest.skip("Real-model tests are disabled.")

    pipeline, _, _ = isolated_pipeline

    pdf = Path(
        os.getenv(
            "SMOKE_PDF",
            "data/raw/2005.11401v4.pdf",
        )
    )

    assert pdf.is_file(), f"Missing test PDF: {pdf}"

    ingestion_result = pipeline.ingest(pdf)

    assert isinstance(
        ingestion_result,
        IngestionResult,
    )

    assert ingestion_result.status == DocumentStatus.READY
    assert ingestion_result.chunk_count > 0

    query_result = pipeline.ask(
        question="What is the main contribution of this paper?",
        document_ids=[
            ingestion_result.document_id,
        ],
    )

    assert isinstance(
        query_result,
        QueryResult,
    )

    assert query_result.answer.strip()
    assert query_result.sources
