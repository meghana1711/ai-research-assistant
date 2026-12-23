from pathlib import Path
from uuid import UUID

from ai_research_assistant.core.config import (
    RETRIEVAL_FETCH_K,
    RETRIEVAL_TOP_K,
)
from ai_research_assistant.models.document import (
    IngestionFailure,
    IngestionResult,
)
from ai_research_assistant.models.query import (
    QueryFailure,
    QueryResult,
)
from ai_research_assistant.pipeline.ingestion import (
    ingest_document,
)
from ai_research_assistant.pipeline.query import (
    answer_question,
)


class ResearchAssistantPipeline:
    def ingest(
        self,
        file_path: str | Path,
        *,
        retry_failed: bool = False,
    ) -> IngestionResult | IngestionFailure:

        return ingest_document(
            file_path=file_path,
            retry_failed=retry_failed,
        )

    def ask(
        self,
        question: str,
        document_ids: list[UUID] | None = None,
        fetch_k: int = RETRIEVAL_FETCH_K,
        k: int = RETRIEVAL_TOP_K,
    ) -> QueryResult | QueryFailure:

        return answer_question(
            question=question,
            document_ids=document_ids,
            fetch_k=fetch_k,
            k=k,
        )
