from pathlib import Path

from ai_research_assistant.models.document import (
    IngestionResult,
)
from ai_research_assistant.models.query import (
    QueryResult,
)
from ai_research_assistant.pipeline import (
    ResearchAssistantPipeline,
)


PAPER_A = Path(
    "data/raw/2005.11401v4.pdf"
)

PAPER_B = Path(
    "data/raw/2510.09244v1.pdf"
)


def main() -> None:
    pipeline = ResearchAssistantPipeline()

    print("\n--- INGEST PAPER A ---")

    result_a = pipeline.ingest(
        PAPER_A
    )

    print(
        result_a.model_dump_json(
            indent=2
        )
    )

    if not isinstance(
        result_a,
        IngestionResult,
    ):
        print("Paper A ingestion failed.")
        return

    print("\n--- INGEST PAPER B ---")

    result_b = pipeline.ingest(
        PAPER_B
    )

    print(
        result_b.model_dump_json(
            indent=2
        )
    )

    if not isinstance(
        result_b,
        IngestionResult,
    ):
        print("Paper B ingestion failed.")
        return

    print("\n--- QUERY ONLY PAPER A ---")

    query_result = pipeline.ask(
        question=(
            "What are the two main components "
            "of the RAG model?"
        ),
        document_ids=[
            result_a.document_id
        ],
    )

    print(
        query_result.model_dump_json(
            indent=2
        )
    )

    if not isinstance(
        query_result,
        QueryResult,
    ):
        print("Query failed.")
        return

    print("\n--- FILTER CHECK ---")

    wrong_sources = []

    for source in query_result.sources:
        print(
            "Source:",
            source.document_id,
            source.file_name,
        )

        if (
            source.document_id
            != result_a.document_id
        ):
            wrong_sources.append(
                source
            )

    if wrong_sources:
        print(
            "\n❌ FILTER FAILED"
        )

        print(
            "Some returned sources belong "
            "to a different document."
        )

    else:
        print(
            "\n✅ FILTER PASSED"
        )

        print(
            "Every returned source belongs "
            "to Paper A."
        )


if __name__ == "__main__":
    main()