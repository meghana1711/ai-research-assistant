from ai_research_assistant.models.document import (
    IngestionResult,
)
from ai_research_assistant.models.query import (
    QueryResult,
)
from ai_research_assistant.pipeline import (
    ResearchAssistantPipeline,
)


FILE_PATH = "data/raw/2005.11401v4.pdf"


def main() -> None:
    pipeline = ResearchAssistantPipeline()

    print("\n--- INGESTION ---\n")

    ingestion_result = pipeline.ingest(
        FILE_PATH
    )

    print(
        ingestion_result.model_dump_json(
            indent=2
        )
    )

    if not isinstance(
        ingestion_result,
        IngestionResult,
    ):
        print(
            "\nIngestion failed. "
            "Query pipeline will not run."
        )
        return

    print("\n--- QUERY ---\n")

    question = input(
        "Ask a question: "
    ).strip()

    query_result = pipeline.ask(
        question=question,
        document_ids=[
            ingestion_result.document_id
        ],
    )

    print(
        "\n"
        + query_result.model_dump_json(
            indent=2
        )
    )

    if not isinstance(
        query_result,
        QueryResult,
    ):
        print(
            "\nQuery failed."
        )


if __name__ == "__main__":
    main()