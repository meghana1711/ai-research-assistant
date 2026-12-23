from ai_research_assistant.pipeline.ingestion import (
    ingest_document,
)


FILE_PATH = "data/raw/2005.11401v4.pdf"


def main():
    result = ingest_document(
        FILE_PATH
    )

    print(result.model_dump_json(
        indent=2
    ))


if __name__ == "__main__":
    main()