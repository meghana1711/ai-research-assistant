import argparse
from uuid import UUID

from ai_research_assistant.repositories.document_repository import (
    DocumentRepository,
)


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Recover an interrupted ingestion attempt."
    )

    parser.add_argument(
        "document_id",
        type=UUID,
    )

    parser.add_argument(
        "--confirm-stopped",
        action="store_true",
        help="Confirm that no ingestion process is running.",
    )

    args = parser.parse_args()

    if not args.confirm_stopped:
        parser.error(
            "Stop all ingestion processes before recovery and supply --confirm-stopped."
        )

    repository = DocumentRepository()

    recovered = repository.mark_interrupted(args.document_id)

    if not recovered:
        raise SystemExit("Document not found or document is not PROCESSING.")

    print(f"Document {args.document_id} marked as FAILED.")

    print("The document can now be ingested with retry_failed=True.")


if __name__ == "__main__":
    main()
