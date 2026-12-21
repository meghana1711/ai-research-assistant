from pathlib import Path


class DocumentValidationError(ValueError):
    pass


def validate_document(
    file_path: str | Path,
) -> Path:
    """
    Validate a document before processing.

    Currently supports PDF files only.
    """

    path = Path(file_path)

    if not path.exists():
        raise DocumentValidationError(
            f"Document does not exist: {path}"
        )

    if not path.is_file():
        raise DocumentValidationError(
            f"Document path is not a file: {path}"
        )

    if path.suffix.lower() != ".pdf":
        raise DocumentValidationError(
            "Only PDF documents are currently supported."
        )

    if path.stat().st_size == 0:
        raise DocumentValidationError(
            "Document is empty."
        )

    return path