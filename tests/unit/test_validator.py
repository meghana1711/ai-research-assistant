from pathlib import Path

import pytest

from ai_research_assistant.ingestion.validator import (
    DocumentValidationError,
    validate_document,
)


def test_missing_document_fails():
    with pytest.raises(DocumentValidationError):
        validate_document(
            "does_not_exist.pdf"
        )


def test_non_pdf_fails(
    tmp_path: Path,
):
    file_path = tmp_path / "test.txt"
    file_path.write_text("hello")

    with pytest.raises(DocumentValidationError):
        validate_document(
            file_path
        )


def test_empty_pdf_fails(
    tmp_path: Path,
):
    file_path = tmp_path / "empty.pdf"
    file_path.touch()

    with pytest.raises(DocumentValidationError):
        validate_document(
            file_path
        )