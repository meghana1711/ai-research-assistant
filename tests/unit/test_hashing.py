from ai_research_assistant.ingestion.hashing import (
    calculate_file_hash,
)


def test_same_content_has_same_hash(
    tmp_path,
):
    first = tmp_path / "first.pdf"
    second = tmp_path / "second.pdf"

    first.write_bytes(b"same content")
    second.write_bytes(b"same content")

    assert (
        calculate_file_hash(first)
        == calculate_file_hash(second)
    )


def test_different_content_has_different_hash(
    tmp_path,
):
    first = tmp_path / "first.pdf"
    second = tmp_path / "second.pdf"

    first.write_bytes(b"paper one")
    second.write_bytes(b"paper two")

    assert (
        calculate_file_hash(first)
        != calculate_file_hash(second)
    )