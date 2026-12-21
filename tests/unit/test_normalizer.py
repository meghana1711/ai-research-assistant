from uuid import uuid4

from langchain_core.documents import Document

from ai_research_assistant.ingestion.normalizer import (
    extract_page_numbers,
    normalize_chunks,
)


def test_extract_page_numbers():
    document = Document(
        page_content="Example text",
        metadata={
            "dl_meta": {
                "doc_items": [
                    {
                        "prov": [
                            {"page_no": 2},
                            {"page_no": 3},
                        ]
                    },
                    {
                        "prov": [
                            {"page_no": 3},
                            {"page_no": 4},
                        ]
                    },
                ]
            }
        },
    )

    pages = extract_page_numbers(
        document
    )

    assert pages == [2, 3, 4]


def test_extract_page_numbers_when_missing():
    document = Document(
        page_content="Example text",
        metadata={},
    )

    pages = extract_page_numbers(
        document
    )

    assert pages == []


def test_normalize_chunks():
    document_id = uuid4()

    documents = [
        Document(
            page_content="First chunk",
            metadata={
                "source": "paper.pdf",
                "dl_meta": {
                    "headings": [
                        "Methods",
                        "Training",
                    ],
                    "doc_items": [
                        {
                            "prov": [
                                {"page_no": 5}
                            ]
                        }
                    ],
                },
            },
        ),
        Document(
            page_content="Second chunk",
            metadata={
                "source": "paper.pdf",
                "dl_meta": {
                    "headings": [
                        "Results"
                    ],
                    "doc_items": [
                        {
                            "prov": [
                                {"page_no": 7}
                            ]
                        }
                    ],
                },
            },
        ),
    ]

    chunks = normalize_chunks(
        documents=documents,
        document_id=document_id,
    )

    assert len(chunks) == 2

    first = chunks[0]
    second = chunks[1]

    assert first.document_id == document_id
    assert first.chunk_index == 0
    assert first.text == "First chunk"
    assert first.page_numbers == [5]
    assert first.section == "Training"
    assert first.headings == [
        "Methods",
        "Training",
    ]
    assert first.metadata["source"] == "paper.pdf"

    assert second.document_id == document_id
    assert second.chunk_index == 1
    assert second.text == "Second chunk"
    assert second.page_numbers == [7]
    assert second.section == "Results"


def test_normalize_chunk_without_headings():
    document_id = uuid4()

    documents = [
        Document(
            page_content="No heading chunk",
            metadata={
                "source": "paper.pdf",
                "dl_meta": {},
            },
        )
    ]

    chunks = normalize_chunks(
        documents=documents,
        document_id=document_id,
    )

    chunk = chunks[0]

    assert chunk.section is None
    assert chunk.headings == []
    assert chunk.page_numbers == []


def test_normalized_chunks_have_unique_ids():
    document_id = uuid4()

    documents = [
        Document(
            page_content="Chunk one",
            metadata={},
        ),
        Document(
            page_content="Chunk two",
            metadata={},
        ),
    ]

    chunks = normalize_chunks(
        documents=documents,
        document_id=document_id,
    )

    assert chunks[0].id != chunks[1].id