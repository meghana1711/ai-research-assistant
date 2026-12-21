from uuid import UUID, uuid4

from langchain_core.documents import Document

from ai_research_assistant.models.document import (
    DocumentChunk,
)


def extract_page_numbers(
    document: Document,
) -> list[int]:
    """
    Extract page numbers from Docling metadata.
    """

    pages: set[int] = set()

    dl_meta = document.metadata.get(
        "dl_meta",
        {},
    )

    for item in dl_meta.get(
        "doc_items",
        [],
    ):
        for provenance in item.get(
            "prov",
            [],
        ):
            page_number = provenance.get(
                "page_no"
            )

            if page_number is not None:
                pages.add(page_number)

    return sorted(pages)


def normalize_chunks(
    documents: list[Document],
    document_id: UUID,
) -> list[DocumentChunk]:
    """
    Convert Docling/LangChain documents into
    application-level DocumentChunk objects.
    """

    chunks: list[DocumentChunk] = []

    for index, document in enumerate(documents):

        dl_meta = document.metadata.get(
            "dl_meta",
            {},
        )

        headings = dl_meta.get(
            "headings",
            [],
        )

        section = (
            headings[-1]
            if headings
            else None
        )

        chunk = DocumentChunk(
            id=uuid4(),
            document_id=document_id,
            chunk_index=index,
            text=document.page_content,
            page_numbers=extract_page_numbers(
                document
            ),
            section=section,
            headings=headings,
            metadata={
                "source": document.metadata.get(
                    "source"
                ),
            },
        )

        chunks.append(chunk)

    return chunks