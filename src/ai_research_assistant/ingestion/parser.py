from functools import lru_cache
from pathlib import Path

from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import (
    HuggingFaceTokenizer,
)
from langchain_core.documents import Document
from langchain_docling import DoclingLoader
from langchain_docling.loader import ExportType
from transformers import AutoTokenizer

from ai_research_assistant.core.config import (
    CHUNK_MAX_TOKENS,
    EMBEDDING_MODEL,
)


@lru_cache(maxsize=1)
def get_chunker() -> HybridChunker:

    hf_tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)

    tokenizer = HuggingFaceTokenizer(
        tokenizer=hf_tokenizer,
        max_tokens=CHUNK_MAX_TOKENS,
    )

    return HybridChunker(
        tokenizer=tokenizer,
        merge_peers=True,
    )


def parse_document(
    file_path: str | Path,
) -> list[Document]:
    """
    Parse and chunk a document using Docling.

    Validation is handled before this function is called.
    This function is responsible only for converting
    a document into LangChain Document chunks.
    """

    path = Path(file_path)

    loader = DoclingLoader(
        file_path=[str(path)],
        export_type=ExportType.DOC_CHUNKS,
        chunker=get_chunker(),
    )

    return loader.load()
