from functools import lru_cache

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from ai_research_assistant.core.config import (
    RERANKER_MODEL,
    RETRIEVAL_TOP_K,
)


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    return CrossEncoder(RERANKER_MODEL)


def rerank(
    question: str,
    documents: list[Document],
    k: int = RETRIEVAL_TOP_K,
) -> list[Document]:

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if not documents:
        return []

    pairs = [
        [question, document.page_content]
        for document in documents
    ]

    scores = get_reranker().predict(pairs)

    ranked = sorted(
        zip(documents, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )

    return [
        document
        for document, _ in ranked[:k]
    ]