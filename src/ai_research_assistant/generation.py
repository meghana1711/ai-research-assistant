from functools import lru_cache

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_ollama import ChatOllama

from ai_research_assistant.core.config import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
)


SYSTEM_PROMPT = """
You are an AI research assistant.

Answer the user's question using ONLY the supplied
research-paper context.

Rules:
- Do not use outside knowledge.
- Do not invent information.
- If the context is insufficient, say:
  "The provided research context does not contain enough information to answer this question."
- Cite supporting context using [1], [2], etc.
- Prefer concise technical answers.
- Preserve important numbers, methods, datasets,
  model names, and findings when relevant.
- Do not cite sources that do not support the answer.
"""


prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            SYSTEM_PROMPT,
        ),
        (
            "human",
            """
RESEARCH CONTEXT

{context}

QUESTION

{question}

ANSWER
""",
        ),
    ]
)


@lru_cache(maxsize=1)
def get_generation_chain() -> Runnable:
    """
    Lazily initialize and cache the generation chain.

    The Ollama client and generation chain are created
    only when answer generation is first requested.
    """

    llm = ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_BASE_URL,
        temperature=0,
    )

    return prompt | llm | StrOutputParser()


def format_context(
    documents: list[Document],
) -> str:
    """
    Convert retrieved documents into numbered
    context blocks for citation-aware generation.
    """

    context_parts: list[str] = []

    for index, document in enumerate(
        documents,
        start=1,
    ):
        metadata = document.metadata

        file_name = metadata.get(
            "file_name",
            metadata.get(
                "source",
                "Unknown document",
            ),
        )

        page_numbers = metadata.get(
            "page_numbers",
            [],
        )

        section = metadata.get("section")

        heading_text = (
            f"Section: {section}\n"
            if section
            else ""
        )

        page_text = (
            f"Pages: {page_numbers}\n"
            if page_numbers
            else ""
        )

        context_parts.append(
            (
                f"[{index}]\n"
                f"Document: {file_name}\n"
                f"{heading_text}"
                f"{page_text}"
                f"\n"
                f"{document.page_content}"
            )
        )

    return "\n\n".join(context_parts)


def generate_answer(
    question: str,
    documents: list[Document],
) -> str:
    """
    Generate an answer using only the supplied
    research-paper evidence.
    """

    question = question.strip()

    if not question:
        raise ValueError(
            "Question cannot be empty."
        )

    if not documents:
        return (
            "The provided research context does not "
            "contain enough information to answer "
            "this question."
        )

    context = format_context(documents)

    answer = get_generation_chain().invoke(
        {
            "question": question,
            "context": context,
        }
    )

    return answer.strip()