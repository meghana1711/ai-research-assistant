from uuid import UUID

from pydantic import (
    BaseModel,
    Field,
)


class SourceReference(BaseModel):
    citation_id: int = Field(
        ge=1,
    )

    document_id: UUID | None = None
    chunk_id: UUID | None = None

    file_name: str | None = None

    page_numbers: list[int] = Field(
        default_factory=list,
    )

    section: str | None = None

    headings: list[str] = Field(
        default_factory=list,
    )


class QueryResult(BaseModel):
    question: str = Field(
        min_length=1,
    )

    answer: str

    sources: list[SourceReference] = Field(
        default_factory=list,
    )


class QueryFailure(BaseModel):
    question: str
    error_code: str
    error_message: str
