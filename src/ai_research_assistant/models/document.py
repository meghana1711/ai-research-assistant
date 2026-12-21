from datetime import datetime, timezone
from enum import StrEnum
from typing import Any
from uuid import UUID

from pydantic import (
    BaseModel,
    Field,
)

def utc_now() -> datetime:
    return datetime.now(
        timezone.utc
    )

class DocumentStatus(StrEnum):
    """
    Persistent lifecycle state of a document.
    """
    UPLOADED = "uploaded"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"

class PipelineStage(StrEnum):
    """
    Current ingestion stage.
    Kept separate from DocumentStatus so that we can
    distinguish overall state from processing progress.
    """
    UPLOAD = "upload"
    VALIDATION = "validation"
    PARSING = "parsing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXING = "indexing"
    COMPLETE = "complete"

class DocumentRecord(BaseModel):
    """
    Application-level representation of an uploaded paper.
    Later this will map closely to our PostgreSQL model.
    """

    id: UUID
    content_hash: str = Field(
        min_length=64,
        max_length=64,
    )
    file_name: str
    media_type: str = "application/pdf"
    size_bytes: int = Field(
        ge=0,
    )
    status: DocumentStatus = (
        DocumentStatus.UPLOADED
    )
    stage: PipelineStage = (
        PipelineStage.UPLOAD
    )
    chunk_count: int = Field(
        default=0,
        ge=0,
    )
    parser_version: str
    chunking_version: str
    embedding_model: str
    error_code: str | None = None
    error_message: str | None = None

    created_at: datetime = Field(
        default_factory=utc_now,
    )

    updated_at: datetime = Field(
        default_factory=utc_now,
    )

class DocumentChunk(BaseModel):
    """
    Normalized chunk that is independent of Docling
    and independent of Qdrant.
    This becomes the contract between ingestion and
    vector storage.
    """
    id: UUID
    document_id: UUID
    chunk_index: int = Field(
        ge=0,
    )
    text: str = Field(
        min_length=1,
    )

    page_numbers: list[int] = Field(
        default_factory=list,
    )

    section: str | None = None

    headings: list[str] = Field(
        default_factory=list,
    )

    metadata: dict[str, Any] = Field(
        default_factory=dict,
    )


class IngestionResult(BaseModel):
    """
    Result returned when document ingestion finishes.
    """
    document_id: UUID
    file_name: str
    status: DocumentStatus
    stage: PipelineStage
    chunk_count: int = Field(
        ge=0,
    )

class IngestionFailure(BaseModel):
    document_id: UUID
    status: DocumentStatus = (
        DocumentStatus.FAILED
    )
    stage: PipelineStage
    error_code: str
    error_message: str