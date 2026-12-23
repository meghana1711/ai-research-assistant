import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID

from ai_research_assistant.core.config import (
    DOCUMENT_DB_PATH,
)
from ai_research_assistant.models.document import (
    DocumentRecord,
    DocumentStatus,
    PipelineStage,
    utc_now,
)


class DocumentRepository:
    """
    Persistent storage for document metadata.

    SQLite is used for local development.
    The repository abstraction allows us to replace
    SQLite with PostgreSQL later without changing
    the ingestion pipeline.
    """

    def __init__(
        self,
        database_path: str | Path | None = None,
    ):
        self.database_path = Path(
            database_path if database_path is not None else DOCUMENT_DB_PATH
        )

        self.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._create_table()

    @contextmanager
    def _connect(
        self,
    ) -> Iterator[sqlite3.Connection]:

        connection = sqlite3.connect(
            self.database_path,
            timeout=30.0,
            autocommit=False,
        )

        connection.row_factory = sqlite3.Row

        try:
            with connection:
                yield connection

        finally:
            connection.close()

    def _create_table(self) -> None:
        """
        Create the documents table if it does not
        already exist.
        """

        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    content_hash TEXT UNIQUE NOT NULL,
                    file_name TEXT NOT NULL,
                    media_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    parser_version TEXT NOT NULL,
                    chunking_version TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    error_code TEXT,
                    error_message TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

    def save(
        self,
        document: DocumentRecord,
    ) -> None:
        """
        Insert a new document record.
        """

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO documents (
                    id,
                    content_hash,
                    file_name,
                    media_type,
                    size_bytes,
                    status,
                    stage,
                    chunk_count,
                    parser_version,
                    chunking_version,
                    embedding_model,
                    error_code,
                    error_message,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(document.id),
                    document.content_hash,
                    document.file_name,
                    document.media_type,
                    document.size_bytes,
                    document.status.value,
                    document.stage.value,
                    document.chunk_count,
                    document.parser_version,
                    document.chunking_version,
                    document.embedding_model,
                    document.error_code,
                    document.error_message,
                    document.created_at.isoformat(),
                    document.updated_at.isoformat(),
                ),
            )

    def update(
        self,
        document: DocumentRecord,
    ) -> None:
        """
        Update an existing document record.

        Used when the ingestion pipeline moves through
        stages such as parsing, indexing, completion,
        or failure.
        """

        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE documents
                SET
                    content_hash = ?,
                    file_name = ?,
                    media_type = ?,
                    size_bytes = ?,
                    status = ?,
                    stage = ?,
                    chunk_count = ?,
                    parser_version = ?,
                    chunking_version = ?,
                    embedding_model = ?,
                    error_code = ?,
                    error_message = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    document.content_hash,
                    document.file_name,
                    document.media_type,
                    document.size_bytes,
                    document.status.value,
                    document.stage.value,
                    document.chunk_count,
                    document.parser_version,
                    document.chunking_version,
                    document.embedding_model,
                    document.error_code,
                    document.error_message,
                    document.updated_at.isoformat(),
                    str(document.id),
                ),
            )

            if cursor.rowcount == 0:
                raise KeyError(f"Document not found: {document.id}")

    def claim_failed(
        self,
        document: DocumentRecord,
    ) -> bool:
        """
        Atomically claim a failed document for retry.

        Only a document currently marked FAILED
        can transition to PROCESSING through this method.
        """

        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE documents
                SET
                    status = ?,
                    stage = ?,
                    file_name = ?,
                    size_bytes = ?,
                    parser_version = ?,
                    chunking_version = ?,
                    embedding_model = ?,
                    chunk_count = 0,
                    error_code = NULL,
                    error_message = NULL,
                    updated_at = ?
                WHERE id = ?
                AND status = ?
                """,
                (
                    DocumentStatus.PROCESSING.value,
                    PipelineStage.PARSING.value,
                    document.file_name,
                    document.size_bytes,
                    document.parser_version,
                    document.chunking_version,
                    document.embedding_model,
                    document.updated_at.isoformat(),
                    str(document.id),
                    DocumentStatus.FAILED.value,
                ),
            )

            return cursor.rowcount == 1

    def find_by_hash(
        self,
        content_hash: str,
    ) -> DocumentRecord | None:
        """
        Find a document using its SHA-256 content hash.

        This is used to prevent duplicate ingestion.
        """

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM documents
                WHERE content_hash = ?
                """,
                (content_hash,),
            ).fetchone()

        if row is None:
            return None

        return self._row_to_document(row)

    def find_by_id(
        self,
        document_id: UUID,
    ) -> DocumentRecord | None:
        """
        Find a document by its application ID.
        """

        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM documents
                WHERE id = ?
                """,
                (str(document_id),),
            ).fetchone()

        if row is None:
            return None

        return self._row_to_document(row)

    def _row_to_document(
        self,
        row: sqlite3.Row,
    ) -> DocumentRecord:
        """
        Convert a SQLite row into the application's
        DocumentRecord model.
        """

        return DocumentRecord(
            id=UUID(row["id"]),
            content_hash=row["content_hash"],
            file_name=row["file_name"],
            media_type=row["media_type"],
            size_bytes=row["size_bytes"],
            status=DocumentStatus(row["status"]),
            stage=PipelineStage(row["stage"]),
            chunk_count=row["chunk_count"],
            parser_version=row["parser_version"],
            chunking_version=row["chunking_version"],
            embedding_model=row["embedding_model"],
            error_code=row["error_code"],
            error_message=row["error_message"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_ready_ids(self) -> list[UUID]:
        """
        Return IDs of successfully indexed documents.
        """

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id
                FROM documents
                WHERE status = ?
                AND stage = ?
                AND chunk_count > 0
                ORDER BY id
                """,
                (
                    DocumentStatus.READY.value,
                    PipelineStage.COMPLETE.value,
                ),
            ).fetchall()

        return [UUID(row["id"]) for row in rows]

    def mark_interrupted(
        self,
        document_id: UUID,
    ) -> bool:
        """
        Mark an interrupted ingestion attempt as FAILED.

        Only use after confirming the ingestion process
        is no longer running.
        """

        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE documents
                SET
                    status = ?,
                    chunk_count = 0,
                    error_code = ?,
                    error_message = ?,
                    updated_at = ?
                WHERE id = ?
                AND status = ?
                """,
                (
                    DocumentStatus.FAILED.value,
                    "INGESTION_INTERRUPTED",
                    "Previous ingestion process was interrupted.",
                    utc_now().isoformat(),
                    str(document_id),
                    DocumentStatus.PROCESSING.value,
                ),
            )

            return cursor.rowcount == 1
