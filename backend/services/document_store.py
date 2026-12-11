import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from backend.schemas import UploadedDocument


class DocumentStore:
    def __init__(self, database_path: Path):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_documents_session ON documents(session_id)"
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.database_path, timeout=30)
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def create_document(self, doc_id: str, session_id: str, file_name: str) -> None:
        now = self._now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO documents (doc_id, session_id, file_name, status, created_at, updated_at)
                VALUES (?, ?, ?, 'processing', ?, ?)
                """,
                (doc_id, session_id, file_name, now, now),
            )

    def update_status(
        self, doc_id: str, status: str, chunk_count: int = 0, error: str | None = None
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE documents
                SET status = ?, chunk_count = ?, error = ?, updated_at = ?
                WHERE doc_id = ?
                """,
                (status, chunk_count, error, self._now(), doc_id),
            )

    def list_documents(self, session_id: str) -> list[UploadedDocument]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT doc_id, file_name, status, chunk_count, error
                FROM documents WHERE session_id = ? ORDER BY created_at DESC
                """,
                (session_id,),
            ).fetchall()
        return [
            UploadedDocument(
                doc_id=row[0],
                file_name=row[1],
                status=row[2],
                chunk_count=row[3],
                error=row[4],
            )
            for row in rows
        ]

    def get_document(self, doc_id: str, session_id: str) -> tuple[str, str] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT doc_id, file_name FROM documents WHERE doc_id = ? AND session_id = ?",
                (doc_id, session_id),
            ).fetchone()
        return (row[0], row[1]) if row else None

    def get_document_record(
        self, doc_id: str, session_id: str
    ) -> UploadedDocument | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT doc_id, file_name, status, chunk_count, error
                FROM documents WHERE doc_id = ? AND session_id = ?
                """,
                (doc_id, session_id),
            ).fetchone()
        if row is None:
            return None
        return UploadedDocument(
            doc_id=row[0],
            file_name=row[1],
            status=row[2],
            chunk_count=row[3],
            error=row[4],
        )

    def delete_document(self, doc_id: str, session_id: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM documents WHERE doc_id = ? AND session_id = ?",
                (doc_id, session_id),
            )
