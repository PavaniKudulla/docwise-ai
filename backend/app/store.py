"""Saves documents, passages and pictures in SQLite. Embeddings are in Qdrant, see vectors.py.

Each browser gets its own private workspace.
"""
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

SAMPLES = "samples"  # shared, read-only workspace


class Store:
    def __init__(self, path: str):
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode = WAL")  # questions keep working during an upload
            db.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY, workspace TEXT NOT NULL, name TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'processing', error TEXT NOT NULL DEFAULT '',
                    created TEXT DEFAULT CURRENT_TIMESTAMP);
                CREATE TABLE IF NOT EXISTS pictures (
                    id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    jpeg BLOB NOT NULL);
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    place TEXT NOT NULL, heading TEXT NOT NULL, text TEXT NOT NULL,
                    picture_id TEXT);
                CREATE TABLE IF NOT EXISTS summaries (
                    document_id TEXT PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE, text TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS chunks_by_document ON chunks(document_id);
                CREATE INDEX IF NOT EXISTS pictures_by_document ON pictures(document_id);
            """)
            # Work that was cut off by a restart cannot continue.
            db.execute("""UPDATE documents SET status = 'failed', error = 'Reading was interrupted. Upload the file again.'
                          WHERE status = 'processing'""")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def create(self, workspace: str, name: str) -> str:
        document_id = uuid.uuid4().hex
        with self.connect() as db:
            db.execute("INSERT INTO documents (id, workspace, name) VALUES (?, ?, ?)", (document_id, workspace, name))
        return document_id

    def add_chunks(self, document_id: str, chunks: list[dict], pictures: dict[str, bytes]) -> list[int]:
        """Save the passages and return their ids. The document stays hidden until set_ready."""
        with self.connect() as db:
            if not db.execute("SELECT 1 FROM documents WHERE id = ?", (document_id,)).fetchone():
                return []  # removed by the user while it was being read
            db.executemany("INSERT INTO pictures VALUES (?, ?, ?)",
                           [(key, document_id, jpeg) for key, jpeg in pictures.items()])
            return [db.execute(
                "INSERT INTO chunks (document_id, place, heading, text, picture_id) VALUES (?, ?, ?, ?, ?)",
                (document_id, c["place"], c["heading"], c["text"], c["picture_id"])).lastrowid for c in chunks]

    def set_ready(self, document_id: str) -> bool:
        with self.connect() as db:
            return db.execute("UPDATE documents SET status = 'ready' WHERE id = ?", (document_id,)).rowcount > 0

    def fail(self, document_id: str, message: str):
        with self.connect() as db:
            db.execute("UPDATE documents SET status = 'failed', error = ? WHERE id = ?", (message, document_id))
            db.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            db.execute("DELETE FROM pictures WHERE document_id = ?", (document_id,))

    def documents(self, workspace: str) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                """SELECT id, name, status, error, workspace = ? AS sample FROM documents
                   WHERE workspace IN (?, ?) ORDER BY sample, created, name""",
                (SAMPLES, workspace, SAMPLES)).fetchall()
        return [{**dict(r), "sample": bool(r["sample"])} for r in rows]

    def chunks(self, document_ids) -> list[dict]:
        """The caller must check first that these documents belong to the workspace."""
        marks = ",".join("?" * len(document_ids))
        with self.connect() as db:
            rows = db.execute(
                f"""SELECT c.id, c.document_id, c.place, c.heading, c.text, c.picture_id, d.name AS document FROM chunks c JOIN documents d ON d.id = c.document_id
                    WHERE d.id IN ({marks}) ORDER BY c.id""", tuple(document_ids)).fetchall()
        return [dict(r) for r in rows]

    def summary(self, document_id: str) -> str:
        with self.connect() as db:
            row = db.execute("SELECT text FROM summaries WHERE document_id = ?", (document_id,)).fetchone()
        return row["text"] if row else ""

    def save_summary(self, document_id: str, text: str):
        with self.connect() as db:  # saves nothing when the document was removed in the meantime
            db.execute("INSERT OR REPLACE INTO summaries SELECT id, ? FROM documents WHERE id = ?", (text, document_id))

    def ready_documents(self) -> list[str]:
        with self.connect() as db:
            return [r["id"] for r in db.execute("SELECT id FROM documents WHERE status = 'ready'")]

    def pictures_of(self, document_id: str) -> dict[str, bytes]:
        with self.connect() as db:
            return {r["id"]: r["jpeg"] for r in db.execute(
                "SELECT id, jpeg FROM pictures WHERE document_id = ?", (document_id,))}

    def picture(self, workspace: str, picture_id: str) -> bytes | None:
        with self.connect() as db:
            row = db.execute(
                """SELECT p.jpeg FROM pictures p JOIN documents d ON d.id = p.document_id
                   WHERE p.id = ? AND d.workspace IN (?, ?)""", (picture_id, workspace, SAMPLES)).fetchone()
        return row["jpeg"] if row else None

    def delete(self, workspace: str, document_id: str) -> bool:
        with self.connect() as db:
            return db.execute("DELETE FROM documents WHERE id = ? AND workspace = ?",
                              (document_id, workspace)).rowcount > 0
