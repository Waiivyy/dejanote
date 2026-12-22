"""The index: one SQLite file holding every chunk and its embedding.

Embeddings are stored as little-endian float32 blobs next to the chunk text and
its location, so the whole index is a single portable file that the Python
standard library can read.
"""

from __future__ import annotations

import json
import os
import sqlite3
import stat
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dejanote.chunking import CHUNKER_VERSION, Chunk

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS files (
    id           INTEGER PRIMARY KEY,
    path         TEXT NOT NULL UNIQUE,
    content_hash TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id         INTEGER PRIMARY KEY,
    file_id    INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    headings   TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line   INTEGER NOT NULL,
    text       TEXT NOT NULL,
    embedding  BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_by_file ON chunks(file_id);
"""

_FLOAT32 = np.dtype("<f4")

# Chunk ids looked up per statement: well under the 999 parameters that SQLite
# builds older than 3.32, still found on some Linux systems, allow in one statement.
_IDS_PER_QUERY = 500


def _keep_private(path: Path) -> None:
    """Let only the owner open the index, since it holds the text of every note.

    A new index file is created that way before SQLite writes anything into it,
    and one that earlier versions left readable by others is tightened. SQLite
    gives its journal files the same permissions as the index.
    """
    path = path.resolve()  # through a link, so that a new index is private where it really is
    with suppress(FileExistsError):
        os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    with suppress(OSError):  # another account's index, or a drive without permissions to change: read it as it is
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & 0o077:
            path.chmod(mode & 0o700)
    if getattr(os, "geteuid", lambda: -1)() == 0:
        with suppress(OSError):
            _leave_to_user(path)


def _leave_to_user(path: Path) -> None:
    """Give an index that root owns to the owner of its folder, who ran dejanote with sudo and could not open it.

    Users can put anything in their own folder, so this never touches a file
    behind a link or one that has a second name elsewhere.
    """
    index = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        file, folder = os.fstat(index), path.parent.stat()
        if file.st_uid == 0 and file.st_nlink == 1:
            os.fchown(index, folder.st_uid, folder.st_gid)
    finally:
        os.close(index)


@dataclass(frozen=True)
class IndexedChunk:
    """A chunk together with the file it came from."""

    path: str
    chunk: Chunk


class IndexMismatchError(RuntimeError):
    """The index on disk was built with a different model, chunker or format."""


class Store:
    """Open (or create) the index for one model and chunker version.

    An index built for anything else is refused, or wiped and started afresh
    when rebuild_if_incompatible is set, which is what indexing wants: its
    vectors or chunks would be useless with the current model and rules.
    """

    def __init__(
        self,
        path: Path,
        model_id: str,
        dimension: int,
        *,
        chunker_version: int = CHUNKER_VERSION,
        rebuild_if_incompatible: bool = False,
    ):
        self.path = path
        self.dimension = dimension
        self.rebuilt = False
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        _keep_private(path)
        self._db = sqlite3.connect(path)
        try:
            self._db.execute("PRAGMA foreign_keys = ON")
            self._db.execute("PRAGMA secure_delete = ON")  # removed notes are overwritten, not left in free pages
            self._db.executescript(_SCHEMA)
            self._check_meta(model_id, dimension, chunker_version, rebuild_if_incompatible)
            if rebuild_if_incompatible:  # indexing, that is: a search leaves the file as it is
                self._clear_out_removed_text()
        except BaseException:
            self._db.close()
            raise

    def _check_meta(self, model_id: str, dimension: int, chunker_version: int, rebuild: bool) -> None:
        expected = {
            "schema_version": str(SCHEMA_VERSION),
            "model": model_id,
            "dimension": str(dimension),
            "chunker": str(chunker_version),
        }
        stored = dict(self._db.execute("SELECT key, value FROM meta"))
        if stored == expected:
            return
        if stored and not rebuild:
            raise IndexMismatchError(
                f"The index at {self.path} was built with {_describe(stored)}, "
                f"but dejanote now uses {_describe(expected)}. "
                "Run `dejanote index` on your notes to rebuild it."
            )
        with self._db:
            self._db.execute("DELETE FROM files")  # their chunks go with them
            self._db.execute("DELETE FROM meta")
            self._db.executemany("INSERT INTO meta (key, value) VALUES (?, ?)", expected.items())
        self.rebuilt = bool(stored)

    def _clear_out_removed_text(self) -> None:
        """Rewrite the file once, if earlier versions may have left the text of removed notes in it.

        They did not use secure_delete, which only covers what is removed while it is on.
        """
        if self._db.execute("PRAGMA user_version").fetchone()[0]:
            return
        try:
            self._db.execute("PRAGMA temp_store = MEMORY")  # no copy of the notes in a temporary folder
            self._db.execute("VACUUM")
            self._db.execute("PRAGMA user_version = 1")
        except (sqlite3.OperationalError, MemoryError):
            pass  # in use, or no space or memory left: the next time notes are indexed will do

    def replace_file(self, path: str, content_hash: str, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        """Store a file's chunks, replacing whatever was stored for it before, in one transaction."""
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        with self._db:
            self._db.execute("DELETE FROM files WHERE path = ?", (path,))
            file_id = self._db.execute(
                "INSERT INTO files (path, content_hash) VALUES (?, ?)", (path, content_hash)
            ).lastrowid
            self._db.executemany(
                "INSERT INTO chunks (file_id, headings, start_line, end_line, text, embedding)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (file_id, json.dumps(c.headings), c.start_line, c.end_line, c.text,
                     np.asarray(v, dtype=_FLOAT32).tobytes())
                    for c, v in zip(chunks, vectors)
                ],
            )

    def remove_files(self, paths: Iterable[str]) -> None:
        with self._db:
            self._db.executemany("DELETE FROM files WHERE path = ?", [(p,) for p in paths])

    def file_hashes(self) -> dict[str, str]:
        """Content hash of every indexed file, by path."""
        return dict(self._db.execute("SELECT path, content_hash FROM files"))

    def counts(self) -> tuple[int, int]:
        """(files, chunks) in the index."""
        files = self._db.execute("SELECT COUNT(*) FROM files").fetchone()[0]
        chunks = self._db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        return files, chunks

    @contextmanager
    def reading(self) -> Iterator[None]:
        """Read in one transaction, so every read inside sees the index as the first one did.

        Chunk ids read at the start then still name the same chunks at the end:
        another process writing to the index, such as watch, commits only once
        the reading is over. So keep it short.
        """
        self._db.execute("BEGIN")
        try:
            yield
        finally:
            self._db.commit()  # does nothing if SQLite has already ended the read because of an error

    def vectors(self) -> tuple[np.ndarray, np.ndarray]:
        """Chunk ids and the matching rows of the embedding matrix."""
        rows = self._db.execute("SELECT id, embedding FROM chunks ORDER BY id").fetchall()
        ids = np.array([row[0] for row in rows], dtype=np.int64)
        matrix = np.frombuffer(b"".join(row[1] for row in rows), dtype=_FLOAT32)
        return ids, matrix.reshape(len(rows), self.dimension)

    def chunks(self, ids: Sequence[int]) -> list[IndexedChunk]:
        """The chunks with these ids, in the same order."""
        ids = [int(i) for i in ids]
        found: dict[int, IndexedChunk] = {}
        for start in range(0, len(ids), _IDS_PER_QUERY):
            part = ids[start : start + _IDS_PER_QUERY]
            rows = self._db.execute(
                "SELECT c.id, f.path, c.headings, c.start_line, c.end_line, c.text"
                " FROM chunks c JOIN files f ON f.id = c.file_id"
                f" WHERE c.id IN ({','.join('?' * len(part))})",
                part,
            )
            for row in rows:
                found[row[0]] = IndexedChunk(row[1], Chunk(row[5], tuple(json.loads(row[2])), row[3], row[4]))
        return [found[i] for i in ids]

    def snapshot(self) -> IndexSnapshot:
        """Everything search needs, copied into memory in one pass."""
        rows = self._db.execute(
            "SELECT c.id, f.path, c.headings, c.start_line, c.end_line, c.text, c.embedding"
            " FROM chunks c JOIN files f ON f.id = c.file_id ORDER BY c.id"
        ).fetchall()
        ids = np.array([row[0] for row in rows], dtype=np.int64)
        matrix = np.frombuffer(b"".join(row[6] for row in rows), dtype=_FLOAT32).reshape(len(rows), self.dimension)
        chunks = [IndexedChunk(row[1], Chunk(row[5], tuple(json.loads(row[2])), row[3], row[4])) for row in rows]
        return IndexSnapshot(ids, matrix, chunks, files=self.counts()[0])

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> Store:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


class IndexSnapshot:
    """An in-memory copy of the index that answers the same questions search asks of a Store.

    It holds no database connection, so it can be searched from any thread,
    and every search avoids the database entirely.
    """

    def __init__(self, ids: np.ndarray, matrix: np.ndarray, chunks: list[IndexedChunk], files: int):
        self._ids = ids
        self._matrix = matrix
        self._chunks = dict(zip(ids.tolist(), chunks))
        self._files = files

    @contextmanager
    def reading(self) -> Iterator[None]:
        """Nothing to hold: a snapshot never changes."""
        yield

    def vectors(self) -> tuple[np.ndarray, np.ndarray]:
        return self._ids, self._matrix

    def chunks(self, ids: Sequence[int]) -> list[IndexedChunk]:
        return [self._chunks[int(i)] for i in ids]

    def counts(self) -> tuple[int, int]:
        return self._files, len(self._ids)

    def paths(self) -> list[str]:
        """Every note that has at least one chunk, sorted."""
        return sorted({hit.path for hit in self._chunks.values()})


def _describe(meta: dict[str, str]) -> str:
    return (
        f"{meta.get('model', 'an unknown model')} "
        f"(chunker {meta.get('chunker', 'unknown')}, format {meta.get('schema_version', 'unknown')})"
    )
