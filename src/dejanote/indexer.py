"""Indexing pipeline: find notes, chunk them, embed the chunks, store the result."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from dejanote.chunking import Chunk, chunk_note
from dejanote.store import Store

NOTE_SUFFIXES = frozenset({".md", ".markdown", ".txt"})

# Chunks per model call. Batching across notes is faster than one call per note.
EMBED_BATCH = 256


class DocumentEmbedder(Protocol):
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...


@dataclass
class IndexReport:
    added: int = 0  # new notes, chunked, embedded and stored
    updated: int = 0  # notes whose content changed, embedded again
    unchanged: int = 0  # notes whose content hash matched, left exactly as they were
    removed: int = 0  # notes dropped from the index because they were deleted
    chunks: int = 0  # chunks embedded this run
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (path, reason)
    unreadable: list[tuple[str, str]] = field(default_factory=list)  # (folder, reason): not listed, notes kept
    changes: list[tuple[str, str]] = field(default_factory=list)  # ("added" | "updated" | "removed", path)

    @property
    def notes(self) -> int:
        """Notes from the folder that are in the index after this run."""
        return self.added + self.updated + self.unchanged


def find_notes(root: Path, unreadable: list[tuple[str, str]] | None = None) -> list[Path]:
    """Markdown and text files under root, in a stable order, skipping hidden files and folders.

    Folders that cannot be listed, root included, are added to unreadable with the reason.
    """

    def cannot_list(err: OSError) -> None:
        if unreadable is not None:
            unreadable.append((err.filename or str(root), err.strerror or str(err)))

    notes = []
    for folder, subfolders, files in os.walk(root, onerror=cannot_list):
        subfolders[:] = sorted(name for name in subfolders if not name.startswith("."))
        for name in sorted(files):
            if not name.startswith(".") and Path(name).suffix.lower() in NOTE_SUFFIXES:
                notes.append(Path(folder) / name)
    return notes


def index_folder(
    root: Path,
    store: Store,
    embedder: DocumentEmbedder,
    on_progress: Callable[[int, int, Path], None] | None = None,
) -> IndexReport:
    """Bring the index up to date with the notes under root.

    A note is only chunked and embedded when it is new or its content hash has
    changed, so a repeat run over an unchanged folder embeds nothing. Notes
    under root that were deleted or are no longer readable text are dropped;
    notes indexed from other folders are left alone. So are notes in a folder
    that cannot be listed, root included: a missing or locked folder says
    nothing about whether its notes were deleted, and a drive that comes back
    should not need its notes embedded again. If root goes away while its notes
    are being read, the run ends there.
    """
    root = root.resolve()
    report = IndexReport()
    notes = find_notes(root, report.unreadable)
    previous = {path: digest for path, digest in store.file_hashes().items() if Path(path).is_relative_to(root)}

    on_disk = {str(path) for path in notes}
    out_of_sight = [Path(folder) for folder, _ in report.unreadable]
    deleted = [
        path
        for path in previous
        if path not in on_disk and not any(Path(path).is_relative_to(folder) for folder in out_of_sight)
    ]
    store.remove_files(deleted)
    report.removed = len(deleted)
    report.changes.extend(("removed", path) for path in deleted)

    batch = _EmbeddingBatch(store, embedder, report)
    for done, path in enumerate(notes, start=1):
        data, problem = _read_note(path)
        if not problem:
            _check_note(path, data, previous.get(str(path)), batch, report)
        elif reason := _cannot_be_listed(root):
            report.unreadable = [(str(root), reason)]  # instead of any folders inside it
            break
        else:
            report.skipped.append((str(path), problem))
            if str(path) in previous:
                store.remove_files([str(path)])  # the index must only hold what is on disk now
        if on_progress:
            on_progress(done, len(notes), path)
    batch.flush()
    return report


def _read_note(path: Path) -> tuple[bytes, str | None]:
    """What a note holds and, if it cannot be indexed, the reason why."""
    try:
        str(path).encode()  # on Linux a name can be any bytes, but the index only takes valid text
        data = path.read_bytes()
    except UnicodeEncodeError:
        return b"", "name is not valid UTF-8"
    except OSError as err:
        return b"", f"unreadable ({err.strerror})"
    return data, "binary file" if b"\0" in data else None


def _cannot_be_listed(folder: Path) -> str | None:
    """The reason why folder cannot be listed, or None if it can."""
    try:
        with os.scandir(folder) as entries:
            next(entries, None)
    except OSError as err:
        return err.strerror or str(err)
    return None


def _check_note(
    path: Path, data: bytes, previous_hash: str | None, batch: _EmbeddingBatch, report: IndexReport
) -> None:
    """Queue a note for embedding if it is new or changed; otherwise just count it."""
    digest = hashlib.sha256(data).hexdigest()
    if digest == previous_hash:
        report.unchanged += 1
        return
    chunks = chunk_note(data.decode("utf-8", errors="replace"), path.name)
    batch.add(_PendingNote(path, digest, chunks, is_new=previous_hash is None))


@dataclass
class _PendingNote:
    path: Path
    digest: str
    chunks: list[Chunk]
    is_new: bool


class _EmbeddingBatch:
    """Collects chunks from several notes so the model embeds them in large batches.

    One model call per note spends much of its time on per-call overhead; shared
    batches index about 1.4 times faster and give the same vectors. Each note is
    still stored in its own transaction, so an interrupted run only loses the
    notes in the current batch, and those are picked up again on the next run.
    """

    def __init__(self, store: Store, embedder: DocumentEmbedder, report: IndexReport, size: int = EMBED_BATCH):
        self.store = store
        self.embedder = embedder
        self.report = report
        self.size = size
        self.notes: list[_PendingNote] = []
        self.chunk_count = 0

    def add(self, note: _PendingNote) -> None:
        self.notes.append(note)
        self.chunk_count += len(note.chunks)
        if self.chunk_count >= self.size:
            self.flush()

    def flush(self) -> None:
        texts = [chunk.embedding_text for note in self.notes for chunk in note.chunks]
        if texts:
            vectors = self.embedder.embed_documents(texts)
        else:
            vectors = np.empty((0, self.store.dimension), dtype=np.float32)
        start = 0
        for note in self.notes:
            end = start + len(note.chunks)
            self.store.replace_file(str(note.path), note.digest, note.chunks, vectors[start:end])
            start = end
            self.report.chunks += len(note.chunks)
            if note.is_new:
                self.report.added += 1
            else:
                self.report.updated += 1
            self.report.changes.append(("added" if note.is_new else "updated", str(note.path)))
        self.notes, self.chunk_count = [], 0
