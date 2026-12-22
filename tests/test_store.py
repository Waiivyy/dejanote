"""The SQLite index: chunks and vectors in, the same chunks and vectors out."""

from __future__ import annotations

import errno
import os
import sqlite3
import stat
import threading
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from dejanote.chunking import Chunk
from dejanote.search import search
from dejanote.store import IndexedChunk, IndexMismatchError, Store

FEEDING = Chunk("Discard all but 50 g, then feed.", ("Sourdough", "Feeding"), 5, 6)
HOOCH = Chunk("Grey liquid means it is hungry.", ("Sourdough", "When it goes wrong"), 9, 9)
VECTORS = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.6, 0.8, 0.0]], dtype=np.float32)


@pytest.fixture
def store(tmp_path):
    with Store(tmp_path / "index.db", model_id="test-model@1", dimension=4) as store:
        yield store


def _all_chunks(store: Store) -> list[IndexedChunk]:
    ids, _ = store.vectors()
    return store.chunks(ids)


def test_a_new_index_and_its_folder_can_be_opened_only_by_their_owner(tmp_path):
    with Store(tmp_path / "home" / "index.db", model_id="test-model@1", dimension=4):
        pass
    assert stat.S_IMODE((tmp_path / "home").stat().st_mode) == 0o700
    assert stat.S_IMODE((tmp_path / "home" / "index.db").stat().st_mode) == 0o600


def test_an_index_that_others_could_read_is_made_private_when_opened(tmp_path):
    path = tmp_path / "index.db"
    with Store(path, model_id="test-model@1", dimension=4):
        pass
    path.chmod(0o644)  # as earlier versions left it
    with Store(path, model_id="test-model@1", dimension=4):
        pass
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_an_index_on_a_drive_that_refuses_permission_changes_can_still_be_read(tmp_path, monkeypatch):
    path = tmp_path / "index.db"
    with Store(path, model_id="test-model@1", dimension=4) as store:
        store.replace_file("/notes/sourdough.md", "hash-1", [FEEDING], VECTORS[:1])
    path.chmod(0o644)

    def refuse(self, mode, **options):
        raise OSError(errno.EROFS, "Read-only file system")

    monkeypatch.setattr(Path, "chmod", refuse)
    with Store(path, model_id="test-model@1", dimension=4) as store:
        assert _all_chunks(store) == [IndexedChunk("/notes/sourdough.md", FEEDING)]


def test_an_index_its_owner_made_read_only_is_not_made_writable(tmp_path):
    path = tmp_path / "index.db"
    with Store(path, model_id="test-model@1", dimension=4):
        pass
    path.chmod(0o444)
    with Store(path, model_id="test-model@1", dimension=4):
        pass
    assert stat.S_IMODE(path.stat().st_mode) == 0o400


def test_an_index_linked_to_a_new_file_elsewhere_is_created_there_for_its_owner_only(tmp_path):
    (tmp_path / "home").mkdir()
    (tmp_path / "drive").mkdir()
    (tmp_path / "home" / "index.db").symlink_to(tmp_path / "drive" / "index.db")
    with Store(tmp_path / "home" / "index.db", model_id="test-model@1", dimension=4):
        pass
    assert (tmp_path / "home" / "index.db").is_symlink()
    assert stat.S_IMODE((tmp_path / "drive" / "index.db").stat().st_mode) == 0o600


@pytest.fixture
def given_away(monkeypatch):
    """As if run with sudo: the files root gives to someone else, as (file, user, group)."""
    given = []
    monkeypatch.setattr(os, "geteuid", lambda: 0)
    monkeypatch.setattr(os, "fchown", lambda file, *owner: given.append((os.fstat(file).st_ino, *owner)))
    return given


def _files_belong_to(user: int, monkeypatch) -> None:
    fstat = os.fstat
    monkeypatch.setattr(os, "fstat", lambda file: os.stat_result((*fstat(file)[:4], user, user, *fstat(file)[6:])))


def test_an_index_that_root_owns_is_given_to_the_owner_of_its_folder(tmp_path, given_away, monkeypatch):
    _files_belong_to(0, monkeypatch)
    path = tmp_path / "index.db"
    for _ in range(2):  # a new index, then one that is there already, as an earlier version left it
        with Store(path, model_id="test-model@1", dimension=4):
            pass
    assert given_away == [(path.stat().st_ino, tmp_path.stat().st_uid, tmp_path.stat().st_gid)] * 2


def test_sudo_leaves_an_index_that_belongs_to_a_user_with_its_owner(tmp_path, given_away, monkeypatch):
    _files_belong_to(1000, monkeypatch)
    path = tmp_path / "index.db"
    path.touch()
    with Store(path, model_id="test-model@1", dimension=4):
        pass
    assert given_away == []


def test_sudo_does_not_give_away_a_file_that_is_also_found_elsewhere(tmp_path, given_away, monkeypatch):
    _files_belong_to(0, monkeypatch)
    path = tmp_path / "index.db"
    (tmp_path / "secret").touch()
    os.link(tmp_path / "secret", path)  # a second name for one of root's own files
    with Store(path, model_id="test-model@1", dimension=4):
        pass
    assert given_away == []


def test_the_text_of_a_removed_note_does_not_linger_in_the_index_file(tmp_path):
    path = tmp_path / "index.db"
    secret = Chunk("The spare key is under the blue flowerpot.", ("Home",), 1, 1)
    with Store(path, model_id="test-model@1", dimension=4) as store:
        store.replace_file("/notes/home.md", "hash-1", [secret], VECTORS[:1])
        store.remove_files(["/notes/home.md"])
    assert b"blue flowerpot" not in path.read_bytes()


def test_text_that_earlier_versions_left_in_the_file_is_cleared_out_once(tmp_path):
    path = tmp_path / "index.db"
    secret = Chunk("The spare key is under the blue flowerpot.", ("Home",), 1, 1)
    with Store(path, model_id="test-model@1", dimension=4) as store:
        store._db.execute("PRAGMA secure_delete = OFF")  # an index as earlier versions made and changed it
        store._db.execute("PRAGMA user_version = 0")
        store.replace_file("/notes/home.md", "hash-1", [secret], VECTORS[:1])
        store.replace_file("/notes/sourdough.md", "hash-2", [FEEDING], VECTORS[:1])
        store.remove_files(["/notes/home.md"])
    written = path.read_bytes()
    assert b"blue flowerpot" in written
    with Store(path, model_id="test-model@1", dimension=4):
        pass
    assert path.read_bytes() == written  # searching only reads
    with Store(path, model_id="test-model@1", dimension=4, rebuild_if_incompatible=True) as store:
        assert _all_chunks(store) == [IndexedChunk("/notes/sourdough.md", FEEDING)]
    assert b"blue flowerpot" not in path.read_bytes()
    cleared = path.stat().st_mtime_ns
    with Store(path, model_id="test-model@1", dimension=4, rebuild_if_incompatible=True):
        pass
    assert path.stat().st_mtime_ns == cleared  # once is enough


def test_notes_are_indexed_even_if_there_is_no_memory_to_clear_out_the_file(tmp_path, monkeypatch):
    path = tmp_path / "index.db"
    with Store(path, model_id="test-model@1", dimension=4) as store:
        store._db.execute("PRAGMA user_version = 0")  # an index from an earlier version

    class ShortOfMemory(sqlite3.Connection):
        def execute(self, sql, *parameters):
            if sql == "VACUUM":
                raise MemoryError  # which is how SQLite's own "out of memory" arrives
            return super().execute(sql, *parameters)

    monkeypatch.setattr(sqlite3, "connect", partial(sqlite3.connect, factory=ShortOfMemory))
    with Store(path, model_id="test-model@1", dimension=4, rebuild_if_incompatible=True) as store:
        store.replace_file("/notes/sourdough.md", "hash-1", [FEEDING], VECTORS[:1])
        assert store.counts() == (1, 1)
        assert store._db.execute("PRAGMA user_version").fetchone() == (0,)  # so the next run tries again


def test_chunks_and_vectors_round_trip(store):
    store.replace_file("/notes/sourdough.md", "hash-1", [FEEDING, HOOCH], VECTORS)
    ids, matrix = store.vectors()
    np.testing.assert_array_equal(matrix, VECTORS)
    assert store.chunks(ids) == [
        IndexedChunk("/notes/sourdough.md", FEEDING),
        IndexedChunk("/notes/sourdough.md", HOOCH),
    ]


def test_chunks_come_back_in_the_order_the_ids_were_asked_for(store):
    store.replace_file("/notes/sourdough.md", "hash-1", [FEEDING, HOOCH], VECTORS)
    ids, _ = store.vectors()
    assert [c.chunk for c in store.chunks(ids[::-1])] == [HOOCH, FEEDING]


def test_more_chunks_can_be_read_at_once_than_older_sqlite_builds_allow_parameters(store):
    # SQLite before 3.32 allows 999 parameters per statement; a long result list asks for more ids.
    if not hasattr(sqlite3.Connection, "setlimit"):
        pytest.skip("lowering the limit needs Connection.setlimit, new in Python 3.11")
    store._db.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
    chunks = [Chunk(f"part {i}", ("Log",), i + 1, i + 1) for i in range(1200)]
    store.replace_file("/notes/log.md", "hash-1", chunks, np.tile(VECTORS[:1], (1200, 1)))
    ids, _ = store.vectors()
    assert [c.chunk for c in store.chunks(ids)] == chunks


def test_replacing_a_file_drops_its_old_chunks(store):
    store.replace_file("/notes/sourdough.md", "hash-1", [FEEDING, HOOCH], VECTORS)
    store.replace_file("/notes/sourdough.md", "hash-2", [HOOCH], VECTORS[1:])
    assert _all_chunks(store) == [IndexedChunk("/notes/sourdough.md", HOOCH)]
    assert store.file_hashes() == {"/notes/sourdough.md": "hash-2"}


def test_removing_a_file_removes_its_chunks(store):
    store.replace_file("/notes/sourdough.md", "hash-1", [FEEDING], VECTORS[:1])
    store.replace_file("/notes/dal.md", "hash-2", [HOOCH], VECTORS[1:])
    store.remove_files(["/notes/sourdough.md"])
    assert _all_chunks(store) == [IndexedChunk("/notes/dal.md", HOOCH)]
    assert store.counts() == (1, 1)


def test_the_index_survives_reopening(tmp_path):
    with Store(tmp_path / "index.db", model_id="test-model@1", dimension=4) as store:
        store.replace_file("/notes/sourdough.md", "hash-1", [FEEDING, HOOCH], VECTORS)
    with Store(tmp_path / "index.db", model_id="test-model@1", dimension=4) as store:
        assert store.counts() == (1, 2)
        np.testing.assert_array_equal(store.vectors()[1], VECTORS)


def test_an_index_built_with_another_model_is_refused(tmp_path):
    Store(tmp_path / "index.db", model_id="test-model@1", dimension=4).close()
    with pytest.raises(IndexMismatchError, match="test-model@1"):
        Store(tmp_path / "index.db", model_id="other-model@7", dimension=4)


def test_an_index_from_an_older_chunker_is_refused(tmp_path):
    # Unchanged notes would otherwise keep chunks made by the old rules forever.
    Store(tmp_path / "index.db", model_id="test-model@1", dimension=4, chunker_version=1).close()
    with pytest.raises(IndexMismatchError):
        Store(tmp_path / "index.db", model_id="test-model@1", dimension=4, chunker_version=2)


def test_an_incompatible_index_is_rebuilt_from_scratch_when_asked(tmp_path):
    with Store(tmp_path / "index.db", model_id="test-model@1", dimension=4) as store:
        store.replace_file("/notes/sourdough.md", "hash-1", [FEEDING, HOOCH], VECTORS)
        assert not store.rebuilt
    with Store(tmp_path / "index.db", model_id="other-model@7", dimension=4, rebuild_if_incompatible=True) as store:
        assert store.rebuilt
        assert store.counts() == (0, 0)
    with Store(tmp_path / "index.db", model_id="other-model@7", dimension=4) as store:
        assert not store.rebuilt  # the rebuilt index now belongs to the new model


def test_a_snapshot_holds_the_same_index_and_outlives_the_store(tmp_path):
    with Store(tmp_path / "index.db", model_id="test-model@1", dimension=4) as store:
        store.replace_file("/notes/sourdough.md", "hash-1", [FEEDING, HOOCH], VECTORS)
        store.replace_file("/notes/empty.md", "hash-2", [], np.empty((0, 4)))
        snapshot = store.snapshot()
    ids, matrix = snapshot.vectors()
    np.testing.assert_array_equal(matrix, VECTORS)
    assert snapshot.chunks(ids[::-1]) == [
        IndexedChunk("/notes/sourdough.md", HOOCH),
        IndexedChunk("/notes/sourdough.md", FEEDING),
    ]
    assert snapshot.counts() == (2, 2)


def test_a_snapshot_can_be_searched_from_another_thread_unlike_the_store(tmp_path):
    # The interactive browser searches in background threads; SQLite connections
    # refuse to be used from a thread other than the one that opened them.
    query = type("FixedQuery", (), {"embed_query": lambda self, text: np.array([1.0, 0, 0, 0], dtype=np.float32)})()
    with Store(tmp_path / "index.db", model_id="test-model@1", dimension=4) as store:
        store.replace_file("/notes/sourdough.md", "hash-1", [FEEDING, HOOCH], VECTORS)
        snapshot = store.snapshot()
        outcomes = {}

        def search_from_a_thread(source, name):
            try:
                outcomes[name] = search(source, query, "feeding", limit=1)[0].chunk
            except sqlite3.ProgrammingError:
                outcomes[name] = "refused"

        for source, name in ((snapshot, "snapshot"), (store, "store")):
            thread = threading.Thread(target=search_from_a_thread, args=(source, name))
            thread.start()
            thread.join()
    assert outcomes == {"snapshot": FEEDING, "store": "refused"}


def test_an_error_while_reading_is_not_hidden_by_ending_the_read(store):
    with pytest.raises(OSError, match="the drive is gone"):
        with store.reading():
            store._db.execute("ROLLBACK")  # as SQLite does by itself after a disk or memory error
            raise OSError("the drive is gone")


def test_a_search_reads_one_version_of_the_index_while_another_process_writes(tmp_path):
    path = tmp_path / "index.db"
    query = type("FixedQuery", (), {"embed_query": lambda self, text: VECTORS[1]})()
    with Store(path, model_id="test-model@1", dimension=4) as store:
        store.replace_file("/notes/a.md", "hash-a", [FEEDING], VECTORS[:1])
        store.replace_file("/notes/b.md", "hash-b", [HOOCH], VECTORS[1:])
    reading, written = threading.Event(), threading.Event()

    def watch_replaces_b_with_c():  # its own thread and connection, as another process would have
        reading.wait()
        with Store(path, model_id="test-model@1", dimension=4) as watch:
            watch.remove_files(["/notes/b.md"])
            watch.replace_file("/notes/c.md", "hash-c", [FEEDING], VECTORS[:1])  # reuses b's chunk id
        written.set()

    class SlowToRead(Store):
        def chunks(self, ids):
            reading.set()
            written.wait(timeout=0.5)  # time enough for the other process to commit, unless it has to wait
            return super().chunks(ids)

    watch = threading.Thread(target=watch_replaces_b_with_c, daemon=True)
    watch.start()
    with SlowToRead(path, model_id="test-model@1", dimension=4) as store:
        results = search(store, query, "grey liquid", limit=2)
        assert reading.is_set()  # or the other process never gets going, and join() waits forever
    watch.join()
    assert [(r.path, r.chunk) for r in results] == [("/notes/b.md", HOOCH), ("/notes/a.md", FEEDING)]
    assert written.is_set()  # and the other process got its turn afterwards


def test_an_empty_index_has_no_vectors(store):
    ids, matrix = store.vectors()
    assert len(ids) == 0
    assert matrix.shape == (0, 4)
