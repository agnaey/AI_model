"""Tests for SQLite + TF-IDF local MemoryStore."""

from __future__ import annotations

from pathlib import Path

import pytest

from personal_ai.memory.store import MemoryStore


def test_facts_crud_and_search(tmp_path: Path) -> None:
    store = MemoryStore(db_path=tmp_path / "mem.db")

    f1 = store.add_fact("language", "Python 3.12 is used locally", category="tech", memory_type="long_term")
    f2 = store.add_fact("hardware", "8 GB RAM CPU laptop", category="system", memory_type="short_term")

    assert len(store.list_facts()) == 2
    assert len(store.list_facts(memory_type="short_term")) == 1

    assert store.update_fact(f1, "Python 3.12 with PyTorch CPU")
    assert not store.update_fact(9999, "nonexistent")

    hits = store.search_facts("PyTorch Python")
    assert len(hits) >= 1
    assert hits[0]["id"] == f1

    assert store.delete_fact(f2)
    assert not store.delete_fact(f2)
    assert len(store.list_facts()) == 1


def test_conversation_history_and_documents(tmp_path: Path) -> None:
    store = MemoryStore(db_path=tmp_path / "mem.db")

    store.add_message("user", "Hello AI", session_id="s1")
    store.add_message("assistant", "Hello human", session_id="s1")
    hist = store.get_history("s1")
    assert [m["role"] for m in hist] == ["user", "assistant"]

    cleared = store.clear_history("s1")
    assert cleared == 2
    assert store.get_history("s1") == []

    doc_id = store.add_document("notes.txt", "txt", "Transformers use self-attention.", "Self-attention notes")
    doc_hits = store.search_documents("self-attention")
    assert len(doc_hits) == 1
    assert doc_hits[0]["id"] == doc_id
    assert store.delete_document(doc_id)


def test_memory_validation_errors(tmp_path: Path) -> None:
    store = MemoryStore(db_path=tmp_path / "mem.db")
    with pytest.raises(ValueError):
        store.add_fact("k", "v", memory_type="invalid")
    with pytest.raises(ValueError):
        store.add_fact("", "content")
    with pytest.raises(ValueError):
        store.add_message("user", "   ")
    fid = store.add_fact("k", "initial")
    with pytest.raises(ValueError):
        store.update_fact(fid, "   ")
    with pytest.raises(ValueError):
        store.update_fact(fid, "valid", fact_key="   ")
    assert store.search_facts("") == []
