"""Local SQLite-backed memory system with TF-IDF similarity search (zero external APIs)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def default_db_path() -> Path:
    return Path(__file__).resolve().parent / "memory.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class MemoryStore:
    """SQLite memory store for facts (short/long-term), conversation history, and documents."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    fact_key TEXT NOT NULL,
                    content TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'general',
                    memory_type TEXT NOT NULL DEFAULT 'long_term',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL DEFAULT 'default',
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                """
            )

    # --- Facts (Long-term & Short-term Memory) ---
    def add_fact(
        self,
        fact_key: str,
        content: str,
        category: str = "general",
        memory_type: str = "long_term",
    ) -> int:
        if memory_type not in {"long_term", "short_term"}:
            raise ValueError("memory_type must be 'long_term' or 'short_term'.")
        if not fact_key.strip() or not content.strip():
            raise ValueError("fact_key and content cannot be empty.")
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO facts (fact_key, content, category, memory_type, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (fact_key.strip(), content.strip(), category.strip(), memory_type, now, now),
            )
            return int(cur.lastrowid)

    def update_fact(
        self,
        fact_id: int,
        content: str,
        fact_key: str | None = None,
        category: str | None = None,
    ) -> bool:
        if not content.strip():
            raise ValueError("content cannot be empty.")
        if fact_key is not None and not fact_key.strip():
            raise ValueError("fact_key cannot be empty.")
        now = _utc_now()
        with self._connect() as conn:
            existing = conn.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
            if existing is None:
                return False
            new_key = fact_key.strip() if fact_key is not None else existing["fact_key"]
            new_cat = category.strip() if category is not None else existing["category"]
            conn.execute(
                """
                UPDATE facts SET fact_key = ?, content = ?, category = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_key, content.strip(), new_cat, now, fact_id),
            )
            return True

    def delete_fact(self, fact_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
            return cur.rowcount > 0

    def list_facts(self, memory_type: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if memory_type:
                rows = conn.execute(
                    "SELECT * FROM facts WHERE memory_type = ? ORDER BY id DESC",
                    (memory_type,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM facts ORDER BY id DESC").fetchall()
            return [dict(r) for r in rows]

    # --- Conversation History ---
    def add_message(self, role: str, content: str, session_id: str = "default") -> int:
        if not content.strip():
            raise ValueError("Message content cannot be empty.")
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO conversations (session_id, role, content, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (session_id, role, content.strip(), now),
            )
            return int(cur.lastrowid)

    def get_history(self, session_id: str = "default", limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM conversations
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
            return [dict(r) for r in reversed(rows)]

    def clear_history(self, session_id: str = "default") -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM conversations WHERE session_id = ?", (session_id,)
            )
            return cur.rowcount

    # --- Documents ---
    def add_document(
        self, filename: str, file_type: str, content: str, summary: str = ""
    ) -> int:
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO documents (filename, file_type, content, summary, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (filename, file_type, content, summary, now),
            )
            return int(cur.lastrowid)

    def list_documents(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY id DESC").fetchall()
            return [dict(r) for r in rows]

    def delete_document(self, doc_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            return cur.rowcount > 0

    # --- Local TF-IDF Similarity Search ---
    @staticmethod
    def _rank_by_tfidf(
        query: str, items: list[dict[str, Any]], text_builder: Any, top_k: int
    ) -> list[dict[str, Any]]:
        if not query.strip() or not items:
            return []

        corpus = [text_builder(item) for item in items]
        try:
            vectorizer = TfidfVectorizer(stop_words=None)
            matrix = vectorizer.fit_transform(corpus + [query])
            sims = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
        except ValueError:
            sims = [0.0] * len(items)

        q_lower = query.lower()
        scored: list[tuple[float, dict[str, Any]]] = []
        for idx, item in enumerate(items):
            score = float(sims[idx])
            if q_lower in corpus[idx].lower():
                score += 0.25
            if score > 0.0:
                enriched = dict(item)
                enriched["score"] = round(score, 4)
                scored.append((score, enriched))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [pair[1] for pair in scored[:top_k]]

    def search_facts(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        facts = self.list_facts()
        return self._rank_by_tfidf(
            query,
            facts,
            lambda f: f"{f['fact_key']} {f['category']} {f['content']}",
            top_k,
        )

    def search_documents(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        docs = self.list_documents()
        return self._rank_by_tfidf(
            query,
            docs,
            lambda d: f"{d['filename']} {d['summary']} {d['content'][:4000]}",
            top_k,
        )
