"""BM25-поиск (точное совпадение слов, в отличие от векторного поиска по
смыслу) через расширение Postgres pg_search (ParadeDB). Индекс создаётся
в app/db.py::init_db() (USING bm25), здесь только запрос к нему.
"""
from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import text

from app.db import get_session_factory


@dataclass
class Bm25Hit:
    chunk_id: int
    bm25_score: float


def bm25_search(query: str, top_n: int = 15) -> list[Bm25Hit]:
    """Топ-N chunks по BM25-релевантности к query. Параметризованный запрос —
    пользовательский текст никогда не попадает в SQL напрямую."""
    Session = get_session_factory()
    with Session() as session:
        rows = session.execute(
            text(
                "SELECT id, paradedb.score(id) AS bm25_score "
                "FROM chunks WHERE text @@@ :q "
                "ORDER BY bm25_score DESC LIMIT :n"
            ),
            {"q": query, "n": top_n},
        ).all()
    return [Bm25Hit(chunk_id=row.id, bm25_score=float(row.bm25_score)) for row in rows]
