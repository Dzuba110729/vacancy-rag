"""Полный RAG-пайплайн: гибридный поиск (BM25 + вектор, слитые через RRF) ->
bge-reranker -> генерация ответа.

    вопрос
      │
      ├──────────────────────┬──────────────────────┐
      ▼                      ▼                       │
    bm25_search()          vector_search()           │
    (pg_search, точные     (pgvector, cosine)         │
    совпадения слов)                                  │
      │                      │                       │
      └──────────┬───────────┘                       │
                 ▼                                    │
    RRF-слияние двух ранжированных списков            │
    (app/rag/pipeline.hybrid_search)                  │
                 │                                    │
                 ▼                                    │
    bge-reranker top-N -> top-K   (app/rag/reranker.rerank_bge, cross-encoder)
                 │
                 ▼
    generate_answer(top-K)        (app/rag/llm.generate_answer, Claude)
                 │
                 ▼
    ответ + список вакансий-источников

Старый LLM-промпт-реранкинг (app/rag/llm.rerank) оставлен в коде нетронутым
для истории/сравнения в eval, но из пайплайна больше не вызывается — его
заменил bge-reranker (см. README, раздел "До/После").
"""
from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy import select

from app.config import get_settings
from app.db import Chunk, Vacancy, get_session_factory
from app.rag.bm25 import bm25_search
from app.rag.embeddings import embed_query
from app.rag.llm import generate_answer
from app.rag.reranker import rerank_bge


@dataclass
class SearchResult:
    chunk_id: int
    vacancy_id: str
    vacancy_title: str
    employer: str
    url: str
    section: str
    text: str
    vector_distance: float | None = None
    rerank_score: float | None = None
    rrf_score: float | None = None


@dataclass
class AskResponse:
    query: str
    answer: str
    sources: list[SearchResult] = field(default_factory=list)


def vector_search(query: str, top_n: int = 15) -> list[SearchResult]:
    """Векторный поиск top-N ближайших chunks по cosine distance в pgvector."""
    query_vec = embed_query(query)
    Session = get_session_factory()
    with Session() as session:
        distance = Chunk.embedding.cosine_distance(query_vec).label("distance")
        stmt = (
            select(Chunk, Vacancy, distance)
            .join(Vacancy, Chunk.vacancy_id == Vacancy.id)
            .order_by(distance)
            .limit(top_n)
        )
        rows = session.execute(stmt).all()

    return [
        SearchResult(
            chunk_id=chunk.id,
            vacancy_id=vacancy.id,
            vacancy_title=vacancy.title,
            employer=vacancy.employer,
            url=vacancy.url,
            section=chunk.section,
            text=chunk.text,
            vector_distance=float(distance),
        )
        for chunk, vacancy, distance in rows
    ]


def _fetch_search_results_by_chunk_id(chunk_ids: list[int]) -> dict[int, SearchResult]:
    """Достраивает SearchResult (текст, вакансия) для chunk_id, которые нашёл
    BM25, но не нашёл векторный поиск (и наоборот не нужно — vector_search уже
    возвращает полные SearchResult)."""
    if not chunk_ids:
        return {}
    Session = get_session_factory()
    with Session() as session:
        stmt = (
            select(Chunk, Vacancy)
            .join(Vacancy, Chunk.vacancy_id == Vacancy.id)
            .where(Chunk.id.in_(chunk_ids))
        )
        rows = session.execute(stmt).all()

    return {
        chunk.id: SearchResult(
            chunk_id=chunk.id,
            vacancy_id=vacancy.id,
            vacancy_title=vacancy.title,
            employer=vacancy.employer,
            url=vacancy.url,
            section=chunk.section,
            text=chunk.text,
        )
        for chunk, vacancy in rows
    }


def rrf_merge(rank_lists: list[dict[int, int]], k: int) -> dict[int, float]:
    """RRF (Reciprocal Rank Fusion): score(id) = Σ 1/(k + ранг + 1) по спискам,
    где встретился id (ранг — позиция начиная с 0). Не требует приводить
    несравнимые шкалы (cosine distance vs BM25 score) к одному диапазону —
    важен только ранг элемента в каждом списке, не абсолютное значение.
    Чистая функция без обращения к БД — тестируется отдельно (tests/test_rrf.py).
    """
    all_ids: set[int] = set().union(*rank_lists) if rank_lists else set()
    return {
        cid: sum(1.0 / (k + ranks[cid] + 1) for ranks in rank_lists if cid in ranks)
        for cid in all_ids
    }


def hybrid_search(query: str, top_n: int | None = None) -> list[SearchResult]:
    """Гибридный поиск: BM25 (pg_search, точные совпадения слов) + векторный
    поиск (смысл), слитые через rrf_merge()."""
    settings = get_settings()
    top_n = top_n or settings.hybrid_top_n
    k = settings.rrf_k

    vector_hits = vector_search(query, top_n=top_n)
    bm25_hits = bm25_search(query, top_n=top_n)

    vector_by_id = {r.chunk_id: r for r in vector_hits}
    vector_ranks = {r.chunk_id: i for i, r in enumerate(vector_hits)}
    bm25_ranks = {h.chunk_id: i for i, h in enumerate(bm25_hits)}

    rrf_scores = rrf_merge([vector_ranks, bm25_ranks], k)

    missing_ids = [cid for cid in rrf_scores if cid not in vector_by_id]
    fetched = _fetch_search_results_by_chunk_id(missing_ids)

    results: list[SearchResult] = []
    for cid, score in rrf_scores.items():
        r = vector_by_id.get(cid) or fetched[cid]
        r.rrf_score = score
        results.append(r)

    results.sort(key=lambda r: r.rrf_score, reverse=True)
    return results


def search_and_rerank(query: str, top_n: int | None = None, top_k: int = 5) -> list[SearchResult]:
    """Гибридный поиск (BM25 + вектор через RRF), затем bge-reranker до top-K
    (см. app/rag/reranker.py)."""
    candidates = hybrid_search(query, top_n=top_n)
    if not candidates:
        return []

    payload = [{"id": r.chunk_id, "text": r.text} for r in candidates]
    reranked = rerank_bge(query, payload, top_k=top_k)

    by_id = {r.chunk_id: r for r in candidates}
    ordered = []
    for c in reranked:
        r = by_id[c["id"]]
        r.rerank_score = c["rerank_score"]
        ordered.append(r)
    return ordered


def ask(query: str, top_n: int = 20, top_k: int = 5) -> AskResponse:
    top_results = search_and_rerank(query, top_n=top_n, top_k=top_k)
    context = [
        {
            "vacancy_title": r.vacancy_title,
            "employer": r.employer,
            "url": r.url,
            "text": r.text,
        }
        for r in top_results
    ]
    answer = generate_answer(query, context)
    return AskResponse(query=query, answer=answer, sources=top_results)
