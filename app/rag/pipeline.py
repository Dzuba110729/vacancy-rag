"""Полный RAG-пайплайн: векторный поиск (pgvector) -> LLM-reranking -> генерация ответа.

    вопрос
      │
      ▼
    embed_query()                     (app/rag/embeddings.py)
      │
      ▼
    векторный поиск top-N по cosine   (pgvector, ORDER BY embedding <=> query)
      │
      ▼
    LLM-reranking top-N -> top-K      (app/rag/llm.rerank, промпт "оцени 0-10")
      │
      ▼
    generate_answer(top-K)            (app/rag/llm.generate_answer, Claude)
      │
      ▼
    ответ + список вакансий-источников
"""
from __future__ import annotations

from dataclasses import dataclass, field

from sqlalchemy import select

from app.db import Chunk, Vacancy, get_session_factory
from app.rag.embeddings import embed_query
from app.rag.llm import generate_answer, rerank


@dataclass
class SearchResult:
    chunk_id: int
    vacancy_id: str
    vacancy_title: str
    employer: str
    url: str
    section: str
    text: str
    vector_distance: float
    rerank_score: float | None = None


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


def search_and_rerank(query: str, top_n: int = 15, top_k: int = 5) -> list[SearchResult]:
    """Векторный поиск top-N, затем LLM-reranking до top-K (см. app/rag/llm.py)."""
    candidates = vector_search(query, top_n=top_n)
    if not candidates:
        return []

    payload = [{"id": r.chunk_id, "text": r.text} for r in candidates]
    reranked = rerank(query, payload)

    score_by_id = {c["id"]: c["rerank_score"] for c in reranked}
    by_id = {r.chunk_id: r for r in candidates}
    ordered = sorted(candidates, key=lambda r: score_by_id.get(r.chunk_id, 0.0), reverse=True)
    for r in ordered:
        r.rerank_score = score_by_id.get(r.chunk_id, 0.0)
    return ordered[:top_k]


def ask(query: str, top_n: int = 15, top_k: int = 5) -> AskResponse:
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
