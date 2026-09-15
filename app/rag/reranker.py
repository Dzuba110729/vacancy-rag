"""Финальный шаг ранжирования: self-hosted cross-encoder реранкер (bge-reranker).

В отличие от старого LLM-промпт-реранкинга (app/rag/llm.py::rerank — оставлен
в коде для истории, из пайплайна больше не вызывается), это отдельная модель,
обученная именно для оценки релевантности пары (запрос, текст) — быстрее и
стабильнее по формату ответа, чем просить LLM вернуть JSON.
"""
from __future__ import annotations

from functools import lru_cache

from app.config import get_settings


@lru_cache
def _get_reranker():
    from sentence_transformers import CrossEncoder

    settings = get_settings()
    return CrossEncoder(settings.reranker_model)


def rerank_bge(query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
    """candidates: [{"id": ..., "text": str}, ...] -> топ-K с полем rerank_score,
    отсортированы по убыванию релевантности."""
    if not candidates:
        return []

    model = _get_reranker()
    pairs = [(query, c["text"]) for c in candidates]
    scores = model.predict(pairs)

    for c, score in zip(candidates, scores):
        c["rerank_score"] = float(score)

    return sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)[:top_k]
