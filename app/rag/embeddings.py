"""Слой embeddings. По умолчанию — локальная модель sentence-transformers
(ключ OpenAI/OpenRouter не понадобился в ~/Projects, поэтому embeddings
считаются на CPU без обращения к внешнему API — честно: для реального
прод-масштаба стоило бы взять managed API, здесь это pet-проектный
компромисс, а не имитация полноценного сервиса).
"""
from __future__ import annotations

from functools import lru_cache

from app.config import get_settings


@lru_cache
def _get_local_model():
    from sentence_transformers import SentenceTransformer

    settings = get_settings()
    return SentenceTransformer(settings.embeddings_model)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Возвращает embedding для каждого текста. Backend выбирается через .env."""
    settings = get_settings()
    if settings.embeddings_backend == "local":
        model = _get_local_model()
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vectors]
    if settings.embeddings_backend == "openai":
        from openai import OpenAI

        client = OpenAI(api_key=settings.openai_api_key)
        resp = client.embeddings.create(model="text-embedding-3-small", input=texts)
        return [d.embedding for d in resp.data]
    raise ValueError(f"Неизвестный EMBEDDINGS_BACKEND: {settings.embeddings_backend}")


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]
