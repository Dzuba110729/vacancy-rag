"""Конфигурация приложения из переменных окружения (.env)."""
from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-5"

    embeddings_backend: str = "local"
    embeddings_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    openai_api_key: str = ""

    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    hybrid_top_n: int = 20  # сколько кандидатов берёт каждый из поисков (BM25, вектор) до RRF-слияния
    rrf_k: int = 60  # константа RRF (Reciprocal Rank Fusion), стандартное значение

    database_url: str = "postgresql+psycopg://vacancy_rag:vacancy_rag@localhost:5544/vacancy_rag"

    hh_search_queries: str = "AI инженер,ML инженер,Machine Learning Engineer"
    hh_area: str = "1"
    hh_max_pages: int = 3

    @property
    def hh_queries_list(self) -> list[str]:
        return [q.strip() for q in self.hh_search_queries.split(",") if q.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
