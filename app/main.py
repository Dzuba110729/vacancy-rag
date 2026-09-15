"""FastAPI-эндпоинт vacancy-rag.

Запуск: uvicorn app.main:app --reload
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.rag.pipeline import ask as ask_pipeline

app = FastAPI(
    title="vacancy-rag",
    description="RAG-поиск по вакансиям AI/ML-инженера, собранным с hh.ru",
    version="0.1.0",
)


class AskRequest(BaseModel):
    query: str
    top_n: int = 20
    top_k: int = 5


class SourceOut(BaseModel):
    vacancy_id: str
    vacancy_title: str
    employer: str
    url: str
    section: str
    text: str
    vector_distance: float | None = None
    rerank_score: float | None = None
    rrf_score: float | None = None


class AskResponseOut(BaseModel):
    query: str
    answer: str
    sources: list[SourceOut]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponseOut)
def ask(req: AskRequest) -> AskResponseOut:
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query не может быть пустым")
    try:
        result = ask_pipeline(req.query, top_n=req.top_n, top_k=req.top_k)
    except RuntimeError as exc:
        # чаще всего — не задан ANTHROPIC_API_KEY
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # оборачивает RetryError от tenacity и т.п.
        cause = exc.__cause__ or exc
        if isinstance(cause, RuntimeError):
            raise HTTPException(status_code=503, detail=str(cause)) from exc
        raise

    return AskResponseOut(
        query=result.query,
        answer=result.answer,
        sources=[
            SourceOut(
                vacancy_id=s.vacancy_id,
                vacancy_title=s.vacancy_title,
                employer=s.employer,
                url=s.url,
                section=s.section,
                text=s.text,
                vector_distance=s.vector_distance,
                rerank_score=s.rerank_score,
                rrf_score=s.rrf_score,
            )
            for s in result.sources
        ],
    )
