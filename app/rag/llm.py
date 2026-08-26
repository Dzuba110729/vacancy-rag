"""Обёртка над Anthropic Claude: LLM-based reranking и генерация ответа.

Reranking здесь — это ПРОМПТ, а не отдельная cross-encoder модель. Это
осознанное упрощение для pet-проекта (см. ПЛАН.md, раздел "Как не наврать
на собеседовании"): дешевле и быстрее поставить, но в продакшене такое
решение не оптимально по цене/скорости при большом объёме запросов —
там уместнее cross-encoder (например, BAAI/bge-reranker) или managed API
(Cohere Rerank).
"""
from __future__ import annotations

import json
import re

from anthropic import Anthropic
from tenacity import retry, retry_if_not_exception_type, stop_after_attempt, wait_exponential

from app.config import get_settings


def _extract_text(resp) -> str:
    """Claude (extended thinking) может вернуть несколько content-блоков —
    первым идёт блок type="thinking" с text=None, реальный ответ в блоке
    type="text". Берём и склеиваем все текстовые блоки, чтобы не читать
    thinking-блок по ошибке (см. баг, найденный при первом live-прогоне)."""
    parts = [b.text for b in resp.content if getattr(b, "type", None) == "text" and b.text]
    return "\n".join(parts).strip()


def _client() -> Anthropic:
    settings = get_settings()
    if not settings.anthropic_api_key or settings.anthropic_api_key.startswith("sk-ant-..."):
        raise RuntimeError(
            "ANTHROPIC_API_KEY не задан в .env — заполни его реальным ключом, "
            "чтобы reranking и генерация ответа работали."
        )
    return Anthropic(api_key=settings.anthropic_api_key)


RERANK_PROMPT = """Ты — ассистент поиска по вакансиям AI/ML-инженера. Тебе дан вопрос \
пользователя и список кандидатов (кусков текста вакансий с их id). \
Оцени релевантность каждого кандидата вопросу по шкале от 0 до 10, где 10 — \
кандидат прямо отвечает на вопрос, 0 — совсем не по теме.

Вопрос: {query}

Кандидаты:
{candidates}

Верни ТОЛЬКО валидный JSON-массив вида [{{"id": <int>, "score": <float>}}], \
без пояснений и без markdown-разметки."""


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_not_exception_type(RuntimeError),
)
def rerank(query: str, candidates: list[dict]) -> list[dict]:
    """candidates: [{"id": int, "text": str}, ...] -> те же id со score, отсортированы по убыванию."""
    if not candidates:
        return []

    candidates_block = "\n\n".join(
        f"[id={c['id']}] {c['text'][:600]}" for c in candidates
    )
    prompt = RERANK_PROMPT.format(query=query, candidates=candidates_block)

    client = _client()
    settings = get_settings()
    resp = client.messages.create(
        model=settings.anthropic_model,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = _extract_text(resp)
    raw = re.sub(r"^```json|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        scores = json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: если модель что-то дописала вокруг JSON, вырезаем массив.
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if not match:
            raise
        scores = json.loads(match.group(0))

    score_by_id = {int(s["id"]): float(s["score"]) for s in scores}
    for c in candidates:
        c["rerank_score"] = score_by_id.get(c["id"], 0.0)
    return sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)


ANSWER_PROMPT = """Ты — помощник по поиску вакансий AI/ML-инженера. Отвечай на вопрос \
пользователя ТОЛЬКО на основе приведённых ниже фрагментов вакансий. Если в \
фрагментах нет ответа — честно скажи, что подходящих вакансий не нашлось, \
не выдумывай.

В ответе для каждой упомянутой вакансии указывай её название, работодателя \
и ссылку (они есть в метаданных фрагмента). Отвечай на русском, по делу, \
без воды.

Вопрос: {query}

Найденные фрагменты вакансий:
{context}

Ответ:"""


def generate_answer(query: str, context_chunks: list[dict]) -> str:
    """context_chunks: [{"vacancy_title", "employer", "url", "text"}, ...]"""
    if not context_chunks:
        return "По запросу не нашлось релевантных вакансий в базе."

    context_block = "\n\n".join(
        f"Вакансия: {c['vacancy_title']} | {c['employer']} | {c['url']}\n{c['text']}"
        for c in context_chunks
    )
    prompt = ANSWER_PROMPT.format(query=query, context=context_block)

    client = _client()
    settings = get_settings()
    resp = client.messages.create(
        model=settings.anthropic_model,
        max_tokens=1200,
        messages=[{"role": "user", "content": prompt}],
    )
    return _extract_text(resp)
