# vacancy-rag

RAG-поиск (retrieval-augmented generation — поиск по смыслу + генерация ответа
языковой моделью) по реальным вакансиям AI/ML-инженера с hh.ru. В отличие от
обычного поиска по ключевым словам, отвечает на смысловые вопросы вроде
«покажи вакансии, где просят LLM, но не просят Kubernetes» — связным текстом
со ссылками на конкретные вакансии.

## Как работает

```
hh.ru ──(Playwright)──> сбор вакансий ──> chunking по разделам
    (Обязанности/Требования/Условия)
        │
        ▼
embeddings (sentence-transformers, локально) ──> PostgreSQL + pgvector
        │
        ▼
вопрос пользователя ──> векторный поиск top-N ──> LLM-reranking (Claude)
        ──> генерация ответа (Claude) ──> FastAPI POST /ask
```

## Стек

Python 3.12, FastAPI, PostgreSQL 16 + pgvector, sentence-transformers
(эмбеддинги), Anthropic Claude API (reranking + генерация ответа), Playwright
(сбор данных).

## Что нужно для запуска

- Python 3.12, Docker
- Ключ `ANTHROPIC_API_KEY` (Anthropic Console)

## Запуск

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -m playwright install chromium

cp .env.example .env   # вписать ANTHROPIC_API_KEY

docker compose up -d              # PostgreSQL + pgvector
python3 scripts/collect_data.py   # сбор вакансий с hh.ru (~15 мин)
python3 scripts/ingest.py         # chunking + embeddings + запись в БД

uvicorn app.main:app --reload
```

Спросить:

```bash
curl -s -X POST localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"query": "Вакансии, где нужен опыт с LLM и RAG"}' | python3 -m json.tool
```

Мини-eval retrieval-качества (12 вопросов, метрика hit@5):

```bash
python3 eval/run_eval.py
```

## Проверено вживую

Пайплайн прогнан целиком на реальных данных: 183 вакансии → 639 chunks →
поиск → reranking → ответ Claude. Eval: 10/10 hit@5 = 1.0 (2 вопроса про
отрицания/числовые фильтры намеренно не оцениваются — известное слабое
место эмбеддингового поиска, см. ниже).

Пример ответа на «Вакансии, где нужен опыт с LLM и RAG»:

> По вашему запросу нашлось 5 подходящих вакансий:
> **1. ML-инженер — RAG, LLM/VLM** — АО Моделирование и цифровые двойники —
> требуется практический опыт RAG (retrieval, эмбеддинги, векторные БД,
> реранкинг)...
> **2. Senior NLP/LLM Engineer** — Сбер. IT — end-to-end LLM-пайплайны с
> RAG-системами и мультиагентной оркестрацией...
> *(ещё 3 вакансии, каждая со ссылкой на hh.ru)*

## Честные ограничения

- **Reranking** — это LLM-промпт («оцени релевантность 0-10»), а не отдельная
  cross-encoder-модель. Дешевле и проще для pet-проекта, но не оптимально по
  цене/латентности для продакшена.
- **Embeddings** считаются локальной моделью (`sentence-transformers`, CPU),
  а не через API — переключить на OpenAI можно строкой в `.env`
  (`EMBEDDINGS_BACKEND=openai`).
- **Eval** — proxy-метрика по ключевым словам, не human-graded relevance.
- **Chunking** — эвристика по regex-заголовкам, не ML-сегментация.
- **Сбор данных** — только первая страница выдачи по каждому запросу, без
  дедупликации между запусками.

Подробный разбор с полными логами прогона — в git-истории коммитов.
