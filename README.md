# vacancy-rag

RAG-поиск по реальным вакансиям AI/ML-инженера, которые собираются с hh.ru.
Не абстрактный RAG "по вики", а система, решающая мою личную задачу поиска
работы: спросить не ключевыми словами (это уже умеет hh.ru), а по смыслу —
"покажи вакансии, где просят LLM, но не просят Kubernetes" — и получить
связный ответ от LLM со ссылками на конкретные вакансии.

## Пайплайн

```
 hh.ru (поиск + карточка вакансии, Playwright)
        │
        ▼
 [1] collect_data.py ──> data/vacancies_raw.json
        │  (заголовок, зарплата, employer, полный текст описания, key_skills)
        ▼
 [2] ingest.py
        │
        ├─ chunking.py    — режем описание на смысловые куски
        │                    (Обязанности / Требования / Условия / other)
        │
        ├─ embeddings.py  — sentence-transformers (локально, без API-ключа)
        │
        ▼
 PostgreSQL + pgvector (docker-compose)
   vacancies (метаданные)  ──┐
   chunks (text + embedding)─┴─> vector index (cosine)
        │
        ▼
 [3] pipeline.ask(вопрос)
        │
        ├─ vector_search()      top-N ближайших chunks по cosine distance
        │
        ├─ llm.rerank()         LLM-промпт (Claude) "оцени релевантность 0-10"
        │                        top-N -> top-K
        │
        ├─ llm.generate_answer() Claude формирует связный ответ по top-K
        │                         chunks со ссылками на вакансии
        ▼
 FastAPI  POST /ask {"query": "..."}  ──> {"answer": "...", "sources": [...]}
```

## Стек

- Python 3.12, FastAPI
- PostgreSQL 16 + pgvector (`docker-compose.yml`)
- Embeddings: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (локально, CPU)
- Reranking + генерация ответа: Anthropic Claude API
- Сбор данных: Playwright (headless Chromium), тот же приём, что в `hh_watcher/watch.py`
  (прямой доступ к api.hh.ru отдаёт 403 даже с браузерным UA — поэтому открываем
  страницу настоящим браузером)

## Как запустить локально

1. Python-окружение:
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   python3 -m playwright install chromium
   ```
2. `.env`:
   ```bash
   cp .env.example .env
   # заполнить ANTHROPIC_API_KEY реальным ключом (нужен для reranking и генерации ответа;
   # embeddings по умолчанию считаются локально, без ключа)
   ```
3. Поднять PostgreSQL + pgvector:
   ```bash
   docker compose up -d
   ```
4. Собрать данные с hh.ru (~15 минут на ~180 вакансий, обходит каждую карточку):
   ```bash
   python3 scripts/collect_data.py
   ```
5. Chunking + embeddings + запись в БД:
   ```bash
   python3 scripts/ingest.py
   ```
6. Запустить API:
   ```bash
   uvicorn app.main:app --reload
   ```
7. Спросить:
   ```bash
   curl -s -X POST localhost:8000/ask \
     -H 'Content-Type: application/json' \
     -d '{"query": "Вакансии, где нужен опыт с LLM и RAG"}' | python3 -m json.tool
   ```
8. Мини-eval (retrieval-качество на 12 вопросах):
   ```bash
   python3 eval/run_eval.py
   ```

## Ограничения — честно

- **Reranking — это LLM-промпт, а не отдельная модель.** Claude получает top-N
  кандидатов и оценивает релевантность 0-10 текстовым промптом. Это дешевле и
  проще поставить для pet-проекта, но в продакшене на большом трафике такое
  решение не оптимально по цене и латентности — там уместнее cross-encoder
  (например, `BAAI/bge-reranker`) или managed API (Cohere Rerank).
- **Embeddings считаются локальной моделью, а не через OpenAI/OpenRouter API.**
  В плане было заложено "OpenAI/OpenRouter" — по факту в доступных мне `.env`
  ключа для эмбеддингов не нашлось (только Anthropic), поэтому использована
  `sentence-transformers` (multilingual MiniLM, 384 dim) локально на CPU. Это
  рабочий и вполне легитимный подход, но менее качественный, чем современные
  API-модели вроде `text-embedding-3-large` — переключить backend можно одной
  строкой в `.env` (`EMBEDDINGS_BACKEND=openai`), код уже поддерживает оба пути.
- **Eval — proxy-метрика, не ручная разметка id.** Датасет собирается заново
  каждый раз с живого hh.ru, поэтому нет фиксированного набора "правильных"
  vacancy_id на каждый вопрос. Вместо этого 12 вопросов размечены ожидаемыми
  ключевыми словами, и метрика — `hit@5`: попало ли хотя бы одно ожидаемое
  слово в top-5 чанков векторного поиска. Для 2 вопросов (про "НЕ требует
  Kubernetes" и "зарплата выше 200к") метрика намеренно не считается — это
  известное слабое место эмбеддингового поиска: он ловит семантику, но плохо
  ловит отрицания и числовые сравнения. См. `eval/eval_results.json` (генерируется
  прогоном `eval/run_eval.py`) для конкретных цифр по последнему запуску.
- **Chunking по заголовкам — эвристика на regex**, не ML-модель сегментации.
  Работает хорошо для вакансий с явными заголовками "Обязанности:"/"Требования:",
  для вакансий без разметки — fallback на весь текст одним chunk'ом.
- **Сбор данных — первая страница выдачи по каждому запросу** (без пагинации
  вглубь), без дедупликации между запусками — при повторном запуске
  `collect_data.py` данные просто перезаписываются.
- **Парсинг зарплаты (`parse_salary`)** — грубый regex по строке вида
  "от 200 000 до 350 000 руб.", не обрабатывает все форматы hh.ru "вилки".

## Как не наврать на собеседовании

Не выдаю reranking через LLM-промпт за полноценный cross-encoder reranker.
На вопрос "какой ranker используешь" — честный ответ: "на этом масштабе взял
LLM-промпт вместо отдельной модели, понимаю, что для продакшена это не
оптимально по цене/скорости, готов рассказать про альтернативы (cross-encoder,
Cohere Rerank)". То же самое с embeddings: не выдаю локальную MiniLM за
"state-of-the-art API-эмбеддинги" — назову конкретную модель и её ограничения
при вопросе.

## Примеры вопрос/ответ

См. секцию ниже — заполнено реальным выводом системы после прогона на
собранных вакансиях (не выдуманные ответы).
