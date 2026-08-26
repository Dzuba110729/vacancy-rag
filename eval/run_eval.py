#!/usr/bin/env python3
"""Этап 6 плана: мини-eval retrieval-качества на 10-15 вопросах.

Честно про метрику: у нас нет заранее размеченных "правильных" vacancy_id
(датасет собирается динамически с hh.ru, конкретный набор вакансий меняется
каждый день) — поэтому вместо classic hit@5 по id используем keyword-based
proxy: для каждого вопроса заданы ожидаемые ключевые слова, и метрика —
"попало ли хотя бы одно ожидаемое слово в top-5 chunks по векторному поиску".
Это слабее, чем eval с ручной разметкой id, но достаточно для pet-проекта,
чтобы численно показать разницу между векторным поиском и рерайтингом.
Для вопросов без осмысленных ключевых слов (q7, q8 — see questions.json)
метрика не считается, а факт слабого результата описан в README как
известное ограничение embeddings-based поиска.
"""
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag.pipeline import vector_search  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")

ROOT = Path(__file__).resolve().parent
QUESTIONS_PATH = ROOT / "questions.json"
RESULTS_PATH = ROOT / "eval_results.json"

TOP_K = 5


def hit(text: str, keywords: list[str]) -> bool:
    lowered = text.lower()
    return any(kw.lower() in lowered for kw in keywords)


def main() -> None:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    results = []
    scored_count = 0
    hits = 0

    for q in questions:
        top = vector_search(q["query"], top_n=TOP_K)
        combined_text = " ".join(r.text for r in top)
        keywords = q.get("expected_keywords", [])

        entry = {
            "id": q["id"],
            "query": q["query"],
            "note": q["note"],
            "top_vacancies": [
                {"vacancy_title": r.vacancy_title, "section": r.section, "distance": round(r.vector_distance, 4)}
                for r in top
            ],
        }

        if keywords:
            is_hit = hit(combined_text, keywords)
            entry["hit@5"] = is_hit
            scored_count += 1
            hits += int(is_hit)
        else:
            entry["hit@5"] = None  # намеренно не оцениваем (см. docstring)

        results.append(entry)
        status = "—" if entry["hit@5"] is None else ("HIT" if entry["hit@5"] else "MISS")
        logging.info("[%s] %s -> %s", q["id"], status, q["query"])

    summary = {
        "scored_questions": scored_count,
        "hits": hits,
        "hit_rate@5": round(hits / scored_count, 3) if scored_count else None,
        "total_questions": len(questions),
        "note": "hit_rate считается только по вопросам с заданными expected_keywords "
        "(см. questions.json) — q7/q8 намеренно исключены как известные слабые места.",
    }
    logging.info("\nИтог: %d/%d hit@5 = %s", hits, scored_count, summary["hit_rate@5"])

    RESULTS_PATH.write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logging.info("Подробности сохранены в %s", RESULTS_PATH)


if __name__ == "__main__":
    main()
