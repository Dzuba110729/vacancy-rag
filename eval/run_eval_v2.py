#!/usr/bin/env python3
"""Честный eval retrieval-качества: recall@5 и NDCG@5 на размеченных вопросах
(eval/questions_labeled.json, см. eval/build_labels.py) — ground truth это
заранее известный список релевантных vacancy_id, а не keyword-proxy по
найденному тексту (как в старом eval/run_eval.py).

Сравнивает "было" (только векторный поиск, старый пайплайн) и "стало"
(BM25 + вектор через RRF + bge-reranker, новый пайплайн) на одних и тех же
вопросах — чтобы в README можно было привести честную таблицу до/после.
"""
from __future__ import annotations

import json
import logging
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag.pipeline import SearchResult, search_and_rerank, vector_search  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")

ROOT = Path(__file__).resolve().parent
QUESTIONS_PATH = ROOT / "questions_labeled.json"
RESULTS_PATH = ROOT / "eval_results_v2.json"

TOP_K_VACANCIES = 5
FETCH_CHUNKS = 30  # с запасом, чтобы после dedup по вакансии хватило кандидатов на top-5


def dedup_to_vacancy_ids(results: list[SearchResult], k: int = TOP_K_VACANCIES) -> list[str]:
    """Список chunks -> ранжированный список уникальных vacancy_id (первое
    попадание чанка вакансии в списке определяет её позицию)."""
    seen: list[str] = []
    seen_set: set[str] = set()
    for r in results:
        if r.vacancy_id not in seen_set:
            seen_set.add(r.vacancy_id)
            seen.append(r.vacancy_id)
        if len(seen) >= k:
            break
    return seen


def recall_at_k(ranked_vacancy_ids: list[str], relevant_ids: list[str]) -> float:
    relevant = set(relevant_ids)
    hits = len(set(ranked_vacancy_ids) & relevant)
    return hits / len(relevant)


def ndcg_at_k(ranked_vacancy_ids: list[str], relevant_ids: list[str], k: int = TOP_K_VACANCIES) -> float:
    relevant = set(relevant_ids)
    dcg = sum(1.0 / math.log2(i + 1) for i, vid in enumerate(ranked_vacancy_ids[:k], start=1) if vid in relevant)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def run_baseline(query: str) -> list[str]:
    """До: только векторный поиск (pgvector), как в исходной версии проекта."""
    chunks = vector_search(query, top_n=FETCH_CHUNKS)
    return dedup_to_vacancy_ids(chunks)


def run_new(query: str) -> list[str]:
    """После: BM25 + вектор через RRF, затем bge-reranker."""
    chunks = search_and_rerank(query, top_n=20, top_k=FETCH_CHUNKS)
    return dedup_to_vacancy_ids(chunks)


def main() -> None:
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))

    results = []
    agg = {
        "baseline": {"recall": [], "ndcg": []},
        "new": {"recall": [], "ndcg": []},
    }

    for q in questions:
        relevant = q["relevant_vacancy_ids"]

        baseline_ranked = run_baseline(q["query"])
        new_ranked = run_new(q["query"])

        baseline_recall = recall_at_k(baseline_ranked, relevant)
        baseline_ndcg = ndcg_at_k(baseline_ranked, relevant)
        new_recall = recall_at_k(new_ranked, relevant)
        new_ndcg = ndcg_at_k(new_ranked, relevant)

        agg["baseline"]["recall"].append(baseline_recall)
        agg["baseline"]["ndcg"].append(baseline_ndcg)
        agg["new"]["recall"].append(new_recall)
        agg["new"]["ndcg"].append(new_ndcg)

        results.append(
            {
                "id": q["id"],
                "query": q["query"],
                "note": q["note"],
                "relevant_count": len(relevant),
                "baseline": {"top5_vacancy_ids": baseline_ranked, "recall@5": round(baseline_recall, 3), "ndcg@5": round(baseline_ndcg, 3)},
                "new": {"top5_vacancy_ids": new_ranked, "recall@5": round(new_recall, 3), "ndcg@5": round(new_ndcg, 3)},
            }
        )
        logging.info(
            "[%s] recall@5: %.2f -> %.2f | ndcg@5: %.2f -> %.2f | %s",
            q["id"], baseline_recall, new_recall, baseline_ndcg, new_ndcg, q["query"],
        )

    def mean(xs: list[float]) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    summary = {
        "questions": len(questions),
        "baseline": {
            "mean_recall@5": round(mean(agg["baseline"]["recall"]), 4),
            "mean_ndcg@5": round(mean(agg["baseline"]["ndcg"]), 4),
        },
        "new": {
            "mean_recall@5": round(mean(agg["new"]["recall"]), 4),
            "mean_ndcg@5": round(mean(agg["new"]["ndcg"]), 4),
        },
    }

    logging.info("\n=== Итог (%d вопросов) ===", len(questions))
    logging.info("До  (вектор):              recall@5=%.3f  ndcg@5=%.3f", summary["baseline"]["mean_recall@5"], summary["baseline"]["mean_ndcg@5"])
    logging.info("После (BM25+RRF+реранкер): recall@5=%.3f  ndcg@5=%.3f", summary["new"]["mean_recall@5"], summary["new"]["mean_ndcg@5"])

    RESULTS_PATH.write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    logging.info("\nПодробности сохранены в %s", RESULTS_PATH)


if __name__ == "__main__":
    main()
