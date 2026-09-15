#!/usr/bin/env python3
"""Строит eval/questions_labeled.json — вопросы с заранее известным списком
релевантных vacancy_id (ground truth), а не keyword-proxy по найденному тексту
(как в старом eval/run_eval.py).

Честно про источник разметки: ручной разметки экспертом взять неоткуда (это
pet-проект), поэтому ground truth строится детерминированно по самим данным
(data/vacancies_raw.json) — regex/keyword-правила по названию, описанию,
навыкам, либо точные структурные поля (is_remote, address, experience,
распарсенная зарплата через ту же app.collectors.hh_collector.parse_salary,
что использует ingest.py). Это честнее старого прокси: там проверялось
совпадение слова в *найденном* тексте (могло стать самоисполняющимся), здесь
релевантность вакансии определяется независимо от того, что вернёт поиск.
"""
from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.collectors.hh_collector import parse_salary  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT.parent / "data" / "vacancies_raw.json"
OUT_PATH = ROOT / "questions_labeled.json"

MIN_RELEVANT = 1
MAX_RELEVANT_FRACTION = 0.5  # если правило матчит больше половины корпуса — оно неинформативно


def _vacancy_text(v: dict) -> str:
    return "\n".join([v.get("title", ""), v.get("description_raw", ""), " ".join(v.get("key_skills") or [])])


def _match(v: dict, rule: dict, salary_by_id: dict) -> bool:
    kind = rule["type"]
    if kind == "text_any":
        text = _vacancy_text(v)
        return any(re.search(p, text, re.IGNORECASE) for p in rule["patterns"])
    if kind == "text_any_not":
        text = _vacancy_text(v)
        included = any(re.search(p, text, re.IGNORECASE) for p in rule["include"])
        excluded = any(re.search(p, text, re.IGNORECASE) for p in rule["exclude"])
        return included and not excluded
    if kind == "remote":
        return bool(v.get("is_remote"))
    if kind == "not_remote":
        return not v.get("is_remote")
    if kind == "city":
        return bool(re.search(rule["pattern"], v.get("address", "") or "", re.IGNORECASE))
    if kind == "experience_eq":
        return (v.get("experience", "") or "").strip() == rule["value"]
    if kind == "salary_gte":
        salary_from, salary_to, _ = salary_by_id[v["id"]]
        candidates = [x for x in (salary_from, salary_to) if x is not None]
        return bool(candidates) and max(candidates) >= rule["value"]
    if kind == "all_of":
        return all(_match(v, sub, salary_by_id) for sub in rule["rules"])
    raise ValueError(f"неизвестный тип правила: {kind}")


# id, вопрос, правило разметки, заметка про тип запроса
QUESTIONS: list[dict] = [
    {"id": "q01", "query": "Вакансии, где упоминается PyTorch", "note": "точная технология",
     "rule": {"type": "text_any", "patterns": [r"pytorch"]}},
    {"id": "q02", "query": "Вакансии, где упоминается TensorFlow", "note": "точная технология",
     "rule": {"type": "text_any", "patterns": [r"tensorflow"]}},
    {"id": "q03", "query": "Вакансии с опытом LLM или большими языковыми моделями", "note": "смысловой запрос",
     "rule": {"type": "text_any", "patterns": [r"\bllm\b", r"языковых модел", r"large language model", r"\bgpt\b"]}},
    {"id": "q04", "query": "Вакансии с опытом RAG (retrieval-augmented generation)", "note": "узкий термин",
     "rule": {"type": "text_any", "patterns": [r"\brag\b", r"retrieval.augmented", r"ретривал"]}},
    {"id": "q05", "query": "Вакансии, где требуется Kubernetes", "note": "точная технология",
     "rule": {"type": "text_any", "patterns": [r"kubernetes", r"\bk8s\b"]}},
    {"id": "q06", "query": "Вакансии, где требуется Docker", "note": "точная технология",
     "rule": {"type": "text_any", "patterns": [r"\bdocker\b"]}},
    {"id": "q07", "query": "Вакансии со знанием SQL и баз данных", "note": "смежный технический стек",
     "rule": {"type": "text_any", "patterns": [r"\bsql\b", r"postgres", r"clickhouse", r"базами? данных"]}},
    {"id": "q08", "query": "Вакансии по NLP (обработке естественного языка)", "note": "домен",
     "rule": {"type": "text_any", "patterns": [r"\bnlp\b", r"обработк\w* естественного языка"]}},
    {"id": "q09", "query": "Вакансии по компьютерному зрению", "note": "домен",
     "rule": {"type": "text_any", "patterns": [r"компьютерн\w* зрен", r"computer vision"]}},
    {"id": "q10", "query": "Вакансии с опытом MLOps", "note": "домен",
     "rule": {"type": "text_any", "patterns": [r"mlops"]}},
    {"id": "q11", "query": "Вакансии, где упоминается Airflow", "note": "точная технология",
     "rule": {"type": "text_any", "patterns": [r"airflow"]}},
    {"id": "q12", "query": "Вакансии, где упоминается Spark", "note": "точная технология",
     "rule": {"type": "text_any", "patterns": [r"\bspark\b"]}},
    {"id": "q13", "query": "Вакансии, где упоминается Kafka", "note": "точная технология",
     "rule": {"type": "text_any", "patterns": [r"kafka"]}},
    {"id": "q14", "query": "Вакансии с векторными базами данных", "note": "узкий термин, профиль проекта",
     "rule": {"type": "text_any", "patterns": [r"векторн\w* баз", r"vector database", r"faiss", r"milvus", r"qdrant", r"pinecone"]}},
    {"id": "q15", "query": "Вакансии с агентными системами (AI-агентами)", "note": "узкий термин",
     "rule": {"type": "text_any", "patterns": [r"агентн\w*", r"\bagentic\b", r"мультиагент"]}},
    {"id": "q16", "query": "Вакансии с распознаванием или синтезом речи", "note": "домен",
     "rule": {"type": "text_any", "patterns": [r"whisper", r"\btts\b", r"\basr\b", r"распознаван\w* речи", r"синтез\w* речи"]}},
    {"id": "q17", "query": "Вакансии, где упоминается C++", "note": "точная технология",
     "rule": {"type": "text_any", "patterns": [r"c\+\+"]}},
    {"id": "q18", "query": "Вакансии, где упоминается Java", "note": "точная технология",
     "rule": {"type": "text_any", "patterns": [r"\bjava\b(?!script)"]}},
    {"id": "q19", "query": "Вакансии, где упоминается GigaChat", "note": "точная технология (рос. LLM)",
     "rule": {"type": "text_any", "patterns": [r"gigachat"]}},
    {"id": "q20", "query": "Вакансии с удалённым форматом работы", "note": "структурное поле is_remote",
     "rule": {"type": "remote"}},
    {"id": "q21", "query": "Вакансии с работой из офиса (не удалённо)", "note": "структурное поле is_remote",
     "rule": {"type": "not_remote"}},
    {"id": "q22", "query": "Вакансии в Москве", "note": "структурное поле address",
     "rule": {"type": "city", "pattern": "Москв"}},
    {"id": "q23", "query": "Вакансии в Санкт-Петербурге", "note": "структурное поле address",
     "rule": {"type": "city", "pattern": "Петербург"}},
    {"id": "q24", "query": "Junior-вакансии или стажировки без опыта", "note": "грейд",
     "rule": {"type": "text_any", "patterns": [r"junior", r"стажат?[её]р", r"\bintern\b"]}},
    {"id": "q25", "query": "Senior-вакансии", "note": "грейд",
     "rule": {"type": "text_any", "patterns": [r"senior"]}},
    {"id": "q26", "query": "Вакансии тимлида или руководителя направления", "note": "грейд/роль",
     "rule": {"type": "text_any", "patterns": [r"team ?lead", r"тимлид", r"руководител\w* направлен"]}},
    {"id": "q27", "query": "Вакансии Data Engineer", "note": "роль",
     "rule": {"type": "text_any", "patterns": [r"data engineer", r"инженер\w* данных", r"инженер\w* по данным"]}},
    {"id": "q28", "query": "Вакансии Data Scientist", "note": "роль",
     "rule": {"type": "text_any", "patterns": [r"data scientist"]}},
    {"id": "q29", "query": "Вакансии с ДМС в условиях", "note": "секция conditions",
     "rule": {"type": "text_any", "patterns": [r"дмс"]}},
    {"id": "q30", "query": "Вакансии с гибким или гибридным графиком", "note": "секция conditions",
     "rule": {"type": "text_any", "patterns": [r"гибк\w* график", r"гибридн\w* формат", r"гибридн\w* график"]}},
    {"id": "q31", "query": "Вакансии с требуемым опытом 3-6 лет", "note": "структурное поле experience",
     "rule": {"type": "experience_eq", "value": "3–6 лет"}},
    {"id": "q32", "query": "Вакансии с требуемым опытом более 6 лет", "note": "структурное поле experience",
     "rule": {"type": "experience_eq", "value": "более 6 лет"}},
    {"id": "q33", "query": "Вакансии с зарплатой от 200 000 рублей", "note": "числовой фильтр — известное слабое место эмбеддингов",
     "rule": {"type": "salary_gte", "value": 200000}},
    {"id": "q34", "query": "Вакансии, где нужен Docker, но не требуется Kubernetes", "note": "составной запрос с отрицанием",
     "rule": {"type": "text_any_not", "include": [r"\bdocker\b"], "exclude": [r"kubernetes", r"\bk8s\b"]}},
    {"id": "q35", "query": "Вакансии с PostgreSQL", "note": "точная технология",
     "rule": {"type": "text_any", "patterns": [r"postgres"]}},
    {"id": "q36", "query": "Вакансии про генеративный ИИ (GenAI)", "note": "домен",
     "rule": {"type": "text_any", "patterns": [r"genai", r"generative ai", r"генеративн\w* (ии|искусственн)"]}},
    {"id": "q37", "query": "Вакансии с дообучением (fine-tuning) моделей", "note": "узкий термин",
     "rule": {"type": "text_any", "patterns": [r"fine.?tuning", r"дообучени\w* модел"]}},
    {"id": "q38", "query": "Senior-вакансии с удалённым форматом работы", "note": "составной запрос (грейд + формат)",
     "rule": {"type": "all_of", "rules": [{"type": "remote"}, {"type": "text_any", "patterns": [r"senior"]}]}},
    {"id": "q39", "query": "Вакансии со знанием английского языка", "note": "смысловой запрос про требования",
     "rule": {"type": "text_any", "patterns": [r"английск\w* язык", r"english"]}},
    {"id": "q40", "query": "Вакансии Machine Learning Engineer / ML-инженер", "note": "роль (широкий базовый запрос)",
     "rule": {"type": "text_any", "patterns": [r"machine learning engineer", r"ml.?инженер", r"ml engineer"]}},
]


def main() -> None:
    vacancies = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    total = len(vacancies)
    salary_by_id = {v["id"]: parse_salary(v.get("salary_text", "")) for v in vacancies}

    kept: list[dict] = []
    dropped: list[str] = []

    for q in QUESTIONS:
        matched = [v["id"] for v in vacancies if _match(v, q["rule"], salary_by_id)]
        fraction = len(matched) / total
        if len(matched) < MIN_RELEVANT or fraction > MAX_RELEVANT_FRACTION:
            dropped.append(f"{q['id']} ({q['query']!r}): {len(matched)}/{total} совпадений — отброшен")
            continue
        kept.append(
            {
                "id": q["id"],
                "query": q["query"],
                "note": q["note"],
                "relevant_vacancy_ids": sorted(matched),
                "relevant_count": len(matched),
            }
        )
        logging.info("[%s] %-70s -> %d релевантных вакансий из %d", q["id"], q["query"], len(matched), total)

    if dropped:
        logging.info("\nОтброшено (0 совпадений или > %d%% корпуса):", int(MAX_RELEVANT_FRACTION * 100))
        for line in dropped:
            logging.info("  %s", line)

    OUT_PATH.write_text(json.dumps(kept, ensure_ascii=False, indent=2), encoding="utf-8")
    logging.info("\nСохранено %d вопросов с разметкой в %s", len(kept), OUT_PATH)


if __name__ == "__main__":
    main()
