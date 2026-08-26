#!/usr/bin/env python3
"""Этапы 2-3 плана: читает data/vacancies_raw.json, режет описания на chunks,
считает embeddings и сохраняет всё в PostgreSQL + pgvector.
"""
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.collectors.hh_collector import parse_salary  # noqa: E402
from app.db import Chunk, Vacancy, get_session_factory, init_db  # noqa: E402
from app.rag.chunking import split_into_chunks  # noqa: E402
from app.rag.embeddings import embed_texts  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

ROOT = Path(__file__).resolve().parent.parent
IN_PATH = ROOT / "data" / "vacancies_raw.json"

EMBED_BATCH_SIZE = 32


def main() -> None:
    if not IN_PATH.exists():
        raise SystemExit(f"{IN_PATH} не найден — сначала запусти scripts/collect_data.py")

    records = json.loads(IN_PATH.read_text(encoding="utf-8"))
    logging.info("Загружено %d вакансий из %s", len(records), IN_PATH)

    init_db()
    Session = get_session_factory()

    total_chunks = 0
    with Session() as session:
        # Чистая перезагрузка: пересобираем базу с нуля из текущего data/vacancies_raw.json
        session.query(Chunk).delete()
        session.query(Vacancy).delete()
        session.commit()

        pending_chunks: list[tuple[Vacancy, str, str]] = []  # (vacancy, section, text)

        for rec in records:
            salary_from, salary_to, currency = parse_salary(rec.get("salary_text", ""))
            vacancy = Vacancy(
                id=rec["id"],
                title=rec["title"],
                url=rec["url"],
                employer=rec.get("employer", "не указан"),
                address=rec.get("address", ""),
                salary_text=rec.get("salary_text", "не указана"),
                salary_from=salary_from,
                salary_to=salary_to,
                currency=currency,
                is_remote=rec.get("is_remote", False),
                experience=rec.get("experience", ""),
                employment=rec.get("employment", ""),
                key_skills=", ".join(rec.get("key_skills", [])),
                description_raw=rec.get("description_raw", ""),
            )
            session.add(vacancy)

            chunks = split_into_chunks(rec.get("description_raw", ""))
            if not chunks:
                # Нет распознанных разделов — fallback: title как единственный chunk,
                # чтобы вакансия хотя бы находилась по названию/навыкам.
                fallback_text = f"{rec['title']}. Навыки: {', '.join(rec.get('key_skills', []))}"
                pending_chunks.append((vacancy, "other", fallback_text))
            else:
                for c in chunks:
                    pending_chunks.append((vacancy, c.section, c.text))

        session.flush()  # чтобы vacancy.id точно был закреплён перед вставкой chunks

        logging.info("Считаю embeddings для %d chunks...", len(pending_chunks))
        texts = [t for _, _, t in pending_chunks]
        embeddings: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[i : i + EMBED_BATCH_SIZE]
            embeddings.extend(embed_texts(batch))
            logging.info("  embeddings %d/%d", min(i + EMBED_BATCH_SIZE, len(texts)), len(texts))

        for (vacancy, section, text), emb in zip(pending_chunks, embeddings):
            session.add(Chunk(vacancy_id=vacancy.id, section=section, text=text, embedding=emb))
            total_chunks += 1

        session.commit()

    logging.info("Готово: %d вакансий, %d chunks сохранены в БД", len(records), total_chunks)


if __name__ == "__main__":
    main()
