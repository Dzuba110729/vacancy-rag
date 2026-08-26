#!/usr/bin/env python3
"""Этап 1 плана: собрать вакансии с hh.ru (список + полный текст) и сохранить
сырые данные в data/vacancies_raw.json. Отдельно от ingest, чтобы можно было
переигрывать chunking/embeddings без повторного похода на hh.ru.
"""
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.collectors.hh_collector import collect  # noqa: E402
from app.config import get_settings  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "vacancies_raw.json"


def main() -> None:
    settings = get_settings()
    logging.info("Поисковые запросы: %s", settings.hh_queries_list)
    records = collect(
        queries=settings.hh_queries_list,
        area=settings.hh_area,
        max_pages=settings.hh_max_pages,
        fetch_full_text=True,
    )
    logging.info("Собрано %d вакансий", len(records))

    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(
        json.dumps([asdict(r) for r in records], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    logging.info("Сохранено в %s", OUT_PATH)


if __name__ == "__main__":
    main()
