"""Сбор вакансий с hh.ru: список по поисковым запросам + полный текст карточки.

Основано на /Users/aleksej_dzyuba/poisk-work/hh_watcher/watch.py, который собирал
только заголовок/зарплату/ссылку для телеграм-уведомлений. Здесь тот же приём
(открываем страницу настоящим headless-браузером Playwright, т.к. прямой доступ
к api.hh.ru отдаёт 403) расширен: для каждой вакансии дополнительно открывается
карточка и вытаскивается полное описание, из которого потом нарезаются chunks.
"""
from __future__ import annotations

import logging
import re
import time
import urllib.parse
from dataclasses import dataclass, field

from playwright.sync_api import sync_playwright

logger = logging.getLogger(__name__)

SEARCH_URL = "https://hh.ru/search/vacancy"
VACANCY_URL = "https://hh.ru/vacancy/{id}"
UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/128.0 Safari/537.36"
)


@dataclass
class VacancyRecord:
    id: str
    title: str
    url: str
    employer: str = "не указан"
    address: str = ""
    salary_text: str = "не указана"
    is_remote: bool = False
    description_raw: str = ""
    key_skills: list[str] = field(default_factory=list)
    experience: str = ""
    employment: str = ""


def _search_page(page, query: str, area: str) -> dict[str, VacancyRecord]:
    results: dict[str, VacancyRecord] = {}
    params = {
        "text": query,
        "area": area,
        "order_by": "publication_time",
        "search_field": "name",
    }
    url = f"{SEARCH_URL}?{urllib.parse.urlencode(params)}"
    page.goto(url, timeout=30000)
    page.wait_for_timeout(2000)
    cards = page.locator('[data-qa="vacancy-serp__vacancy"]')
    count = cards.count()
    for i in range(count):
        card = cards.nth(i)
        title_el = card.locator('[data-qa="serp-item__title-text"]').first
        link_el = card.locator('[data-qa="serp-item__title"]').first
        employer_el = card.locator('[data-qa="vacancy-serp__vacancy-employer"]').first
        address_el = card.locator('[data-qa="vacancy-serp__vacancy-address"]').first
        salary_el = card.locator('[class*="compensation-labels"] > span').first
        remote_el = card.locator('[data-qa="vacancy-label-work-schedule-remote"]')

        if not title_el.count() or not link_el.count():
            continue

        clean_url = (link_el.get_attribute("href") or "").split("?")[0]
        vacancy_id = clean_url.rstrip("/").rsplit("/", 1)[-1]
        if not vacancy_id.isdigit():
            continue

        results[vacancy_id] = VacancyRecord(
            id=vacancy_id,
            title=title_el.inner_text(),
            url=clean_url,
            employer=employer_el.inner_text() if employer_el.count() else "не указан",
            address=address_el.inner_text() if address_el.count() else "",
            salary_text=salary_el.inner_text() if salary_el.count() else "не указана",
            is_remote=remote_el.count() > 0,
        )
    return results


def _fetch_description(page, vacancy: VacancyRecord) -> None:
    """Открывает карточку вакансии и дописывает полный текст описания."""
    try:
        page.goto(VACANCY_URL.format(id=vacancy.id), timeout=30000)
        page.wait_for_timeout(1500)
        desc_el = page.locator('[data-qa="vacancy-description"]').first
        if desc_el.count():
            vacancy.description_raw = desc_el.inner_text()

        skill_chips = page.locator('[data-qa="skills-element"]')
        vacancy.key_skills = [
            skill_chips.nth(i).inner_text() for i in range(skill_chips.count())
        ]

        exp_el = page.locator('[data-qa="vacancy-experience"]').first
        if exp_el.count():
            vacancy.experience = exp_el.inner_text()

        empl_el = page.locator('[data-qa="vacancy-view-employment-mode"]').first
        if empl_el.count():
            vacancy.employment = empl_el.inner_text()
    except Exception as exc:  # страница может не открыться, вакансия — исчезнуть
        logger.warning("Не удалось получить описание %s: %s", vacancy.id, exc)


def collect(
    queries: list[str],
    area: str = "1",
    max_pages: int | None = None,
    fetch_full_text: bool = True,
    delay_seconds: float = 1.0,
) -> list[VacancyRecord]:
    """Собирает вакансии по списку поисковых запросов hh.ru.

    max_pages здесь не используется для пагинации (упрощение — берём первую
    страницу выдачи по каждому запросу, этого достаточно для pet-проекта),
    но параметр оставлен в сигнатуре для явности конфигурации в .env.
    """
    all_results: dict[str, VacancyRecord] = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page(user_agent=UA)
        for query in queries:
            try:
                found = _search_page(page, query, area)
            except Exception as exc:
                logger.error("Ошибка поиска по запросу '%s': %s", query, exc)
                continue
            logger.info("Запрос '%s': найдено %d вакансий", query, len(found))
            all_results.update(found)
            time.sleep(delay_seconds)

        if fetch_full_text:
            for i, vacancy in enumerate(all_results.values(), start=1):
                _fetch_description(page, vacancy)
                logger.info(
                    "[%d/%d] описание получено: %s (%s)",
                    i, len(all_results), vacancy.title, vacancy.id,
                )
                time.sleep(delay_seconds)

        browser.close()
    return list(all_results.values())


NUMBER_RE = re.compile(r"\d[\d\s]*\d|\d")
CURRENCY_RE = re.compile(r"руб|USD|EUR|₽|\$|€", re.IGNORECASE)


def parse_salary(text: str) -> tuple[int | None, int | None, str | None]:
    """Грубый парсинг строки зарплаты hh.ru в (от, до, валюта). Упрощение.

    hh.ru отдаёт зарплату в нескольких форматах: "от 200 000 до 350 000 руб.",
    "до 300 000 руб.", "150 000 - 250 000 руб.", "от 3 000 USD". Полноценный
    парсер сюда не влезает (см. README, раздел "Ограничения") — берём просто
    первые 1-2 числа в строке и решаем по словам "от"/"до", что это.
    """
    if not text or "не указана" in text.lower():
        return None, None, None
    cleaned = text.replace("\xa0", " ")
    currency_match = CURRENCY_RE.search(cleaned)
    currency = currency_match.group(0) if currency_match else None

    numbers = [int(re.sub(r"\s", "", n, flags=re.UNICODE)) for n in NUMBER_RE.findall(cleaned)]
    if not numbers:
        return None, None, currency

    lowered = cleaned.lower()
    has_from = "от" in lowered
    has_to = "до" in lowered

    if len(numbers) >= 2:
        return numbers[0], numbers[1], currency
    if has_to and not has_from:
        return None, numbers[0], currency
    return numbers[0], None, currency
