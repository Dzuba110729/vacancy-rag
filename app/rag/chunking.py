"""Разбиение полного текста вакансии на смысловые chunks по разделам.

Идея (этап 2 плана): не резать текст по N символов, а искать типовые
заголовки вакансий hh.ru ("Обязанности", "Требования", "Условия" и их
синонимы) и делать chunk = один раздел. Если разделы не находятся (часто
бывает у вакансий с "простынёй" текста без заголовков) — весь текст уходит
одним chunk'ом section="other", плюс fallback-нарезка по абзацам для очень
длинных текстов, чтобы embedding-модель не обрезала смысл.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

SECTION_PATTERNS: dict[str, list[str]] = {
    "responsibilities": [
        r"обязанности", r"чем предстоит заниматься", r"что нужно делать",
        r"задачи", r"чем.{0,15}занима",
    ],
    "requirements": [
        r"требования", r"мы ожидаем", r"наши ожидания", r"ожидаем от кандидата",
        r"необходимые навыки", r"что мы ждём", r"что мы ждем", r"кого мы ищем",
    ],
    "conditions": [
        r"условия", r"мы предлагаем", r"что мы предлагаем", r"предлагаем",
        r"бенефиты", r"почему у нас классно",
    ],
}

MAX_CHUNK_CHARS = 1200  # fallback-лимит для секций без чётких заголовков
MIN_CHUNK_CHARS = 15  # слишком короткие куски (заголовок без текста) не сохраняем


@dataclass
class Chunk:
    section: str
    text: str


def _classify_heading(line: str) -> str | None:
    lowered = line.strip().strip(":").lower()
    if not lowered or len(lowered) > 60:
        return None
    for section, patterns in SECTION_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, lowered):
                return section
    return None


def _split_long_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Режет длинный кусок по абзацам, стараясь не рвать предложения."""
    if len(text) <= max_chars:
        return [text]
    paragraphs = [p for p in re.split(r"\n\s*\n|\n(?=[-••])", text) if p.strip()]
    if not paragraphs:
        paragraphs = [text]

    parts: list[str] = []
    current = ""
    for p in paragraphs:
        candidate = (current + "\n" + p).strip() if current else p
        if len(candidate) > max_chars and current:
            parts.append(current.strip())
            current = p
        else:
            current = candidate
    if current.strip():
        parts.append(current.strip())
    return parts


def split_into_chunks(description_raw: str) -> list[Chunk]:
    """Основная функция chunking'а: заголовок-ориентированная нарезка + fallback."""
    if not description_raw or not description_raw.strip():
        return []

    lines = description_raw.splitlines()
    sections: list[tuple[str, list[str]]] = []
    current_section = "other"
    current_lines: list[str] = []

    for line in lines:
        heading = _classify_heading(line)
        if heading:
            if current_lines:
                sections.append((current_section, current_lines))
            current_section = heading
            current_lines = []
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_section, current_lines))

    chunks: list[Chunk] = []
    for section, section_lines in sections:
        text = "\n".join(line for line in section_lines if line.strip()).strip()
        if len(text) < MIN_CHUNK_CHARS:
            continue
        for part in _split_long_text(text):
            if len(part) >= MIN_CHUNK_CHARS:
                chunks.append(Chunk(section=section, text=part))

    return chunks
