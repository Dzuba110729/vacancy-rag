from app.rag.chunking import MAX_CHUNK_CHARS, split_into_chunks


def test_known_sections_are_recognized():
    text = (
        "Обязанности:\nПисать код на Python и обучать модели\n\n"
        "Требования:\nОпыт работы с PyTorch от трёх лет\n\n"
        "Условия:\nДМС, гибкий график и удалённая работа"
    )
    chunks = split_into_chunks(text)
    sections = [c.section for c in chunks]
    assert sections == ["responsibilities", "requirements", "conditions"]
    assert "код на Python" in chunks[0].text


def test_no_headings_falls_back_to_single_other_chunk():
    text = "Просто длинный текст вакансии без узнаваемых заголовков разделов вообще."
    chunks = split_into_chunks(text)
    assert len(chunks) == 1
    assert chunks[0].section == "other"


def test_empty_description_returns_no_chunks():
    assert split_into_chunks("") == []
    assert split_into_chunks("   \n  ") == []


def test_too_short_section_is_dropped():
    text = "Обязанности:\nда\n\nТребования:\nОпыт работы с Python от трёх лет, знание SQL и Docker."
    chunks = split_into_chunks(text)
    sections = [c.section for c in chunks]
    assert "responsibilities" not in sections
    assert sections == ["requirements"]


def test_long_section_gets_split_into_multiple_chunks_same_section():
    # split_into_chunks схлопывает пустые строки внутри секции до склейки текста,
    # поэтому параграфы для fallback-разбиения разделяются буллетами (см. _split_long_text).
    bullet = "- Разработка ML-моделей и их внедрение в продакшн с использованием PyTorch."
    long_text = "\n".join([bullet] * 40)
    text = f"Обязанности:\n{long_text}"
    chunks = split_into_chunks(text)
    assert len(chunks) > 1
    assert all(c.section == "responsibilities" for c in chunks)
    assert all(len(c.text) <= MAX_CHUNK_CHARS for c in chunks)
