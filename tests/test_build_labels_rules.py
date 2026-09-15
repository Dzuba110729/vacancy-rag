from eval.build_labels import _match


def _vacancy(**overrides) -> dict:
    base = {
        "id": "1",
        "title": "AI-инженер",
        "description_raw": "Ищем инженера с опытом PyTorch и LLM",
        "key_skills": [],
        "is_remote": False,
        "address": "Москва",
        "experience": "3–6 лет",
    }
    base.update(overrides)
    return base


def test_text_any_matches_when_any_pattern_found():
    v = _vacancy()
    assert _match(v, {"type": "text_any", "patterns": [r"pytorch"]}, {}) is True
    assert _match(v, {"type": "text_any", "patterns": [r"tensorflow"]}, {}) is False


def test_text_any_not_requires_include_and_no_exclude():
    v = _vacancy(description_raw="Нужен Docker, Kubernetes не требуется")
    rule = {"type": "text_any_not", "include": [r"docker"], "exclude": [r"kubernetes"]}
    assert _match(v, rule, {}) is False  # kubernetes упомянут -> исключаем

    v2 = _vacancy(description_raw="Нужен Docker в проекте")
    assert _match(v2, rule, {}) is True


def test_remote_rule_reads_is_remote_field():
    assert _match(_vacancy(is_remote=True), {"type": "remote"}, {}) is True
    assert _match(_vacancy(is_remote=False), {"type": "remote"}, {}) is False


def test_salary_gte_uses_parsed_salary_cache():
    v = _vacancy()
    salary_by_id = {"1": (150000, 250000, "руб")}
    assert _match(v, {"type": "salary_gte", "value": 200000}, salary_by_id) is True
    assert _match(v, {"type": "salary_gte", "value": 300000}, salary_by_id) is False


def test_all_of_requires_every_sub_rule_to_match():
    v = _vacancy(is_remote=True, description_raw="Senior ML Engineer")
    rule = {"type": "all_of", "rules": [{"type": "remote"}, {"type": "text_any", "patterns": [r"senior"]}]}
    assert _match(v, rule, {}) is True

    v2 = _vacancy(is_remote=False, description_raw="Senior ML Engineer")
    assert _match(v2, rule, {}) is False
