import pytest

from app.collectors.hh_collector import parse_salary


@pytest.mark.parametrize(
    "text,expected",
    [
        ("от 200 000 до 350 000 руб.", (200000, 350000, "руб")),
        ("до 300 000 руб.", (None, 300000, "руб")),
        ("от 3 000 USD", (3000, None, "USD")),
        ("не указана", (None, None, None)),
        ("", (None, None, None)),
    ],
)
def test_parse_salary_cases(text, expected):
    assert parse_salary(text) == expected


def test_parse_salary_single_number_without_ot_do_goes_to_from():
    salary_from, salary_to, _ = parse_salary("150 000 руб.")
    assert salary_from == 150000
    assert salary_to is None
