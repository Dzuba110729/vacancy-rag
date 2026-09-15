import pytest

from app.rag.pipeline import SearchResult
from eval.run_eval_v2 import dedup_to_vacancy_ids, ndcg_at_k, recall_at_k


def _result(chunk_id: int, vacancy_id: str) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        vacancy_id=vacancy_id,
        vacancy_title="t",
        employer="e",
        url="u",
        section="other",
        text="text",
    )


@pytest.mark.parametrize(
    "ranked,relevant,expected",
    [
        (["a", "b", "c"], ["a", "b", "c"], 1.0),
        (["a", "x", "y"], ["a", "b", "c"], 1 / 3),
        (["x", "y", "z"], ["a", "b"], 0.0),
    ],
)
def test_recall_at_k(ranked, relevant, expected):
    assert recall_at_k(ranked, relevant) == pytest.approx(expected)


def test_ndcg_at_k_perfect_ranking_scores_one():
    assert ndcg_at_k(["a", "b"], ["a", "b"], k=5) == pytest.approx(1.0)


def test_ndcg_at_k_worse_ranking_scores_lower_than_perfect():
    perfect = ndcg_at_k(["a", "b", "x", "x", "x"], ["a", "b"], k=5)
    worse = ndcg_at_k(["x", "x", "a", "b", "x"], ["a", "b"], k=5)
    assert worse < perfect


def test_dedup_to_vacancy_ids_keeps_first_occurrence_order():
    results = [_result(1, "v1"), _result(2, "v2"), _result(3, "v1"), _result(4, "v3")]
    assert dedup_to_vacancy_ids(results, k=5) == ["v1", "v2", "v3"]


def test_dedup_to_vacancy_ids_respects_k_limit():
    results = [_result(i, f"v{i}") for i in range(10)]
    assert len(dedup_to_vacancy_ids(results, k=3)) == 3
