import pytest

from app.rag.pipeline import rrf_merge


def test_item_present_in_both_lists_sums_both_contributions():
    vector_ranks = {1: 0, 2: 1}
    bm25_ranks = {1: 0, 3: 1}
    scores = rrf_merge([vector_ranks, bm25_ranks], k=60)

    expected_id1 = 1 / (60 + 0 + 1) + 1 / (60 + 0 + 1)
    assert scores[1] == pytest.approx(expected_id1)
    assert scores[1] > scores[2]  # id=1 в обоих списках должен обойти id=2 (только в одном)
    assert scores[1] > scores[3]


def test_item_only_in_one_list_still_gets_a_score():
    scores = rrf_merge([{}, {5: 0}], k=60)
    assert scores == {5: pytest.approx(1 / 61)}


def test_empty_rank_lists_return_empty_scores():
    assert rrf_merge([], k=60) == {}
    assert rrf_merge([{}, {}], k=60) == {}
