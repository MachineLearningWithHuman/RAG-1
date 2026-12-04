
from app.evaluation.metrics import (
    recall_at_k,
    precision_at_k,
    reciprocal_rank,
    ndcg_at_k
)


def test_recall():

    results = [
        {"metadata": {"start_index": 0}},
        {"metadata": {"start_index": 409}}
    ]

    assert recall_at_k(results, {0}, 2) == 1.0


def test_precision():

    results = [
        {"metadata": {"start_index": 0}},
        {"metadata": {"start_index": 409}}
    ]

    assert precision_at_k(results, {0}, 2) == 0.5


def test_mrr():

    results = [
        {"metadata": {"start_index": 409}},
        {"metadata": {"start_index": 0}}
    ]

    assert reciprocal_rank(results, {0}) == 0.5


def test_ndcg():

    results = [
        {"metadata": {"start_index": 0}},
        {"metadata": {"start_index": 409}}
    ]

    assert ndcg_at_k(results, {0}, 2) == 1.0
