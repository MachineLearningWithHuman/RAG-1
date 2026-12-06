import math

import pytest

from app.evaluation.ragas_evaluator import _finite_score


@pytest.mark.parametrize("raw, expected", [
    (0.0, 0.0), (0.5, 0.5), (1.0, 1.0),
    (1.0000000000000002, 1.0),   # rounding error seen from AnswerRelevancy
    (1.0000000000000004, 1.0),
    (-1e-17, 0.0),
])
def test_scores_in_range_or_within_rounding_are_accepted(raw, expected):
    assert _finite_score(raw) == expected


@pytest.mark.parametrize("raw", [1.01, 1.000001, -0.01, math.nan, math.inf, None, True])
def test_real_out_of_range_or_non_numeric_scores_are_rejected(raw):
    with pytest.raises(ValueError):
        _finite_score(raw)
