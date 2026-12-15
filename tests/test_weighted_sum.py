"""Tests for SAW scoring and ranking."""

from __future__ import annotations

import numpy as np
import pytest

from tercih import rank_order, ranks, saw_scores


def test_saw_scores_hand_computed():
    # Benefit column [10, 5, 8] -> [1, 0, 0.6].
    # Cost column [5, 20, 10] -> [1, 0, 2/3].
    # Weights 0.6 and 0.4 give [1.0, 0.0, 0.626666...].
    matrix = [[10, 5], [5, 20], [8, 10]]
    scores = saw_scores(matrix, [0.6, 0.4], [True, False])
    expected = np.array([1.0, 0.0, 0.6 * 0.6 + 0.4 * (2.0 / 3.0)])
    assert np.allclose(scores, expected, atol=1e-12)


def test_ranks_and_rank_order():
    scores = np.array([1.0, 0.0, 47.0 / 75.0])
    assert list(rank_order(scores)) == [0, 2, 1]
    assert list(ranks(scores)) == [1, 3, 2]


def test_tied_scores_share_competition_rank():
    assert list(ranks([5.0, 5.0, 3.0])) == [1, 1, 3]


def test_weights_are_rescaled_to_sum_to_one():
    matrix = [[10, 5], [5, 20]]
    unit = saw_scores(matrix, [0.6, 0.4], [True, False])
    rescaled = saw_scores(matrix, [6.0, 4.0], [True, False])
    assert np.allclose(unit, rescaled, atol=1e-12)
    assert unit[0] == pytest.approx(1.0)
