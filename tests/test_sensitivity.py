"""Tests for one-at-a-time weight sensitivity and rank reversals."""

from __future__ import annotations

import numpy as np
import pytest

from tercih import detect_rank_reversals, one_at_a_time, perturb_weights


def test_perturb_weights_renormalizes_other_criteria_proportionally():
    # Raise w0 from 0.5 to 0.6; remaining weights scale by 0.4 / 0.5 = 0.8.
    new_weights = perturb_weights([0.5, 0.3, 0.2], 0, 0.1)
    assert np.allclose(new_weights, [0.6, 0.24, 0.16], atol=1e-12)
    assert new_weights.sum() == pytest.approx(1.0, abs=1e-12)


def test_perturb_weights_rejects_negative_result():
    with pytest.raises(ValueError):
        perturb_weights([0.5, 0.5], 0, -0.6)


def test_detect_rank_reversals_returns_flipped_pairs():
    assert detect_rank_reversals([1, 2, 3], [2, 1, 3]) == [(0, 1)]
    assert detect_rank_reversals([1, 2, 3], [1, 2, 3]) == []


def test_sensitivity_detects_expected_rank_reversal():
    # With weights 0.6/0.4, A wins; lowering criterion-1 weight by 0.2 flips A and B.
    matrix = [[10.0, 0.0], [0.0, 10.0]]
    result = one_at_a_time(
        matrix,
        [0.6, 0.4],
        [True, True],
        method="saw",
        deltas=(-0.2,),
    )
    assert list(result.base_ranks) == [1, 2]
    perturbation = result.perturbations[0]
    assert list(perturbation.ranks) == [2, 1]
    assert list(perturbation.rank_changes) == [1, -1]
    assert perturbation.reversals == [(0, 1)]
    assert perturbation.weights.sum() == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("method", ["saw", "topsis"])
def test_dominated_alternative_never_ranks_first_under_perturbations(method):
    # Columns are benefit, benefit, cost. D is strictly worse than A on every criterion.
    matrix = [
        [9.0, 9.0, 1.0],  # A
        [7.0, 8.0, 3.0],  # B
        [6.0, 5.0, 5.0],  # C
        [2.0, 2.0, 9.0],  # D (dominated by A)
    ]
    dominated_index = 3
    result = one_at_a_time(
        matrix,
        [0.4, 0.3, 0.3],
        [True, True, False],
        method=method,
        deltas=(-0.2, -0.1, 0.1, 0.2),
        criteria_names=["c1", "c2", "c3"],
    )
    assert result.base_ranks[dominated_index] != 1
    assert len(result.perturbations) == 3 * 4
    for perturbation in result.perturbations:
        assert perturbation.ranks[dominated_index] != 1
        assert perturbation.weights.sum() == pytest.approx(1.0, abs=1e-12)
        adjusted = perturbation.weights[perturbation.criterion_index]
        assert adjusted == pytest.approx(perturbation.weight, abs=1e-12)
