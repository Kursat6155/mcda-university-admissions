"""Tests for AHP weights and consistency checks."""

from __future__ import annotations

import numpy as np
import pytest

from tercih import (
    RANDOM_INDEX,
    ahp_weights,
    consistency_index,
    consistency_ratio,
    consistency_report,
    eigenvector_weights,
    geometric_mean_weights,
    random_index,
)


def test_ahp_perfectly_consistent_matrix_recovers_weights_exactly():
    # Saaty-style consistent matrix: w = [4/7, 2/7, 1/7], a_ij = w_i / w_j.
    matrix = np.array(
        [
            [1.0, 2.0, 4.0],
            [0.5, 1.0, 2.0],
            [0.25, 0.5, 1.0],
        ]
    )
    expected = np.array([4.0 / 7.0, 2.0 / 7.0, 1.0 / 7.0])

    assert np.allclose(eigenvector_weights(matrix), expected, atol=1e-12)
    assert np.allclose(geometric_mean_weights(matrix), expected, atol=1e-12)
    assert np.allclose(ahp_weights(matrix, method="eigenvector"), expected, atol=1e-12)
    assert np.allclose(ahp_weights(matrix, method="geometric"), expected, atol=1e-12)
    assert consistency_index(matrix) == pytest.approx(0.0, abs=1e-12)
    assert consistency_ratio(matrix) == pytest.approx(0.0, abs=1e-12)
    report = consistency_report(matrix, warn=False)
    assert report["cr"] == pytest.approx(0.0, abs=1e-12)
    assert report["consistent"] is True


def test_random_index_table_n_1_to_10():
    assert sorted(RANDOM_INDEX) == list(range(1, 11))
    assert random_index(1) == 0.0
    assert random_index(2) == 0.0
    assert random_index(3) == pytest.approx(0.58)
    assert random_index(4) == pytest.approx(0.90)
    assert random_index(10) == pytest.approx(1.49)
    with pytest.raises(ValueError):
        random_index(11)


def test_inconsistent_matrix_warns_and_has_cr_above_threshold():
    # Cyclic preferences: A > B > C > A, strongly inconsistent.
    matrix = [
        [1.0, 9.0, 1.0 / 9.0],
        [1.0 / 9.0, 1.0, 9.0],
        [9.0, 1.0 / 9.0, 1.0],
    ]
    report = consistency_report(matrix, warn=False)
    assert report["cr"] > 0.10
    assert report["consistent"] is False
    with pytest.warns(UserWarning, match="inconsistent"):
        ahp_weights(matrix)
    assert ahp_weights(matrix, warn=False).sum() == pytest.approx(1.0)


def test_unknown_ahp_method_and_non_reciprocal_matrix_raise():
    matrix = [[1.0, 2.0], [2.0, 1.0]]
    with pytest.raises(ValueError):
        ahp_weights(matrix, warn=False, method="magic")
    with pytest.raises(ValueError):
        consistency_index([[1.0, 2.0], [3.0, 1.0]])
