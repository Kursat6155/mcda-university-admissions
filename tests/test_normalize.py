"""Tests for min-max and vector normalisation."""

from __future__ import annotations

import numpy as np
import pytest

from tercih import minmax_normalize, vector_normalize


def test_minmax_benefit_and_cost_hand_computed():
    # Benefit column [1, 2, 3] -> [0, 0.5, 1].
    # Cost column [10, 20, 40] -> [1, 2/3, 0].
    matrix = [[1, 10], [2, 20], [3, 40]]
    result = minmax_normalize(matrix, [True, False])
    expected = np.array([[0.0, 1.0], [0.5, 2.0 / 3.0], [1.0, 0.0]])
    assert np.allclose(result, expected, atol=1e-12)


def test_minmax_constant_column_maps_to_zero():
    result = minmax_normalize([[5, 1], [5, 2], [5, 3]], [True, True])
    assert np.allclose(result[:, 0], 0.0)
    assert np.allclose(result[:, 1], [0.0, 0.5, 1.0])


def test_vector_normalization_hand_computed():
    # First column norm sqrt(3^2 + 4^2) = 5 -> [0.6, 0.8].
    # Second column [4, 0] has norm 4 -> [1, 0].
    result = vector_normalize([[3, 4], [4, 0]])
    expected = np.array([[0.6, 1.0], [0.8, 0.0]])
    assert np.allclose(result, expected, atol=1e-12)


def test_vector_normalization_zero_column_stays_zero():
    result = vector_normalize([[3, 0], [4, 0]])
    assert np.allclose(result, [[0.6, 0.0], [0.8, 0.0]], atol=1e-12)


def test_invalid_benefit_mask_raises():
    with pytest.raises(ValueError):
        minmax_normalize([[1, 2], [3, 4]], [True])
