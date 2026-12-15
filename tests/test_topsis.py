"""Tests for classical TOPSIS against hand-computed reference values."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tercih import ranks, topsis


def test_topsis_hand_checked_closeness_values():
    # Three alternatives, two benefit criteria, equal weights 0.5/0.5.
    # Column norms: sqrt(14) and sqrt(45).
    # Weighted normalized matrix:
    #   A = [1.5/sqrt(14), 1/sqrt(45)]
    #   B = [1/sqrt(14),   2/sqrt(45)]
    #   C = [0.5/sqrt(14), 2.5/sqrt(45)]
    # Ideal best = A on criterion 1, C on criterion 2.
    # Ideal worst = C on criterion 1, A on criterion 2.
    matrix = [[3.0, 2.0], [2.0, 4.0], [1.0, 5.0]]
    result = topsis(matrix, [0.5, 0.5], [True, True])

    sqrt14 = math.sqrt(14.0)
    sqrt45 = math.sqrt(45.0)

    d_plus_a = 1.5 / sqrt45
    d_minus_a = 1.0 / sqrt14
    expected_a = d_minus_a / (d_plus_a + d_minus_a)

    d_plus_b = math.sqrt((0.5 / sqrt14) ** 2 + (0.5 / sqrt45) ** 2)
    d_minus_b = math.sqrt((0.5 / sqrt14) ** 2 + (1.0 / sqrt45) ** 2)
    expected_b = d_minus_b / (d_plus_b + d_minus_b)

    d_plus_c = 1.0 / sqrt14
    d_minus_c = 1.5 / sqrt45
    expected_c = d_minus_c / (d_plus_c + d_minus_c)

    assert result.closeness == pytest.approx(
        [expected_a, expected_b, expected_c], abs=1e-12
    )
    assert result.d_plus == pytest.approx([d_plus_a, d_plus_b, d_plus_c], abs=1e-12)
    assert result.d_minus == pytest.approx(
        [d_minus_a, d_minus_b, d_minus_c], abs=1e-12
    )
    assert result.ideal_best == pytest.approx(
        [1.5 / sqrt14, 2.5 / sqrt45], abs=1e-12
    )
    assert result.ideal_worst == pytest.approx(
        [0.5 / sqrt14, 1.0 / sqrt45], abs=1e-12
    )
    # Hand-checked ordering: B (approx 0.5668) > A (approx 0.5445) > C (approx 0.4555).
    assert list(ranks(result.closeness)) == [2, 1, 3]
    assert result.closeness[1] == pytest.approx(0.5668, abs=1e-4)
    assert result.closeness[0] == pytest.approx(0.5445, abs=1e-4)
    assert result.closeness[2] == pytest.approx(0.4555, abs=1e-4)


def test_topsis_cost_criterion_uses_minimum_as_ideal_best():
    matrix = [[10.0], [20.0]]
    result = topsis(matrix, [1.0], [False])
    assert result.closeness == pytest.approx([1.0, 0.0], abs=1e-12)


def test_topsis_mixed_benefit_and_cost_matches_manual_calculation():
    # Alternative A has the best benefit and the best (lowest) cost.
    matrix = [[10.0, 5.0], [4.0, 20.0]]
    result = topsis(matrix, [0.5, 0.5], [True, False])
    assert result.closeness[0] == pytest.approx(1.0, abs=1e-12)
    assert result.closeness[1] == pytest.approx(0.0, abs=1e-12)
    assert np.all(result.closeness >= 0.0)
    assert np.all(result.closeness <= 1.0)
