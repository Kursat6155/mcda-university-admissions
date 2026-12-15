"""Normalisation helpers for benefit and cost criteria."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ._validation import validate_benefit_mask, validate_matrix


def minmax_normalize(
    matrix: Iterable[Iterable[float]], benefit_mask: Iterable[bool]
) -> np.ndarray:
    """Min-max normalise every criterion to the interval ``[0, 1]``.

    Benefit criteria keep their direction: ``(x - min) / (max - min)``.
    Cost criteria are inverted: ``(max - x) / (max - min)``.
    A constant criterion has no discriminating information and maps to 0.
    """
    arr = validate_matrix(matrix)
    mask = validate_benefit_mask(benefit_mask, arr.shape[1])
    lows = arr.min(axis=0)
    highs = arr.max(axis=0)
    spans = highs - lows
    out = np.zeros_like(arr)
    varying = spans > 0
    benefit = mask & varying
    cost = (~mask) & varying
    if np.any(benefit):
        out[:, benefit] = (arr[:, benefit] - lows[benefit]) / spans[benefit]
    if np.any(cost):
        out[:, cost] = (highs[cost] - arr[:, cost]) / spans[cost]
    return out


def vector_normalize(matrix: Iterable[Iterable[float]]) -> np.ndarray:
    """Normalise each column by its Euclidean (vector) norm.

    A zero column maps to zeros to avoid division by zero.
    """
    arr = validate_matrix(matrix)
    norms = np.sqrt(np.sum(arr**2, axis=0))
    out = np.zeros_like(arr)
    nonzero = norms > 0
    if np.any(nonzero):
        out[:, nonzero] = arr[:, nonzero] / norms[nonzero]
    return out


def normalize(
    matrix: Iterable[Iterable[float]],
    method: str,
    benefit_mask: Iterable[bool],
) -> np.ndarray:
    """Dispatch to ``"minmax"`` or ``"vector"`` normalisation."""
    if method == "minmax":
        return minmax_normalize(matrix, benefit_mask)
    if method == "vector":
        return vector_normalize(matrix)
    raise ValueError(f"unknown normalisation method: {method!r}")
