"""Simple Additive Weighting (SAW) scoring and ranking."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ._validation import normalize_weights, validate_benefit_mask, validate_matrix
from .normalize import normalize


def saw_scores(
    matrix: Iterable[Iterable[float]],
    weights: Iterable[float],
    benefit_mask: Iterable[bool],
    normalization: str = "minmax",
) -> np.ndarray:
    """Compute Simple Additive Weighting scores for each alternative.

    The decision matrix is normalised with the requested method, then each
    row is combined with the normalised weight vector.
    """
    arr = validate_matrix(matrix)
    w = normalize_weights(weights, arr.shape[1])
    mask = validate_benefit_mask(benefit_mask, arr.shape[1])
    norm = normalize(arr, normalization, mask)
    return norm @ w


def rank_order(scores: Iterable[float]) -> np.ndarray:
    """Return alternative indices sorted from best (highest) to worst.

    Ties keep their original index order.
    """
    arr = np.asarray(scores, dtype=float)
    if arr.ndim != 1:
        raise ValueError("scores must be one-dimensional")
    return np.argsort(-arr, kind="stable")


def ranks(scores: Iterable[float]) -> np.ndarray:
    """Return 1-based competition ranks (1 is best) for ``scores``.

    Tied scores receive the same rank and the next rank is skipped.
    """
    arr = np.asarray(scores, dtype=float)
    if arr.ndim != 1:
        raise ValueError("scores must be one-dimensional")
    if arr.size == 0:
        return np.array([], dtype=int)
    order = rank_order(arr)
    result = np.empty(arr.size, dtype=int)
    result[order[0]] = 1
    for position in range(1, arr.size):
        current = order[position]
        previous = order[position - 1]
        if arr[current] == arr[previous]:
            result[current] = result[previous]
        else:
            result[current] = position + 1
    return result
