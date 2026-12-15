"""Classical TOPSIS (Technique for Order Preference by Similarity to Ideal Solution)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from ._validation import normalize_weights, validate_benefit_mask, validate_matrix
from .normalize import vector_normalize


@dataclass(frozen=True)
class TopsisResult:
    """Outputs of a classical TOPSIS evaluation."""

    closeness: np.ndarray
    d_plus: np.ndarray
    d_minus: np.ndarray
    weighted: np.ndarray
    ideal_best: np.ndarray
    ideal_worst: np.ndarray


def topsis(
    matrix: Iterable[Iterable[float]],
    weights: Iterable[float],
    benefit_mask: Iterable[bool],
) -> TopsisResult:
    """Run classical TOPSIS.

    Steps: vector normalisation, weight multiplication, ideal best/worst
    selection using benefit/cost directions, Euclidean distances, and the
    closeness coefficient ``C_i = d_i^- / (d_i^+ + d_i^-)``.
    """
    arr = validate_matrix(matrix)
    w = normalize_weights(weights, arr.shape[1])
    mask = validate_benefit_mask(benefit_mask, arr.shape[1])

    weighted = vector_normalize(arr) * w
    ideal_best = np.where(mask, weighted.max(axis=0), weighted.min(axis=0))
    ideal_worst = np.where(mask, weighted.min(axis=0), weighted.max(axis=0))

    d_plus = np.sqrt(np.sum((weighted - ideal_best) ** 2, axis=1))
    d_minus = np.sqrt(np.sum((weighted - ideal_worst) ** 2, axis=1))
    denominator = d_plus + d_minus
    closeness = np.full_like(d_plus, 0.5)
    nonzero = denominator > 0
    closeness[nonzero] = d_minus[nonzero] / denominator[nonzero]

    return TopsisResult(
        closeness=closeness,
        d_plus=d_plus,
        d_minus=d_minus,
        weighted=weighted,
        ideal_best=ideal_best,
        ideal_worst=ideal_worst,
    )
