"""One-at-a-time weight sensitivity analysis and rank-reversal detection."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from ._validation import normalize_weights, validate_benefit_mask, validate_matrix
from .topsis import topsis
from .weighted_sum import ranks, saw_scores


@dataclass(frozen=True)
class Perturbation:
    """Outcome of perturbing one criterion's weight."""

    criterion_index: int
    criterion: str
    delta: float
    weight: float
    weights: np.ndarray
    scores: np.ndarray
    ranks: np.ndarray
    rank_changes: np.ndarray
    reversals: list[tuple[int, int]]


@dataclass(frozen=True)
class SensitivityResult:
    """Baseline scores/ranks plus all one-at-a-time perturbation outcomes."""

    base_scores: np.ndarray
    base_ranks: np.ndarray
    perturbations: list[Perturbation]


def perturb_weights(
    weights: Iterable[float], index: int, delta: float
) -> np.ndarray:
    """Increase one weight by ``delta`` and rescale the others proportionally.

    The resulting weights stay non-negative and sum to 1. Raises ``ValueError``
    if the perturbation would make the adjusted weight negative or exceed 1.
    """
    w = normalize_weights(weights)
    n = w.size
    if index < 0 or index >= n:
        raise IndexError(f"criterion index {index} out of range for {n} criteria")
    new_value = float(w[index] + delta)
    if new_value < -1e-12 or new_value > 1.0 + 1e-12:
        raise ValueError("perturbed weight must stay within [0, 1]")
    new_value = min(1.0, max(0.0, new_value))
    result = np.zeros_like(w)
    remaining = 1.0 - w[index]
    if remaining <= 1e-15:
        result[index] = 1.0
        return result
    scale = (1.0 - new_value) / remaining
    result = w * scale
    result[index] = new_value
    return normalize_weights(result, n)


def detect_rank_reversals(
    base_ranks: Iterable[int], new_ranks: Iterable[int]
) -> list[tuple[int, int]]:
    """Return index pairs whose relative ordering flipped between two rankings."""
    base = np.asarray(base_ranks)
    new = np.asarray(new_ranks)
    if base.shape != new.shape or base.ndim != 1:
        raise ValueError("rank arrays must be one-dimensional and the same length")
    reversals: list[tuple[int, int]] = []
    for i in range(base.size):
        for j in range(i + 1, base.size):
            before = base[i] - base[j]
            after = new[i] - new[j]
            if before * after < 0:
                reversals.append((i, j))
    return reversals


def _scores_for_method(
    matrix: np.ndarray,
    weights: np.ndarray,
    benefit_mask: np.ndarray,
    method: str,
) -> np.ndarray:
    if method in ("saw", "weighted_sum"):
        return saw_scores(matrix, weights, benefit_mask, normalization="minmax")
    if method == "topsis":
        return topsis(matrix, weights, benefit_mask).closeness
    raise ValueError(f"unknown method: {method!r}")


def one_at_a_time(
    matrix: Iterable[Iterable[float]],
    weights: Iterable[float],
    benefit_mask: Iterable[bool],
    method: str = "topsis",
    deltas: Sequence[float] = (-0.10, -0.05, 0.05, 0.10),
    criteria_names: Sequence[str] | None = None,
) -> SensitivityResult:
    """Perturb each criterion weight by each delta and track rank changes.

    Other criteria are rescaled proportionally so weights always sum to 1.
    ``rank_changes = new_ranks - base_ranks`` (positive means a worse rank).
    """
    arr = validate_matrix(matrix)
    n_criteria = arr.shape[1]
    w = normalize_weights(weights, n_criteria)
    mask = validate_benefit_mask(benefit_mask, n_criteria)
    if criteria_names is None:
        names = [f"C{index + 1}" for index in range(n_criteria)]
    else:
        if len(criteria_names) != n_criteria:
            raise ValueError(f"expected {n_criteria} criteria names, got {len(criteria_names)}")
        names = list(criteria_names)

    base_scores = _scores_for_method(arr, w, mask, method)
    base_ranks = ranks(base_scores)
    perturbations: list[Perturbation] = []
    for index in range(n_criteria):
        for delta in deltas:
            delta = float(delta)
            if delta == 0.0:
                continue
            new_weights = perturb_weights(w, index, delta)
            scores = _scores_for_method(arr, new_weights, mask, method)
            new_ranks = ranks(scores)
            perturbations.append(
                Perturbation(
                    criterion_index=index,
                    criterion=names[index],
                    delta=delta,
                    weight=float(new_weights[index]),
                    weights=new_weights,
                    scores=scores,
                    ranks=new_ranks,
                    rank_changes=(new_ranks - base_ranks).astype(int),
                    reversals=detect_rank_reversals(base_ranks, new_ranks),
                )
            )
    return SensitivityResult(
        base_scores=base_scores,
        base_ranks=base_ranks,
        perturbations=perturbations,
    )
