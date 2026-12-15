"""Shared input validation helpers for the :mod:`tercih` package."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def validate_matrix(matrix: Iterable[Iterable[float]]) -> np.ndarray:
    """Return ``matrix`` as a finite, two-dimensional float array."""
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2:
        raise ValueError("decision matrix must be two-dimensional")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("decision matrix must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError("decision matrix must contain only finite numbers")
    return arr


def normalize_weights(weights: Iterable[float], n_criteria: int | None = None) -> np.ndarray:
    """Validate weights and rescale them to sum to 1.

    Weights must be non-negative and have a positive total. If ``n_criteria``
    is supplied, its length must match the number of weights.
    """
    arr = np.asarray(weights, dtype=float)
    if arr.ndim != 1:
        raise ValueError("weights must be one-dimensional")
    if arr.size == 0:
        raise ValueError("weights must not be empty")
    if n_criteria is not None and arr.size != n_criteria:
        raise ValueError(f"expected {n_criteria} weights, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("weights must contain only finite numbers")
    if np.any(arr < 0):
        raise ValueError("weights must be non-negative")
    total = float(arr.sum())
    if total <= 0:
        raise ValueError("weights must have a positive sum")
    return arr / total


def validate_benefit_mask(mask: Iterable[bool], n_criteria: int) -> np.ndarray:
    """Validate a boolean per-criterion mask and return a numpy array."""
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 1 or arr.size != n_criteria:
        raise ValueError(f"benefit mask must have length {n_criteria}")
    return arr
