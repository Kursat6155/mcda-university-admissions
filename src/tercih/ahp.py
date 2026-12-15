"""Analytic Hierarchy Process (AHP) weights and consistency checks."""

from __future__ import annotations

import warnings
from collections.abc import Iterable

import numpy as np

from ._validation import normalize_weights

# Saaty's random consistency index for n = 1..10 (Saaty, 1980).
RANDOM_INDEX: dict[int, float] = {
    1: 0.00,
    2: 0.00,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
    10: 1.49,
}


def validate_pairwise(matrix: Iterable[Iterable[float]]) -> np.ndarray:
    """Validate a positive, reciprocal pairwise comparison matrix."""
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError("pairwise comparison matrix must be square")
    n = arr.shape[0]
    if n == 0:
        raise ValueError("pairwise comparison matrix must not be empty")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0):
        raise ValueError("pairwise comparison entries must be positive and finite")
    if not np.allclose(np.diag(arr), 1.0, rtol=0.0, atol=1e-8):
        raise ValueError("pairwise comparison matrix must have ones on the diagonal")
    if not np.allclose(arr * arr.T, 1.0, rtol=1e-6, atol=1e-6):
        raise ValueError("pairwise comparison matrix must be reciprocal")
    return arr


def geometric_mean_weights(matrix: Iterable[Iterable[float]]) -> np.ndarray:
    """Approximate AHP weights with the row geometric mean method."""
    arr = validate_pairwise(matrix)
    n = arr.shape[0]
    log_means = np.mean(np.log(arr), axis=1)
    geo = np.exp(log_means)
    return normalize_weights(geo, n)


def eigenvector_weights(matrix: Iterable[Iterable[float]]) -> np.ndarray:
    """Compute AHP weights from the principal right eigenvector."""
    arr = validate_pairwise(matrix)
    n = arr.shape[0]
    if n == 1:
        return np.array([1.0])
    eigenvalues, eigenvectors = np.linalg.eig(arr)
    index = int(np.argmax(eigenvalues.real))
    vector = np.abs(np.real(eigenvectors[:, index]))
    return normalize_weights(vector, n)


def principal_eigenvalue(matrix: Iterable[Iterable[float]]) -> float:
    """Return the largest real eigenvalue of a pairwise matrix."""
    arr = validate_pairwise(matrix)
    if arr.shape[0] == 1:
        return 1.0
    eigenvalues = np.linalg.eigvals(arr)
    return float(np.max(eigenvalues.real))


def consistency_index(matrix: Iterable[Iterable[float]]) -> float:
    """Return Saaty's consistency index ``CI = (lambda_max - n) / (n - 1)``."""
    arr = validate_pairwise(matrix)
    n = arr.shape[0]
    if n <= 1:
        return 0.0
    lambda_max = principal_eigenvalue(arr)
    return max(0.0, (lambda_max - n) / (n - 1))


def random_index(n: int) -> float:
    """Return Saaty's random consistency index for ``n`` in 1..10."""
    if n not in RANDOM_INDEX:
        raise ValueError(f"random index is tabulated only for n=1..10, got {n}")
    return RANDOM_INDEX[n]


def consistency_ratio(matrix: Iterable[Iterable[float]]) -> float:
    """Return the consistency ratio ``CR = CI / RI`` (0 for n <= 2)."""
    arr = validate_pairwise(matrix)
    n = arr.shape[0]
    ri = random_index(n)
    if ri == 0:
        return 0.0
    return consistency_index(arr) / ri


def consistency_report(
    matrix: Iterable[Iterable[float]], threshold: float = 0.10, warn: bool = True
) -> dict[str, float | int | bool]:
    """Return eigenvalue, CI, RI and CR; warn when ``CR > threshold``."""
    arr = validate_pairwise(matrix)
    n = arr.shape[0]
    lambda_max = principal_eigenvalue(arr)
    ci = 0.0 if n <= 1 else max(0.0, (lambda_max - n) / (n - 1))
    ri = random_index(n)
    cr = 0.0 if ri == 0 else ci / ri
    consistent = cr <= threshold
    if warn and not consistent:
        warnings.warn(
            f"Pairwise comparison matrix is inconsistent (CR={cr:.3f} > {threshold:.2f})",
            UserWarning,
            stacklevel=2,
        )
    return {
        "lambda_max": lambda_max,
        "n": n,
        "ci": ci,
        "ri": ri,
        "cr": cr,
        "consistent": consistent,
    }


def ahp_weights(
    matrix: Iterable[Iterable[float]],
    method: str = "eigenvector",
    warn: bool = True,
    threshold: float = 0.10,
) -> np.ndarray:
    """Derive AHP weights and optionally warn when consistency is poor."""
    if method == "eigenvector":
        weights = eigenvector_weights(matrix)
    elif method == "geometric":
        weights = geometric_mean_weights(matrix)
    else:
        raise ValueError(f"unknown AHP weight method: {method!r}")
    consistency_report(matrix, threshold=threshold, warn=warn)
    return weights
