"""tercih: open multi-criteria decision-support toolkit for university choices."""

from .ahp import (
    RANDOM_INDEX,
    ahp_weights,
    consistency_index,
    consistency_ratio,
    consistency_report,
    eigenvector_weights,
    geometric_mean_weights,
    principal_eigenvalue,
    random_index,
)
from .normalize import minmax_normalize, normalize, vector_normalize
from .sensitivity import (
    Perturbation,
    SensitivityResult,
    detect_rank_reversals,
    one_at_a_time,
    perturb_weights,
)
from .topsis import TopsisResult, topsis
from .weighted_sum import rank_order, ranks, saw_scores

__version__ = "0.1.0"

__all__ = [
    "RANDOM_INDEX",
    "Perturbation",
    "SensitivityResult",
    "TopsisResult",
    "__version__",
    "ahp_weights",
    "consistency_index",
    "consistency_ratio",
    "consistency_report",
    "detect_rank_reversals",
    "eigenvector_weights",
    "geometric_mean_weights",
    "minmax_normalize",
    "normalize",
    "one_at_a_time",
    "perturb_weights",
    "principal_eigenvalue",
    "random_index",
    "rank_order",
    "ranks",
    "saw_scores",
    "topsis",
    "vector_normalize",
]
