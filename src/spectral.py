"""Branching matrices and spectral radii (Sections 3.4.2 and 3.5)."""

import numpy as np


def branching_matrices(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """K(x) of eq. (10), shape (states, parent type e', excited type e).

    ``alpha`` and ``beta`` are indexed [parent type, parent state, excited type].
    """
    if np.any(beta <= 0) or np.any(alpha < 0):
        raise ValueError("kernels need alpha >= 0 and beta > 0")
    return np.moveaxis(alpha / beta, 1, 0)


def spectral_radius(matrix: np.ndarray) -> float:
    """Largest absolute eigenvalue."""
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def global_spectral_radius(matrices: np.ndarray, weights: np.ndarray) -> float:
    """Spectral radius of the marginalized matrix sum_x Pi(x) K(x) (Section 3.5)."""
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("state weights must sum to one")
    return spectral_radius(np.tensordot(weights, matrices, axes=1))
