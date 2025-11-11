import numba as nb
import numpy as np

@nb.jit(nogil=True, nopython=True)
def _jit_compute_alpha(x1: np.ndarray, x2: np.ndarray) -> float:
    """Computes the optimal merge ratio."""
    numerator = np.sum(x1 * (x1 + x2))
    denominator = np.sum((x1 + x2) ** 2)

    if denominator <= 1e-9:
        return 0.5

    a = numerator / denominator
    if a < 0:
        a = 0.0
    elif a > 1:
        a = 1.0
    return a

@nb.jit(nogil=True, nopython=True)
def _jit_compute_scores(
    x1: np.ndarray,
    x2: np.ndarray,
    alpha: float
) -> np.ndarray:
    """Computes the scores given two barycentric coordinates and an alpha."""
    return np.sqrt(2.0) * (-(1.0 - alpha) * x1 + alpha * x2)

@nb.jit(nogil=True, nopython=True)
def _jit_compute_rss(
    x1: np.ndarray,
    x2: np.ndarray,
) -> float:
    """Computes the RSS for merging two coordinates."""
    alpha = _jit_compute_alpha(x1, x2)
    scores = _jit_compute_scores(x1, x2, alpha)
    rss = (scores ** 2).sum()
    return rss

@nb.jit(nogil=True, nopython=True, parallel=True)
def _jit_pairwise_evaluate_subsimplex_projection(
    X: np.ndarray,
):
    """Computes the pairwise RSS matrix for all (p, p) leaf nodes."""
    n, p = X.shape

    # Use np.inf as the fill value for nanargmin
    rss_flat = np.full((p * p,), np.inf, dtype=X.dtype) 

    for i in nb.prange(p * p):
        left = i // p
        right = i % p

        if right <= left:
            continue

        rss_flat[i] = _jit_compute_rss(X[:, left], X[:, right])

    return rss_flat.reshape((p, p))

@nb.jit(nogil=True, nopython=True, parallel=True)
def _jit_batch_evaluate_subsimplex_projection(
    X_batch: np.ndarray,
    x: np.ndarray,
):
    """Computes the RSS between for all nodes in X_batch and the node x."""
    n, p_active = X_batch.shape

    rss = np.full((p_active,), np.nan, dtype=X_batch.dtype)

    for i in nb.prange(p_active):
        rss[i] = _jit_compute_rss(X_batch[:, i], x)

    return rss