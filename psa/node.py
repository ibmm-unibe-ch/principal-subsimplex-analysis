from __future__ import annotations
from typing import Optional, Set

import numpy as np

from .utils_jit import (
    _jit_compute_alpha,
    _jit_compute_scores
)

class PSANode:
    """
    A tree node representing a subsimplex.
    This replaces scipy.cluster.hierarchy.ClusterNode to remove dependency.
    """
    def __init__(
        self,
        id: int,
        x: np.ndarray,
        v: np.ndarray,
        alpha: Optional[float]=None,
        scores: Optional[np.ndarray]=None,
        merge_direction: Optional[np.ndarray]=None,
        left: Optional[PSANode]=None,
        right: Optional[PSANode]=None,
    ):
        self.id: int = id
        self.left: PSANode = left # type: ignore
        self.right: PSANode = right # type: ignore
        
        # PSA-specific data
        self.x: np.ndarray = x  # (n_samples,) barycentric coordinates for this group
        self.v: np.ndarray = v  # (n_features,) vertex in ambient space
        
        # Data for internal (merge) nodes
        self.alpha: float = alpha # type: ignore
        self.scores: np.ndarray = scores # type: ignore
        self.merge_direction: np.ndarray = merge_direction # type: ignore

    def is_leaf(self) -> bool:
        return self.left is None and self.right is None

    @property
    def mode(self) -> Optional[np.ndarray]:
        """The (n_samples, n_features) mode of variation."""
        if self.is_leaf() or self.scores is None or self.merge_direction is None:
            return None
        return np.outer(self.scores, self.merge_direction)

    @property
    def rss(self) -> float:
        """The Residual Sum of Squares for this merge."""
        if self.is_leaf() or self.scores is None:
            return 0.0 # Leaves have 0 RSS
        return (self.scores ** 2).sum()

    def get_leaf_ids(self) -> Set[int]:
        """Recursively get all original leaf IDs from this node's subtree."""
        if self.is_leaf():
            return {self.id}
        
        leaf_ids = set()
        if self.left:
            leaf_ids.update(self.left.get_leaf_ids())
        if self.right:
            leaf_ids.update(self.right.get_leaf_ids())
        return leaf_ids

    def __add__(self, other: PSANode) -> PSANode:
        """Overloads '+' to perform the PSA merge logic."""
        left, right = self, other

        alpha = _jit_compute_alpha(left.x, right.x)
        scores = _jit_compute_scores(left.x, right.x, alpha)

        # Sign flip check
        scores_max_id = np.argmax(np.abs(scores))
        if scores[scores_max_id] < 0:
            left, right = right, left
            alpha = 1.0 - alpha
            scores *= -1

        # Now compute merged coordinates with corrected left/right/alpha
        x = left.x + right.x
        v = alpha * left.v + (1.0 - alpha) * right.v

        # New merge direction
        merge_direction = right.v - left.v

        return self.__class__(
            -1,
            x, v, alpha, scores, merge_direction,
            left, right
        )

    def __repr__(self) -> str:
        if self.is_leaf():
            return f"PSANode(id={self.id}, leaf=True)"
        return f"PSANode(id={self.id}, rss={self.rss:.2f})"
