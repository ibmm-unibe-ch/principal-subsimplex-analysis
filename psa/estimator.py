from __future__ import annotations
from typing import Dict, List, Optional

import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin

from .node import PSANode
from .utils_jit import (
    _jit_compute_scores,
    _jit_pairwise_evaluate_subsimplex_projection,
    _jit_batch_evaluate_subsimplex_projection
)

class PSA(BaseEstimator, TransformerMixin):
    """
    Principal Subsimplex Analysis (PSA-S)
    
    Implements PSA-S using an efficient O(n*p^3) hierarchical 
    clustering algorithm.

    Parameters
    ----------
    n_components : int, optional
        Number of components (modes of variation) to keep. 
        If None, all p-1 components are kept.

    Attributes
    ----------
    n_components_: int

    components_: np.ndarray
        (D, k) merge directions
    explained_variance_: np.ndarray
        (k,) RSS per merge
    explained_variance_ratio_: np.ndarray
        (k,)
    scores_: np.ndarray
        (n, k) scores from *training* data
    backward_mean_: np.ndarray
        (D,) final vertex
    root_node_: PSANode

    merges_: List[PSAnODE]
    """
    def __init__(
        self,
        n_components: Optional[int] = None,
        method="greedy",
        **method_kwargs,
    ):
        self.method = method
        self.method_kwargs = method_kwargs

        # --- Fitted Attributes ---
        self.n_components_: Optional[int] = n_components
        self.components_: np.ndarray = None # type: ignore
        self.explained_variance_: np.ndarray = None # type: ignore
        self.explained_variance_ratio_: np.ndarray = None # type: ignore
        self.scores_: np.ndarray = None # type: ignore
        self.backward_mean_: np.ndarray = None # type: ignore
        
        # --- Internal ---
        self.root_node_: PSANode = None # type: ignore
        self.merges_: List[PSANode] = [] # type: ignore

    def __fit_greedy__(self, X: np.ndarray, y: Optional[np.ndarray] = None):
        # --- 1. Validation ---
        X = np.asarray(X, dtype=float)
        n_samples, n_features = X.shape
        
        if not np.all(X >= -1e-12):
            raise ValueError("X must be non-negative (simplex).")
        if not np.allclose(X.sum(axis=1), 1, atol=1e-10):
            raise ValueError("Rows of X must sum to 1 (simplex).")
            
        V = np.eye(n_features, dtype=X.dtype)
        
        # --- 2. Initialize Nodes & State ---
        self.all_nodes_: Dict[int, PSANode] = {
            i: PSANode(i, X[:, i], V[i, :])
            for i in range(n_features)
        }
        self.active_nodes_: List[PSANode] = list(self.all_nodes_.values())

        # Max ID for p leaves + (p-1) internal nodes
        max_id = (n_features * 2) - 2 
        evaluation = np.full((max_id + 1, max_id + 1), np.inf, dtype=X.dtype)
        
        # --- 3. Run Initial O(n*p^3) Evaluation ---
        evaluation[:n_features, :n_features] = \
            _jit_pairwise_evaluate_subsimplex_projection(X)

        # --- 4. Run O(n*p^2) Hierarchical Merge Loop ---
        # We must run p-1 times to build the full tree
        for step in range(n_features - 1):
            # Find the best pair to merge (minimum RSS)
            left_id, right_id = np.unravel_index(
                np.nanargmin(evaluation), evaluation.shape
            )
            
            left_node = self.all_nodes_[int(left_id)]
            right_node = self.all_nodes_[int(right_id)]

            # 1. Perform the merge using the '+' operator
            new_node = left_node + right_node
            new_node.id = max(self.all_nodes_.keys()) + 1
            
            # 2. Update node tracking
            self.all_nodes_[new_node.id] = new_node
            self.active_nodes_.remove(left_node)
            self.active_nodes_.remove(right_node)
            self.active_nodes_.append(new_node)
            
            # 3. Invalidate rows/columns of the two merged nodes
            evaluation[left_id, :] = np.inf
            evaluation[:, left_id] = np.inf
            evaluation[right_id, :] = np.inf
            evaluation[:, right_id] = np.inf

            # 4. If not the last merge, compute new RSS values
            if step < n_features - 2:
                # Get barycentric coords of *other* active nodes
                X_active = np.stack(
                    [n.x for n in self.active_nodes_ if n.id != new_node.id], 
                    axis=1
                )
                
                # Compute RSS from new node to all others
                new_eval = _jit_batch_evaluate_subsimplex_projection(
                    X_active, new_node.x
                )
                
                # 5. Update the evaluation matrix
                active_ids_other = [
                    n.id for n in self.active_nodes_ if n.id != new_node.id
                ]
                
                evaluation[active_ids_other, new_node.id] = new_eval
                evaluation[new_node.id, active_ids_other] = new_eval
                evaluation[new_node.id, new_node.id] = np.inf # Self-rss is invalid
        
        # --- 5. Finalize Fit ---
        self.root_node_ = self.active_nodes_[0]
        self.backward_mean_ = self.root_node_.v
        
        # Get all *internal* (merge) nodes
        internal_nodes = [
            n for n in self.all_nodes_.values() if not n.is_leaf()
        ]
        
        # Sort merges by RSS (importance). Highest RSS is Comp 1.
        self.merges_ = sorted(
            internal_nodes, key=lambda node: node.rss, reverse=True
        )
        
        max_comps = len(self.merges_)
        if self.n_components_ is None:
            self.n_components_ = max_comps
        else:
            self.n_components_ = min(self.n_components_, max_comps)
            
        # --- 6. Store Fitted Attributes ---
        merges_to_keep = self.merges_[:self.n_components_]
        
        self.components_ = np.stack(
            [node.merge_direction for node in merges_to_keep],
            axis=1
        )
        self.scores_ = np.stack(
            [node.scores for node in merges_to_keep],
            axis=1
        )
        
        all_rss = np.array([node.rss for node in self.merges_])
        self.explained_variance_ = all_rss[:self.n_components_]
        
        total_rss = np.sum(all_rss)
        if total_rss > 0:
            self.explained_variance_ratio_ = self.explained_variance_ / total_rss
        else:
            self.explained_variance_ratio_ = np.zeros_like(self.explained_variance_)

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> PSA:
        """
        Fit the PSA model on the compositional data X.
        
        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Compositional data (rows must sum to 1).
        y : None
            Ignored.
        """
        if self.method == "greedy":
            self.__fit_greedy__(X, y)
        else:
            raise NotImplementedError()

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Project new data X onto the fitted principal subsimplices.
        
        This is complex because merges in the tree don't occur in RSS order.
        We need to reconstruct the sequential merge process.
        
        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            New compositional data to transform.
            
        Returns
        -------
        np.ndarray, shape (n_samples, n_components_)
            The scores for X.
        """
        if not hasattr(self, 'merges_') or self.n_components_ is None:
            raise RuntimeError("This PSA instance is not fitted yet.")
            
        X = np.asarray(X, dtype=float)
        n_samples, n_features = X.shape
        
        if n_features != self.components_.shape[0]:
            raise ValueError(f"X has {n_features} features, but model was "
                            f"fit with {self.components_.shape[0]} features.")

        
        def compute_node_barycentric(node: PSANode, X_input: np.ndarray) -> np.ndarray:
            """
            Compute barycentric coordinate for this node's subsimplex given original X.
            
            For leaves: return the corresponding column of X
            For internal: sum of children's barycentric coordinates
            """
            if node.is_leaf():
                return X_input[:, node.id]
            
            # Recursively get left and right barycentric coords
            x_left = compute_node_barycentric(node.left, X_input)
            x_right = compute_node_barycentric(node.right, X_input)
            
            # This node's barycentric coord is the sum
            return x_left + x_right
        
        # Compute scores for each merge we're keeping
        scores_matrix = np.zeros((n_samples, self.n_components_))
        
        for i in range(self.n_components_):
            node = self.merges_[i]
            
            # Get barycentric coordinates for left and right children
            x_left = compute_node_barycentric(node.left, X)
            x_right = compute_node_barycentric(node.right, X)
            
            # Compute scores using the stored alpha
            scores = _jit_compute_scores(x_left, x_right, node.alpha)
            scores_matrix[:, i] = scores
            
        return scores_matrix

    def fit_transform(self, X: np.ndarray, y: Optional[np.ndarray] = None, **fit_params) -> np.ndarray:
        """
        Fit the model with X and apply the transformation.
        
        Parameters
        ----------
        X : np.ndarray, shape (n_samples, n_features)
            Compositional data.
        y : None
            Ignored.
            
        Returns
        -------
        np.ndarray, shape (n_samples, n_components_)
            The scores from the training data.
        """
        self.fit(X, y)
        return self.scores_