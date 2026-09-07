"""Clustering Algorithms & Mathematical Compatibility Guards for RAM-H1200 Stage 5.

Implements modular, reproducible clustering methods:
- Agglomerative Hierarchical Clustering (Ward, Average, Complete)
- K-Means Clustering with deterministic initialization
- Mathematical compatibility guards (e.g. forbidding Ward linkage with cosine metric)
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics.pairwise import pairwise_distances

logger = logging.getLogger("patient_stratification")


class HierarchicalClusterer:
    """Wrapper for Agglomerative Hierarchical Clustering with strict compatibility guards."""

    def __init__(
        self,
        n_clusters: int = 3,
        linkage: str = "ward",
        metric: str = "euclidean",
    ):
        self.n_clusters = n_clusters
        self.linkage = linkage.lower()
        self.metric = metric.lower()

        # Compatibility guard: Ward linkage mathematically requires Euclidean distance
        if self.linkage == "ward" and self.metric != "euclidean":
            raise ValueError(
                f"Mathematical incompatibility: Ward linkage requires Euclidean distance, got metric='{self.metric}'"
            )

        if self.linkage not in ["ward", "average", "complete", "single"]:
            raise ValueError(f"Unsupported linkage: '{self.linkage}'")

        if self.linkage == "ward":
            self.model = AgglomerativeClustering(
                n_clusters=self.n_clusters,
                linkage="ward",
            )
        else:
            self.model = AgglomerativeClustering(
                n_clusters=self.n_clusters,
                linkage=self.linkage,
                metric=self.metric,
            )

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fits hierarchical clustering and returns cluster labels."""
        if not isinstance(X, np.ndarray) or X.ndim != 2:
            raise ValueError(f"Input X must be a 2D numpy array, got {type(X)}")
        if np.isnan(X).any() or np.isinf(X).any():
            raise ValueError("Input X contains NaN or Inf values")
        if len(X) < self.n_clusters:
            raise ValueError(f"Sample count {len(X)} must be >= n_clusters {self.n_clusters}")

        return self.model.fit_predict(X)

    def fit(self, X: np.ndarray):
        """Fits hierarchical clustering."""
        self.fit_predict(X)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Alias for fit_predict."""
        return self.fit_predict(X)



class KMeansClusterer:
    """Wrapper for K-Means Clustering with deterministic initialization."""

    def __init__(
        self,
        n_clusters: int = 3,
        n_init: int = 10,
        random_state: int = 42,
    ):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.random_state = random_state
        self.model = KMeans(
            n_clusters=self.n_clusters,
            n_init=self.n_init,
            random_state=self.random_state,
        )

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fits K-Means and returns cluster labels."""
        if not isinstance(X, np.ndarray) or X.ndim != 2:
            raise ValueError(f"Input X must be a 2D numpy array, got {type(X)}")
        if np.isnan(X).any() or np.isinf(X).any():
            raise ValueError("Input X contains NaN or Inf values")
        if len(X) < self.n_clusters:
            raise ValueError(f"Sample count {len(X)} must be >= n_clusters {self.n_clusters}")

        return self.model.fit_predict(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Alias for fit_predict / model.predict."""
        return self.model.predict(X)


# Aliases
AgglomerativeClusterer = HierarchicalClusterer


def fit_predict_clusters(
    X: np.ndarray,
    method: str = "hierarchical_ward",
    n_clusters: int = 3,
    metric: str = "euclidean",
    random_state: int = 42,
    n_init: int = 10,
) -> np.ndarray:
    """Universal dispatch function for patient-level clustering.

    Args:
        X: Feature matrix of shape (N_patients, D).
        method: Clustering method name.
        n_clusters: Number of clusters (k).
        metric: Distance metric ('euclidean' or 'cosine').
        random_state: Random seed for stochastic algorithms.
        n_init: Number of initializations for K-Means.

    Returns:
        1D array of integer cluster labels of shape (N_patients,).
    """
    method_lower = method.lower()
    if method_lower in ["hierarchical_ward", "ward"]:
        clusterer = HierarchicalClusterer(n_clusters=n_clusters, linkage="ward", metric="euclidean")
        return clusterer.fit_predict(X)
    elif method_lower in ["hierarchical_average", "average"]:
        clusterer = HierarchicalClusterer(n_clusters=n_clusters, linkage="average", metric=metric)
        return clusterer.fit_predict(X)
    elif method_lower in ["hierarchical_complete", "complete"]:
        clusterer = HierarchicalClusterer(n_clusters=n_clusters, linkage="complete", metric=metric)
        return clusterer.fit_predict(X)
    elif method_lower == "kmeans":
        clusterer = KMeansClusterer(n_clusters=n_clusters, n_init=n_init, random_state=random_state)
        return clusterer.fit_predict(X)
    else:
        raise ValueError(f"Unsupported clustering method: '{method}'")


fit_predict_clustering = fit_predict_clusters

