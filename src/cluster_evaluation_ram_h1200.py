"""Cluster Quality & Stability Evaluation Metrics for RAM-H1200 Stage 5.

Provides comprehensive evaluation of patient-level cluster candidates:
- Internal metrics: Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Score
- Cluster size sanity checks (flagging singletons and extreme imbalances)
- Subsampling / bootstrap stability (Adjusted Rand Index & Normalized Mutual Info)
- Permutation-invariant label agreement across representations and duplicate cohorts
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)

from clustering_ram_h1200 import fit_predict_clusters

logger = logging.getLogger("patient_stratification")


def compute_internal_cluster_metrics(
    X: np.ndarray,
    labels: np.ndarray,
    metric: str = "euclidean",
) -> dict[str, Any]:
    """Computes internal clustering quality metrics and cluster size distribution.

    Args:
        X: Feature matrix of shape (N_patients, D).
        labels: 1D array of cluster labels.
        metric: Distance metric for silhouette calculation ('euclidean' or 'cosine').

    Returns:
        Dictionary of scores, cluster sizes, and sanity flags.
    """
    n_samples = len(X)
    unique_labels = np.unique(labels)
    n_clusters = len(unique_labels)

    if n_clusters < 2 or n_clusters >= n_samples:
        return {
            "silhouette": -1.0,
            "davies_bouldin": 999.0,
            "calinski_harabasz": 0.0,
            "cluster_counts": pd.Series(labels).value_counts().to_dict(),
            "min_cluster_size": 0,
            "max_cluster_size": n_samples,
            "min_cluster_ratio": 0.0,
            "max_cluster_ratio": 1.0,
            "singleton_count": 0,
            "passed_size_sanity": False,
        }

    # Silhouette
    try:
        sil = float(silhouette_score(X, labels, metric=metric))
    except Exception as e:
        logger.warning(f"Silhouette calculation error: {e}")
        sil = -1.0

    # Davies-Bouldin
    try:
        db = float(davies_bouldin_score(X, labels))
    except Exception as e:
        logger.warning(f"Davies-Bouldin calculation error: {e}")
        db = 999.0

    # Calinski-Harabasz (Euclidean-based)
    try:
        ch = float(calinski_harabasz_score(X, labels))
    except Exception as e:
        logger.warning(f"Calinski-Harabasz calculation error: {e}")
        ch = 0.0

    # Size distribution
    counts = pd.Series(labels).value_counts().sort_index().to_dict()
    sizes = list(counts.values())
    min_size = int(np.min(sizes))
    max_size = int(np.max(sizes))
    min_ratio = float(min_size / n_samples)
    max_ratio = float(max_size / n_samples)
    singleton_count = int(sum(1 for s in sizes if s == 1))

    # Sanity criteria: no singletons, min cluster >= 5% of cohort (>=11 patients for N=218), max cluster <= 90%
    passed_size_sanity = bool(singleton_count == 0 and min_ratio >= 0.05 and max_ratio <= 0.90)

    return {
        "silhouette": sil,
        "davies_bouldin": db,
        "calinski_harabasz": ch,
        "cluster_counts": counts,
        "min_cluster_size": min_size,
        "max_cluster_size": max_size,
        "min_cluster_ratio": min_ratio,
        "max_cluster_ratio": max_ratio,
        "singleton_count": singleton_count,
        "passed_size_sanity": passed_size_sanity,
    }


def compute_clustering_stability(
    X: np.ndarray,
    method: str = "hierarchical_ward",
    n_clusters: int = 3,
    metric: str = "euclidean",
    n_bootstrap: int = 50,
    subsample_ratio: float = 0.85,
    random_state: int = 42,
) -> dict[str, Any]:
    """Evaluates cluster stability via repeated patient subsampling.

    Calculates permutation-invariant Adjusted Rand Index (ARI) and Normalized Mutual
    Information (NMI) on co-sampled patient subsets.
    """
    rng = np.random.RandomState(random_state)
    n_samples = len(X)
    n_sub = int(np.floor(subsample_ratio * n_samples))

    # Base clustering on full sample
    base_labels = fit_predict_clusters(
        X, method=method, n_clusters=n_clusters, metric=metric, random_state=random_state
    )

    ari_scores = []
    nmi_scores = []

    for b in range(n_bootstrap):
        # Deterministic subsample
        sub_indices = rng.choice(n_samples, size=n_sub, replace=False)
        sub_X = X[sub_indices]

        try:
            sub_labels = fit_predict_clusters(
                sub_X, method=method, n_clusters=n_clusters, metric=metric, random_state=random_state + b
            )
            base_sub_labels = base_labels[sub_indices]

            ari = adjusted_rand_score(base_sub_labels, sub_labels)
            nmi = normalized_mutual_info_score(base_sub_labels, sub_labels)

            ari_scores.append(float(ari))
            nmi_scores.append(float(nmi))
        except Exception as e:
            logger.warning(f"Bootstrap iteration {b} failed: {e}")

    return {
        "mean_ari": float(np.mean(ari_scores)) if ari_scores else 0.0,
        "std_ari": float(np.std(ari_scores)) if len(ari_scores) > 1 else 0.0,
        "mean_nmi": float(np.mean(nmi_scores)) if nmi_scores else 0.0,
        "std_nmi": float(np.std(nmi_scores)) if len(nmi_scores) > 1 else 0.0,
        "n_successful_bootstraps": len(ari_scores),
    }


def evaluate_candidate_k_grid(
    X: np.ndarray,
    candidate_k_range: list[int] | None = None,
    methods: list[dict[str, str]] | None = None,
    n_bootstrap: int = 50,
    random_state: int = 42,
) -> pd.DataFrame:
    """Evaluates candidate k values across clustering methods and distance metrics."""
    if candidate_k_range is None:
        candidate_k_range = [2, 3, 4, 5, 6, 7, 8]

    if methods is None:
        methods = [
            {"name": "hierarchical_ward", "metric": "euclidean"},
            {"name": "hierarchical_average", "metric": "cosine"},
            {"name": "hierarchical_complete", "metric": "cosine"},
            {"name": "kmeans", "metric": "euclidean"},
        ]

    records = []

    for m_info in methods:
        m_name = m_info["name"]
        metric = m_info.get("metric", "euclidean")

        for k in candidate_k_range:
            labels = fit_predict_clusters(
                X, method=m_name, n_clusters=k, metric=metric, random_state=random_state
            )
            metrics = compute_internal_cluster_metrics(X, labels, metric=metric)
            stability = compute_clustering_stability(
                X, method=m_name, n_clusters=k, metric=metric, n_bootstrap=n_bootstrap, random_state=random_state
            )

            records.append({
                "method": m_name,
                "distance_metric": metric,
                "k": int(k),
                "silhouette": round(metrics["silhouette"], 4),
                "davies_bouldin": round(metrics["davies_bouldin"], 4),
                "calinski_harabasz": round(metrics["calinski_harabasz"], 2),
                "min_cluster_size": metrics["min_cluster_size"],
                "max_cluster_size": metrics["max_cluster_size"],
                "min_cluster_ratio": round(metrics["min_cluster_ratio"], 4),
                "max_cluster_ratio": round(metrics["max_cluster_ratio"], 4),
                "singleton_count": metrics["singleton_count"],
                "passed_size_sanity": metrics["passed_size_sanity"],
                "mean_bootstrap_ari": round(stability["mean_ari"], 4),
                "std_bootstrap_ari": round(stability["std_ari"], 4),
                "mean_bootstrap_nmi": round(stability["mean_nmi"], 4),
                "std_bootstrap_nmi": round(stability["std_nmi"], 4),
                "cluster_counts": str(metrics["cluster_counts"]),
            })

    return pd.DataFrame(records)
