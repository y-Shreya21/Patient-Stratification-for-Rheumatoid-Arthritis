"""Evaluation metrics and statistics for patient stratification clustering."""

import json
from typing import Any, Dict
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score


def evaluate_clustering(df_all: pd.DataFrame, D: np.ndarray) -> Dict[str, Any]:
    """Evaluate clustering using Gower distance Silhouette score and cluster statistics.

    Args:
        df_all: DataFrame containing patients and assigned clusters.
        D: Precomputed Gower distance matrix.

    Returns:
        Dict: Evaluation metrics.
    """
    metrics: Dict[str, Any] = {}

    clusters = df_all["cluster"].values
    unique_clusters = np.unique(clusters)

    # 1. Gower Distance Silhouette Score
    if len(unique_clusters) > 1 and len(unique_clusters) < len(clusters):
        sil_val = silhouette_score(D, clusters, metric="precomputed")
        metrics["silhouette_score"] = float(sil_val)
    else:
        metrics["silhouette_score"] = 0.0

    # 2. Cluster Size Distribution
    counts = df_all["cluster"].value_counts().to_dict()
    metrics["cluster_sizes"] = {str(k): int(v) for k, v in counts.items()}

    # 3. Clinical Profiling Mean Statistics
    clinical_cols = [
        "pain_level",
        "stiffness",
        "fatigue",
        "disease_duration_years",
        "htn",
        "diabetes",
        "obesity",
        "depression",
        "smoker",
    ]
    available_cols = [c for c in clinical_cols if c in df_all.columns]

    if available_cols:
        means = df_all.groupby("cluster")[available_cols].mean().to_dict()
        cluster_profiles: Dict[str, Dict[str, float]] = {}
        for c_id in unique_clusters:
            c_str = str(c_id)
            cluster_profiles[c_str] = {}
            for col in available_cols:
                cluster_profiles[c_str][col] = float(means[col][c_id])
        metrics["cluster_profiles"] = cluster_profiles

    return metrics


def save_evaluation_json(metrics: Dict[str, Any], filepath: str) -> None:
    """Save evaluation metrics dictionary to a JSON file."""
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
