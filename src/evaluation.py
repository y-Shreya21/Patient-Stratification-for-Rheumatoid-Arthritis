"""Evaluation metrics for mixed-data patient stratification."""

import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    pairwise_distances,
    silhouette_score,
)
from sklearn.preprocessing import MinMaxScaler


def gower_distance_matrix(df: pd.DataFrame, feature_types: dict[str, str]) -> np.ndarray:
    """Compute the Gower distance matrix for mixed clinical data."""
    X = df.copy()
    n, _ = X.shape
    
    numeric_cols = [c for c, t in feature_types.items() if t in ["numeric", "ordinal"] and c in X.columns]
    binary_cols = [c for c, t in feature_types.items() if t == "binary" and c in X.columns]
    cat_cols = [c for c, t in feature_types.items() if t == "categorical" and c in X.columns]
    
    # Scale numeric
    if numeric_cols:
        scaler = MinMaxScaler()
        X_num = scaler.fit_transform(X[numeric_cols].values.astype(float))
    else:
        X_num = np.zeros((n, 0))
        
    D_num = np.zeros((n, n))
    if X_num.shape[1] > 0:
        D_num = pairwise_distances(X_num, metric="manhattan") / X_num.shape[1]
        
    D_bin = np.zeros((n, n))
    if binary_cols:
        # Convert to float/int indicator, handling strings like 'Positive' / 'Negative'
        X_bin = X[binary_cols].values
        X_bin_numeric = np.zeros_like(X_bin, dtype=float)
        for col_idx in range(X_bin.shape[1]):
            col_vals = pd.Series(X_bin[:, col_idx]).astype(str).str.lower()
            pos_mask = col_vals.isin(["positive", "yes", "true", "1", "1.0"])
            X_bin_numeric[pos_mask, col_idx] = 1.0
        # Simple binary mismatch
        D_bin = pairwise_distances(X_bin_numeric, metric="hamming")
        
    D_cat = np.zeros((n, n))
    if cat_cols:
        D_cat_accum = np.zeros((n, n))
        for c in cat_cols:
            vals = X[c].astype(str).values
            eq = (vals[:, None] == vals[None, :]).astype(float)
            D_cat_accum += (1.0 - eq)
        D_cat = D_cat_accum / len(cat_cols)
        
    parts = []
    if X_num.shape[1] > 0:
        parts.append(D_num)
    if binary_cols:
        parts.append(D_bin)
    if cat_cols:
        parts.append(D_cat)

    if not parts:
        return np.zeros((n, n), dtype=float)

    D = np.zeros_like(parts[0])
    for p in parts:
        D += p
    D = D / len(parts)
    return D


def evaluate_clinical_clustering(
    df_raw: pd.DataFrame,
    df_preprocessed: pd.DataFrame,
    clusters: np.ndarray,
    numerical_cols: list[str],
    feature_types: dict[str, str]
) -> dict[str, Any]:
    """Compute Silhouette Score (via Gower distance), Davies-Bouldin Index, and Calinski-Harabasz Score.

    Args:
        df_raw: Original (raw) patient clinical features.
        df_preprocessed: Normalised patient feature matrix.
        clusters: 1-indexed cluster labels array.
        numerical_cols: List of numeric variables for CH and DB scoring.
        feature_types: Feature type mappings for Gower Silhouette scoring.

    Returns:
        Dict: Computed evaluation report metrics.
    """
    metrics = {}
    
    unique_clusters = np.unique(clusters)
    n_unique = len(unique_clusters)
    
    # 1. Cluster size distribution
    counts = pd.Series(clusters).value_counts().to_dict()
    metrics["cluster_sizes"] = {str(k): int(v) for k, v in counts.items()}
    
    # Check if clustering is degenerate (all 1 cluster)
    if n_unique <= 1 or n_unique >= len(clusters):
        metrics["silhouette_score"] = 0.0
        metrics["davies_bouldin_index"] = 999.0
        metrics["calinski_harabasz_score"] = 0.0
        return metrics
        
    # 2. Davies-Bouldin & Calinski-Harabasz scores on scaled numerical representation
    nums = [c for c in numerical_cols if c in df_preprocessed.columns]
    if nums:
        X_num = df_preprocessed[nums].values
        db_score = davies_bouldin_score(X_num, clusters)
        ch_score = calinski_harabasz_score(X_num, clusters)
        metrics["davies_bouldin_index"] = float(db_score)
        metrics["calinski_harabasz_score"] = float(ch_score)
    else:
        metrics["davies_bouldin_index"] = 999.0
        metrics["calinski_harabasz_score"] = 0.0
        
    # 3. Mixed-data Silhouette score (computed via pre-computed Gower Distance matrix)
    try:
        # Get raw subset matching feature_types
        raw_cols = [c for c in feature_types if c in df_raw.columns]
        df_gower_input = df_raw[raw_cols].copy()
        D = gower_distance_matrix(df_gower_input, feature_types)
        sil_score = silhouette_score(D, clusters, metric="precomputed")
        metrics["silhouette_score"] = float(sil_score)
    except Exception as e:
        print(f"Warning: Failed to compute Gower Silhouette score: {e}")
        metrics["silhouette_score"] = 0.0
        
    return metrics


def save_evaluation_metrics(metrics: dict[str, Any], filepath: str) -> None:
    """Save metrics dict to a JSON report file."""
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
