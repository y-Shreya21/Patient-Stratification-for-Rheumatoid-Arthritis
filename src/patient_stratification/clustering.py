"""Clustering methods for multimodal patient stratification (Gower distance, Hierarchical)."""

from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import MinMaxScaler


def gower_matrix(
    df: pd.DataFrame, feature_types: Optional[Dict[str, str]] = None
) -> np.ndarray:
    """Compute the Gower distance matrix for a DataFrame.

    Args:
        df: Input DataFrame containing numeric, binary, and categorical features.
        feature_types: Dict mapping column -> 'numeric'|'binary'|'categorical'|'ordinal'.
                       If None, numeric dtypes are inferred as 'numeric', others as 'categorical'.

    Returns:
        np.ndarray: Symmetric N x N distance matrix.
    """
    X = df.copy()
    n, _ = X.shape

    # Infer types if not provided
    if feature_types is None:
        feature_types = {}
        for c in X.columns:
            if np.issubdtype(X[c].dtype, np.number):
                feature_types[c] = "numeric"
            else:
                feature_types[c] = "categorical"

    numeric_cols = [
        c
        for c, t in feature_types.items()
        if t in ["numeric", "ordinal"] and c in X.columns
    ]
    binary_cols = [
        c for c, t in feature_types.items() if t == "binary" and c in X.columns
    ]
    cat_cols = [
        c
        for c, t in feature_types.items()
        if t == "categorical" and c in X.columns
    ]

    # Normalize numeric features
    if numeric_cols:
        scaler = MinMaxScaler()
        X_num = scaler.fit_transform(X[numeric_cols].values.astype(float))
    else:
        X_num = np.zeros((n, 0))

    # Compute numeric distance contributor
    D_num = np.zeros((n, n))
    if X_num.shape[1] > 0:
        D_num = pairwise_distances(X_num, metric="manhattan") / X_num.shape[1]

    # Compute binary distance contributor
    D_bin = np.zeros((n, n))
    if binary_cols:
        X_bin = X[binary_cols].astype(float).values
        D_bin = pairwise_distances(X_bin, metric="hamming")

    # Compute categorical distance contributor
    D_cat = np.zeros((n, n))
    if cat_cols:
        D_cat_accum = np.zeros((n, n))
        for c in cat_cols:
            vals = X[c].astype(str).values
            eq = (vals[:, None] == vals[None, :]).astype(float)
            diff = 1.0 - eq
            D_cat_accum += diff
        D_cat = D_cat_accum / len(cat_cols)

    parts = []
    if X_num.shape[1] > 0:
        parts.append(D_num)
    if binary_cols:
        parts.append(D_bin)
    if cat_cols:
        parts.append(D_cat)

    if not parts:
        raise ValueError("No features available to compute Gower distance.")

    # Compute simple average of distance matrices
    D = np.zeros_like(parts[0])
    for p in parts:
        D += p
    D = D / len(parts)

    return D


def run_hierarchical_clustering(
    D: np.ndarray, linkage_method: str = "average", n_clusters: int = 4
) -> Tuple[np.ndarray, np.ndarray]:
    """Perform hierarchical agglomerative clustering on a distance matrix.

    Args:
        D: N x N Gower distance matrix.
        linkage_method: Linkage method ('average', 'ward', 'complete', etc.).
        n_clusters: Targeted number of clusters.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Linkage matrix Z, and cluster labels [N].
    """
    condensed = squareform(D, checks=False)
    Z = linkage(condensed, method=linkage_method)
    clusters = fcluster(Z, n_clusters, criterion="maxclust")
    return Z, clusters
