"""Mixed data clustering using K-Prototypes."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from kmodes.kprototypes import KPrototypes

logger = logging.getLogger("patient_stratification")


def run_kprototypes(
    df_preprocessed: pd.DataFrame,
    numerical_cols: list[str],
    categorical_cols: list[str],
    n_clusters: int = 4,
    max_iter: int = 100,
    n_init: int = 10,
    gamma: float | None = None,
    seed: int = 42,
) -> tuple[KPrototypes, np.ndarray, list[str]]:
    """Run K-Prototypes clustering on mixed numerical and categorical features.

    Args:
        df_preprocessed: Preprocessed DataFrame (scaled numerical, label encoded categorical).
        numerical_cols: List of numerical column names.
        categorical_cols: List of categorical column names.
        n_clusters: Targeted number of clusters.
        max_iter: Maximum EM iterations.
        n_init: Number of initializations.
        gamma: Weight factor for categorical similarity. If None, auto-calculated.
        seed: Fixed random seed.

    Returns:
        Tuple[KPrototypes, np.ndarray, List[str]]: Trained model, cluster assignments [N], and columns used.
    """
    # Keep only columns present in the input DataFrame
    nums = [c for c in numerical_cols if c in df_preprocessed.columns]
    cats = [c for c in categorical_cols if c in df_preprocessed.columns]
    
    all_cols = nums + cats
    X_df = df_preprocessed[all_cols].copy()
    
    # Identify indices of categorical columns in the matrix representation
    cat_indices = [X_df.columns.get_loc(c) for c in cats]
    
    X = X_df.values
    
    logger.info(
        f"Fitting K-Prototypes with k={n_clusters} on {X.shape[0]} samples. "
        f"Numeric features={len(nums)}, Categorical features={len(cats)}."
    )
    
    kproto = KPrototypes(
        n_clusters=n_clusters,
        init="Huang",
        n_init=n_init,
        max_iter=max_iter,
        gamma=gamma,
        verbose=0,
        random_state=seed,
    )
    
    clusters = kproto.fit_predict(X, categorical=cat_indices)
    
    # Ensure clusters are 1-indexed to keep consistent with previous versions
    clusters = clusters + 1
    
    return kproto, clusters, all_cols
