"""Unit tests for the evaluation metrics module."""

import numpy as np
import pandas as pd

from evaluation import evaluate_clinical_clustering, gower_distance_matrix


def test_gower_distance_matrix():
    """Verify Gower distance matrix properties: symmetry, shape, and zero diagonals."""
    df = pd.DataFrame(
        {
            "age": [40.0, 50.0, 60.0],
            "gender": ["Female", "Male", "Female"],
            "rf_positive": ["Positive", "Negative", "Positive"],
        }
    )
    feature_types = {
        "age": "numeric",
        "gender": "categorical",
        "rf_positive": "binary",
    }

    D = gower_distance_matrix(df, feature_types)

    assert D.shape == (3, 3)
    assert np.allclose(np.diagonal(D), 0.0)
    assert np.allclose(D, D.T)
    assert np.all(D >= 0.0)
    assert np.all(D <= 1.0)


def test_evaluate_clinical_clustering():
    """Verify DB, CH, and Gower Silhouette scores calculations."""
    df_raw = pd.DataFrame(
        {
            "age": [40, 50, 60, 42, 52, 62],
            "gender": ["Female", "Male", "Female", "Female", "Male", "Female"],
            "rf_positive": ["Positive", "Negative", "Positive", "Positive", "Negative", "Positive"],
        }
    )
    df_preprocessed = pd.DataFrame(
        {
            "age": [0.0, 0.5, 1.0, 0.1, 0.6, 1.1],
            "gender": [0, 1, 0, 0, 1, 0],
            "rf_positive": [1, 0, 1, 1, 0, 1],
        }
    )
    clusters = np.array([1, 2, 1, 1, 2, 1])

    feature_types = {
        "age": "numeric",
        "gender": "categorical",
        "rf_positive": "binary",
    }

    metrics = evaluate_clinical_clustering(
        df_raw=df_raw,
        df_preprocessed=df_preprocessed,
        clusters=clusters,
        numerical_cols=["age"],
        feature_types=feature_types,
    )

    assert "silhouette_score" in metrics
    assert "davies_bouldin_index" in metrics
    assert "calinski_harabasz_score" in metrics
    assert "cluster_sizes" in metrics
    assert metrics["cluster_sizes"] == {"1": 4, "2": 2}
