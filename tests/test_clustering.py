"""Unit tests for clustering module."""

import numpy as np
import pandas as pd
from patient_stratification.clustering import (
    gower_matrix,
    run_hierarchical_clustering,
)


def test_gower_matrix():
    """Verify that Gower matrix is symmetric, has a zero diagonal, and bounds distance to [0, 1]."""
    test_df = pd.DataFrame(
        {
            "feat_num": [10.0, 20.0, 30.0],
            "feat_bin": [1.0, 0.0, 1.0],
        }
    )
    feature_types = {"feat_num": "numeric", "feat_bin": "binary"}

    D = gower_matrix(test_df, feature_types)

    # Output dimensions should match NxN (3x3)
    assert D.shape == (3, 3)
    # Distance to self is zero
    assert np.allclose(np.diagonal(D), 0.0)
    # Distance matrix is symmetric
    assert np.allclose(D, D.T)
    # Distance must be bounded in [0.0, 1.0]
    assert np.all(D >= 0.0)
    assert np.all(D <= 1.0)


def test_run_hierarchical_clustering():
    """Verify hierarchical cluster groupings from a sample distance matrix."""
    # 3x3 distance matrix
    # Patient 1 & 2 are close (0.1), Patient 3 is far (0.9)
    D = np.array([[0.0, 0.1, 0.9], [0.1, 0.0, 0.85], [0.9, 0.85, 0.0]])

    Z, clusters = run_hierarchical_clustering(
        D, linkage_method="average", n_clusters=2
    )

    # Linkage matrix shape: (N-1) rows, 4 columns
    assert Z.shape == (2, 4)
    # Number of assigned labels should equal N
    assert len(clusters) == 3
    # Number of unique clusters should match requested n_clusters
    assert len(np.unique(clusters)) == 2
    # Patients 1 & 2 should belong to the same cluster
    assert clusters[0] == clusters[1]
    assert clusters[0] != clusters[2]
