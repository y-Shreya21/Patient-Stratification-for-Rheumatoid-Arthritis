"""Unit tests for mixed-data clustering using K-Prototypes."""

import numpy as np
import pandas as pd
from clustering import run_kprototypes
from data_loader import generate_synthetic_clinical_data
from preprocessing import ClinicalPreprocessingPipeline


def test_run_kprototypes():
    """Verify that K-Prototypes clustering fits and assigns valid cluster IDs."""
    df_raw = generate_synthetic_clinical_data(n_samples=25, seed=42)

    numerical_cols = ["age", "bmi", "das28"]
    categorical_cols = ["gender", "smoking_status"]

    pipeline = ClinicalPreprocessingPipeline(normalize=True)
    df_prep = pipeline.fit_transform(df_raw)

    kproto, clusters, X_cols = run_kprototypes(
        df_preprocessed=df_prep,
        numerical_cols=numerical_cols,
        categorical_cols=categorical_cols,
        n_clusters=2,
        max_iter=10,
        n_init=2,
        seed=42,
    )

    assert len(clusters) == 25
    assert set(clusters) == {1, 2}
    assert X_cols == ["age", "bmi", "das28", "gender", "smoking_status"]
