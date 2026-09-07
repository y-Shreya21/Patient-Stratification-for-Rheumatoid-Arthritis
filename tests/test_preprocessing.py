"""Unit tests for the preprocessing and outlier handling modules."""

import numpy as np
import pandas as pd

from preprocessing import (
    ClinicalPreprocessingPipeline,
    detect_and_clip_outliers,
    impute_missing_values,
    validate_data_types,
)


def test_detect_and_clip_outliers():
    """Verify that extreme values (outliers) are clipped to IQR bounds."""
    df = pd.DataFrame({"val": [10.0, 12.0, 11.0, 13.0, 100.0]})
    # 100.0 is an extreme outlier
    df_clean = detect_and_clip_outliers(df, ["val"])
    assert df_clean["val"].max() < 100.0


def test_impute_missing_values():
    """Verify median imputation for numeric and mode imputation for categorical variables."""
    df = pd.DataFrame(
        {
            "age": [40.0, np.nan, 50.0],
            "gender": ["Female", np.nan, "Female"],
        }
    )
    df_imp = impute_missing_values(df, ["age"], ["gender"])
    # Median of 40 and 50 is 45
    assert df_imp.iloc[1]["age"] == 45.0
    # Mode is Female
    assert df_imp.iloc[1]["gender"] == "Female"


def test_validate_data_types():
    """Verify that invalid ranges are clipped to medical bounds."""
    df = pd.DataFrame(
        {
            "age": [-5, 10],  # Age must be at least 18
            "tender_joint_count": [45, 10],  # Joint count max 28
            "pain_score": [12.0, 5.0],  # Pain score max 10.0
        }
    )
    df_valid = validate_data_types(df)
    assert df_valid.iloc[0]["age"] == 18
    assert df_valid.iloc[0]["tender_joint_count"] == 28
    assert df_valid.iloc[0]["pain_score"] == 10.0


def test_preprocessing_pipeline():
    """Verify that end-to-end preprocessing pipeline runs successfully."""
    df = pd.DataFrame(
        {
            "age": [30, 40, 50],
            "gender": ["Female", "Male", "Female"],
            "pain_score": [2.5, 5.0, 7.5],
        }
    )
    pipeline = ClinicalPreprocessingPipeline(normalize=True)
    df_trans = pipeline.fit_transform(df)

    # Values scaled to [0, 1] range
    assert df_trans["pain_score"].min() == 0.0
    assert df_trans["pain_score"].max() == 10.0 or df_trans["pain_score"].max() == 1.0
    # Categories encoded as integers
    assert df_trans["gender"].dtype == np.int64 or df_trans["gender"].dtype == np.int32
