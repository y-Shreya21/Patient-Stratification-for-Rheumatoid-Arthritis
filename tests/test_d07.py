"""Unit tests for Taipei VGH D07 Hand & Foot X-Ray dataset loader, mTSS schema, and models."""
from __future__ import annotations

import os

import pandas as pd
import pytest
import torch

from data_loader_d07 import (
    ALL_MTSS_102_COLUMNS,
    ANATOMICAL_JOINT_98_COLUMNS,
    FOOT_EROSION_COLUMNS,
    FOOT_JSN_COLUMNS,
    HAND_EROSION_COLUMNS,
    HAND_JSN_COLUMNS,
    calculate_mtss_summary_scores,
    generate_d07_correlated_scores,
    load_d07_dataset,
    parse_d07_csv,
)
from dataset import D07JointXRayDataset
from model import DenseNetD07JointScorer


def test_mtss_102_variable_definitions():
    """Verify that exactly 102 clinical Sharp joint evaluation items are defined."""
    assert len(HAND_EROSION_COLUMNS) == 32, "Hand erosion must have 16 sites x 2 hands = 32 items"
    assert len(FOOT_EROSION_COLUMNS) == 24, "Foot erosion must have 12 sites x 2 feet = 24 items"
    assert len(HAND_JSN_COLUMNS) == 30, "Hand JSN must have 15 joints x 2 hands = 30 items"
    assert len(FOOT_JSN_COLUMNS) == 12, "Foot JSN must have 6 joints x 2 feet = 12 items"
    assert len(ANATOMICAL_JOINT_98_COLUMNS) == 98, "Total anatomical joint sites must equal 98"
    assert len(ALL_MTSS_102_COLUMNS) == 102, "Total mTSS variables including composite subscores must equal 102"


def test_parse_d07_csv():
    """Verify parsing of real D07.csv metadata."""
    csv_path = "data/raw/d07_xray/d07.csv"
    if not os.path.exists(csv_path):
        pytest.skip("d07.csv not available in test environment")

    df = parse_d07_csv(csv_path)
    assert len(df) > 100
    assert "PatientID" in df.columns
    assert "StudyDescription" in df.columns
    assert df["PatientID"].nunique() > 50


def test_calculate_mtss_summary_scores():
    """Verify correct calculation of composite erosion, JSN, and total mTSS scores."""
    # Create sample patient record with known joint damage
    rows = [
        {"patient_id": "RA000001", **{col: 1 for col in ANATOMICAL_JOINT_98_COLUMNS}},
        {"patient_id": "RA000002", **{col: 0 for col in ANATOMICAL_JOINT_98_COLUMNS}},
    ]
    df = pd.DataFrame(rows)
    summary_df = calculate_mtss_summary_scores(df)

    # Patient 1: all 102 items are 1
    assert summary_df.loc[0, "hand_erosion_score"] == 32
    assert summary_df.loc[0, "foot_erosion_score"] == 24
    assert summary_df.loc[0, "total_erosion_score"] == 56
    assert summary_df.loc[0, "hand_jsn_score"] == 30
    assert summary_df.loc[0, "foot_jsn_score"] == 12
    assert summary_df.loc[0, "total_jsn_score"] == 42
    assert summary_df.loc[0, "total_mtss"] == 98
    assert "radiographic_phenotype" in summary_df.columns

    # Patient 2: all items are 0 -> Mild / Minimal
    assert summary_df.loc[1, "total_mtss"] == 0
    assert summary_df.loc[1, "radiographic_phenotype"] == "Mild / Minimal Structural Damage"


def test_generate_d07_correlated_scores():
    """Verify generation of realistic correlated 102-item mTSS scores."""
    patient_ids = [f"RA0000{i:02d}" for i in range(1, 11)]
    df_scores = generate_d07_correlated_scores(patient_ids, seed=42)

    assert len(df_scores) == 10
    assert "total_mtss" in df_scores.columns
    assert "total_erosion_score" in df_scores.columns
    assert "total_jsn_score" in df_scores.columns
    assert (df_scores["total_mtss"] >= 0).all()


def test_d07_joint_xray_dataset():
    """Verify PyTorch dataset initialization, item access, and target formats."""
    # Mock metadata DataFrame
    d07_meta = pd.DataFrame({
        "PatientID": ["RA000001", "RA000001", "RA000002"],
        "StudyDescription": ["HAND BILAT", "FOOT BILAT", "HAND BILAT"],
        "SeriesInstanceUID": ["uid1", "uid2", "uid3"]
    })
    scores_df = pd.DataFrame({
        "patient_id": ["RA000001", "RA000002"],
        "total_erosion_score": [15.0, 4.0],
        "total_jsn_score": [10.0, 2.0],
        "total_mtss": [25.0, 6.0],
        "radiographic_phenotype": ["Aggressive Erosive Progressor", "Mild / Minimal Structural Damage"]
    })

    dataset = D07JointXRayDataset(
        d07_df=d07_meta,
        scores_df=scores_df,
        root_dir="data/raw/d07_xray/images",
        mock_fallback=True
    )

    assert len(dataset) == 3
    img, targets = dataset[0]

    assert isinstance(img, torch.Tensor)
    assert img.shape == (3, 224, 224)
    assert "total_erosion" in targets
    assert "total_jsn" in targets
    assert "total_mtss" in targets
    assert "phenotype" in targets
    assert targets["total_mtss"].item() == 25.0


def test_densenet_d07_joint_scorer():
    """Verify DenseNetD07JointScorer forward pass and embedding extraction."""
    model = DenseNetD07JointScorer()
    model.eval()

    dummy_input = torch.randn(2, 3, 224, 224)

    # Test feature extraction
    feats = model.extract_features(dummy_input)
    assert feats.shape == (2, 1024), f"Expected (2, 1024), got {feats.shape}"

    # Test forward pass
    out = model(dummy_input)
    assert "erosion" in out
    assert "jsn" in out
    assert "phenotype" in out
    assert "features" in out
    assert out["erosion"].shape == (2,)
    assert out["jsn"].shape == (2,)
    assert out["phenotype"].shape == (2, 4)
