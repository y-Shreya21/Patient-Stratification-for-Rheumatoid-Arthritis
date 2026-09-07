"""Unit tests for Taipei VGH D07 Hand & Foot X-Ray dataset loader, mTSS schema, and models."""
from __future__ import annotations

import json
import os
from pathlib import Path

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
    load_d07_clinical_scores,
    load_d07_dataset,
    load_d07_metadata,
    parse_d07_csv,
    validate_d07_metadata,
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
    assert len(df) == 4639
    assert "PatientID" in df.columns
    assert "StudyDescription" in df.columns
    assert df["PatientID"].nunique() == 408


def test_calculate_mtss_summary_scores():
    """Verify correct calculation of composite erosion, JSN, and total mTSS scores."""
    # Create sample patient record with known joint damage
    rows = [
        {"patient_id": "RA000001", **{col: 1 for col in ANATOMICAL_JOINT_98_COLUMNS}},
        {"patient_id": "RA000002", **{col: 0 for col in ANATOMICAL_JOINT_98_COLUMNS}},
    ]
    df = pd.DataFrame(rows)
    summary_df = calculate_mtss_summary_scores(df)

    # Patient 1: all 98 items are 1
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


# =====================================================================
# 14 D07 Dataset Invariant & Integrity Tests
# =====================================================================

def test_invariant_1_row_count_and_sop_uniqueness():
    """Invariant 1: Exactly 4639 records and strictly unique SOPInstanceUIDs."""
    csv_path = "data/raw/d07_xray/d07.csv"
    if not os.path.exists(csv_path):
        pytest.skip("d07.csv not available")
    df = pd.read_csv(csv_path)
    assert len(df) == 4639, f"Expected 4639 rows, found {len(df)}"
    assert df["SOPInstanceUID"].nunique() == 4639, "SOPInstanceUID must be strictly unique"
    assert df["ID"].nunique() == 4639, "Image path ID must be strictly unique"


def test_invariant_2_unique_patients_count():
    """Invariant 2: Exactly 408 unique patients (RA000001 to RA000408)."""
    csv_path = "data/raw/d07_xray/d07.csv"
    if not os.path.exists(csv_path):
        pytest.skip("d07.csv not available")
    df = pd.read_csv(csv_path)
    assert df["PatientID"].nunique() == 408, f"Expected 408 patients, got {df['PatientID'].nunique()}"


def test_invariant_3_unique_studies_and_series_count():
    """Invariant 3: Exactly 1856 unique StudyInstanceUIDs and 1856 SeriesInstanceUIDs."""
    csv_path = "data/raw/d07_xray/d07.csv"
    if not os.path.exists(csv_path):
        pytest.skip("d07.csv not available")
    df = pd.read_csv(csv_path)
    assert df["StudyInstanceUID"].nunique() == 1856
    assert df["SeriesInatanceUID"].nunique() == 1856


def test_invariant_4_modality_distribution():
    """Invariant 4: Modality values are strictly CR or DX with exact expected distribution."""
    csv_path = "data/raw/d07_xray/d07.csv"
    if not os.path.exists(csv_path):
        pytest.skip("d07.csv not available")
    df = pd.read_csv(csv_path)
    assert set(df["Modality"].unique()) == {"CR", "DX"}
    assert (df["Modality"] == "DX").sum() == 2635
    assert (df["Modality"] == "CR").sum() == 2004


def test_invariant_5_critical_dicom_uids_non_null():
    """Invariant 5: Critical DICOM UIDs must be non-null and non-empty across all rows."""
    csv_path = "data/raw/d07_xray/d07.csv"
    if not os.path.exists(csv_path):
        pytest.skip("d07.csv not available")
    df = pd.read_csv(csv_path)
    for col in ["StudyInstanceUID", "SeriesInatanceUID", "SOPInstanceUID"]:
        assert df[col].isnull().sum() == 0, f"{col} has null values"
        assert (df[col].str.strip() != "").all(), f"{col} has empty strings"


def test_invariant_6_patient_id_format_regex():
    r"""Invariant 6: PatientID must match the format ^RA\d{6}$ without exception."""
    csv_path = "data/raw/d07_xray/d07.csv"
    if not os.path.exists(csv_path):
        pytest.skip("d07.csv not available")
    df = pd.read_csv(csv_path)
    valid_mask = df["PatientID"].str.match(r"^RA\d{6}$")
    assert valid_mask.all(), f"Found {len(df) - valid_mask.sum()} invalid PatientIDs"


def test_invariant_7_path_mismatches_detected_and_quantified():
    """Invariant 7: Exactly 5 path/patient mismatches exist in d07.csv."""
    csv_path = "data/raw/d07_xray/d07.csv"
    if not os.path.exists(csv_path):
        pytest.skip("d07.csv not available")
    df = pd.read_csv(csv_path)

    mismatch_indices = []
    for idx, row in df.iterrows():
        path = str(row["ID"]).replace("\\", "/")
        parts = path.split("/")
        folders = [p for p in parts if p.startswith("RA") and len(p) == 8]
        if folders and folders[0] != row["PatientID"]:
            mismatch_indices.append(idx)

    assert len(mismatch_indices) == 5, f"Expected exactly 5 mismatches, found {len(mismatch_indices)}"
    assert mismatch_indices == [3588, 3589, 3590, 3594, 3595]
    for idx in mismatch_indices:
        assert str(df.loc[idx, "PatientID"]) == "RA000175"
        assert "RA000294" in str(df.loc[idx, "ID"])


def test_invariant_8_missing_study_description_unimputed():
    """Invariant 8: Exactly 62 rows have missing StudyDescription; all other metadata is 100% complete."""
    csv_path = "data/raw/d07_xray/d07.csv"
    if not os.path.exists(csv_path):
        pytest.skip("d07.csv not available")
    df = pd.read_csv(csv_path)
    assert df["StudyDescription"].isnull().sum() == 62
    for col in ["ID", "Type", "AccessionNumber", "PatientID", "Modality", "StudyInstanceUID", "SeriesInatanceUID", "SOPInstanceUID", "RetrieveURL"]:
        assert df[col].isnull().sum() == 0, f"Column {col} has unexpected nulls"


def test_invariant_9_image_count_per_patient_bounds():
    """Invariant 9: Every patient has between 2 and 32 images (mean ~11.37)."""
    csv_path = "data/raw/d07_xray/d07.csv"
    if not os.path.exists(csv_path):
        pytest.skip("d07.csv not available")
    df = pd.read_csv(csv_path)
    counts = df.groupby("PatientID").size()
    assert counts.min() == 2, f"Expected min 2 images, got {counts.min()}"
    assert counts.max() == 32, f"Expected max 32 images, got {counts.max()}"
    assert 11.3 < counts.mean() < 11.4


def test_invariant_10_one_to_one_hierarchy_consistency():
    """Invariant 10: Every image maps to 1 patient & 1 study; no study spans multiple patients."""
    csv_path = "data/raw/d07_xray/d07.csv"
    if not os.path.exists(csv_path):
        pytest.skip("d07.csv not available")
    df = pd.read_csv(csv_path)
    assert (df.groupby("SOPInstanceUID")["PatientID"].nunique() == 1).all()
    assert (df.groupby("SOPInstanceUID")["StudyInstanceUID"].nunique() == 1).all()
    assert (df.groupby("StudyInstanceUID")["PatientID"].nunique() == 1).all()
    assert (df.groupby("SeriesInatanceUID")["PatientID"].nunique() == 1).all()


def test_invariant_11_metadata_loader_and_validator():
    """Invariant 11: validate_d07_metadata passes on real data and catches corrupted schemas."""
    csv_path = "data/raw/d07_xray/d07.csv"
    if not os.path.exists(csv_path):
        pytest.skip("d07.csv not available")
    df = load_d07_metadata(csv_path, validate=True)
    assert len(df) == 4639

    # Corrupt a column to test validator rejection
    corrupted_df = df.copy()
    corrupted_df.loc[0, "PatientID"] = "INVALID_ID_99"
    with pytest.raises(ValueError, match="invalid PatientID format"):
        validate_d07_metadata(corrupted_df)

    corrupted_df2 = df.copy()
    corrupted_df2.loc[0, "Modality"] = "MRI"
    with pytest.raises(ValueError, match="Unexpected modalities"):
        validate_d07_metadata(corrupted_df2)


def test_invariant_12_synthetic_clinical_scores_runtime_guard():
    """Invariant 12: Silent fallback is prevented; use_synthetic_fallback=False raises ValueError."""
    # When no real scores file exists and fallback=False, must raise ValueError
    with pytest.raises(ValueError, match="use_synthetic_fallback is False"):
        load_d07_clinical_scores(use_synthetic_fallback=False)

    # When fallback=True, succeeds and returns scores
    scores_df = load_d07_clinical_scores(use_synthetic_fallback=True)
    assert len(scores_df) == 408
    assert "total_mtss" in scores_df.columns

    # load_d07_dataset also guards against fallback=False
    with pytest.raises(ValueError, match="use_synthetic_fallback is False"):
        load_d07_dataset(use_synthetic_fallback=False)


def test_invariant_13_mtss_clinical_score_bounds():
    """Invariant 13: Mathematical and clinical range bounds on calculated mTSS scores."""
    patient_ids = [f"RA0000{i:02d}" for i in range(1, 21)]
    df_scores = generate_d07_correlated_scores(patient_ids, seed=42)

    for col in HAND_EROSION_COLUMNS + FOOT_EROSION_COLUMNS:
        assert df_scores[col].between(0, 5).all(), f"Erosion site {col} must be in range [0, 5]"

    for col in HAND_JSN_COLUMNS + FOOT_JSN_COLUMNS:
        assert df_scores[col].between(0, 4).all(), f"JSN site {col} must be in range [0, 4]"

    assert (df_scores["hand_erosion_score"] <= 160).all()
    assert (df_scores["foot_erosion_score"] <= 120).all()
    assert (df_scores["total_erosion_score"] <= 280).all()
    assert (df_scores["hand_jsn_score"] <= 120).all()
    assert (df_scores["foot_jsn_score"] <= 48).all()
    assert (df_scores["total_jsn_score"] <= 168).all()
    assert (df_scores["total_mtss"] <= 448).all()
    assert (df_scores["total_mtss"] == df_scores["total_erosion_score"] + df_scores["total_jsn_score"]).all()


def test_invariant_14_stage1_artifacts_and_quarantine_integrity():
    """Invariant 14: All Stage 1 artifacts exist, are valid JSON/CSV, and match verified counts."""
    # 1. data_audit.json
    audit_path = Path("artifacts/d07/data_audit.json")
    assert audit_path.exists(), "data_audit.json missing"
    with open(audit_path, "r", encoding="utf-8") as f:
        audit_data = json.load(f)
    assert audit_data["cohort_statistics"]["num_dicom_instances_images"] == 4639
    assert audit_data["cohort_statistics"]["num_unique_patient_ids"] == 408

    # 2. data_provenance.json
    prov_path = Path("artifacts/d07/data_provenance.json")
    assert prov_path.exists(), "data_provenance.json missing"
    with open(prov_path, "r", encoding="utf-8") as f:
        prov_data = json.load(f)
    assert "file_provenance" in prov_data
    assert "variable_provenance" in prov_data

    # 3. cohort_structure.json
    cohort_path = Path("artifacts/d07/cohort_structure.json")
    assert cohort_path.exists(), "cohort_structure.json missing"
    with open(cohort_path, "r", encoding="utf-8") as f:
        cohort_data = json.load(f)
    assert cohort_data["summary_counts"]["total_images"] == 4639
    assert cohort_data["summary_counts"]["unique_patients"] == 408
    assert cohort_data["summary_counts"]["unique_studies"] == 1856

    # 4. path_mismatch_report.csv
    mismatch_path = Path("artifacts/d07/path_mismatch_report.csv")
    assert mismatch_path.exists(), "path_mismatch_report.csv missing"
    mismatch_df = pd.read_csv(mismatch_path)
    assert len(mismatch_df) == 5
    assert set(mismatch_df["row_index"].tolist()) == {3588, 3589, 3590, 3594, 3595}

    # 5. data/processed/d07/README.md quarantine notice
    readme_path = Path("data/processed/d07/README.md")
    assert readme_path.exists(), "Quarantine README missing at data/processed/d07/README.md"
    content = readme_path.read_text(encoding="utf-8")
    assert "QUARANTINE" in content
    assert "SYNTHETIC" in content
