"""Comprehensive unit and invariant tests for RAM-H1200 dataset integration."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image

from dataset_ram_h1200 import (
    BE_16_JOINTS,
    JSN_15_JOINTS,
    PreprocessingConfig,
    RAMH1200Dataset,
    get_ram_h1200_transform,
)


def test_ram_h1200_inventory_integrity():
    """Verify that dataset_inventory.csv exists and contains all 1200 image records."""
    inv_path = Path("artifacts/ram_h1200/dataset_inventory.csv")
    assert inv_path.exists(), f"Inventory missing at {inv_path}"
    
    df = pd.read_csv(inv_path)
    assert len(df) == 1200, f"Expected 1200 records, found {len(df)}"
    
    required_cols = [
        "image_path", "image_filename", "patient_id", "study_id",
        "laterality", "source_center", "split", "patient_disjoint_split",
        "image_width", "image_height", "image_format", "annotation_available",
        "BE_score_available", "JSN_score_available"
    ]
    for col in required_cols:
        assert col in df.columns, f"Missing column {col} in inventory"

    assert (df["image_format"] == "BMP").all()
    assert df["annotation_available"].all()
    assert df["BE_score_available"].all()
    assert df["JSN_score_available"].all()


def test_ram_h1200_patient_mapping():
    """Verify that every image resolves to a valid Normalized PatientID."""
    df = pd.read_csv("artifacts/ram_h1200/dataset_inventory.csv")
    assert (df["patient_id"] > 0).all(), "Invalid patient IDs detected"
    assert df["patient_id"].nunique() == 218, f"Expected 218 unique patients, found {df['patient_id'].nunique()}"


def test_ram_h1200_patient_disjoint_split_integrity():
    """Verify that patient_disjoint_split has strictly zero patient leakage across folds."""
    df = pd.read_csv("artifacts/ram_h1200/dataset_inventory.csv")
    
    train_pids = set(df[df["patient_disjoint_split"] == "train"]["patient_id"])
    val_pids = set(df[df["patient_disjoint_split"] == "val"]["patient_id"])
    test_pids = set(df[df["patient_disjoint_split"] == "test"]["patient_id"])
    
    assert len(train_pids & val_pids) == 0, f"Train and Val overlap: {train_pids & val_pids}"
    assert len(train_pids & test_pids) == 0, f"Train and Test overlap: {train_pids & test_pids}"
    assert len(val_pids & test_pids) == 0, f"Val and Test overlap: {val_pids & test_pids}"
    assert len(train_pids | val_pids | test_pids) == 218


def test_ram_h1200_annotation_loading_and_ranges():
    """Verify that BE and JSN joint definitions are complete and respected."""
    assert len(BE_16_JOINTS) == 16, "Must define 16 erosion joint sites"
    assert len(JSN_15_JOINTS) == 15, "Must define 15 narrowing joint sites"

    # Verify score ranges across all downloaded score JSON files
    for s in ["train", "val", "test"]:
        be_path = Path(f"data/raw/ram_h1200/SvdH_Scoring/SvdH_BE_Scoring/{s}/_annotation_be_scores.json")
        jsn_path = Path(f"data/raw/ram_h1200/SvdH_Scoring/SvdH_JSN_Scoring/{s}/_annotation_jsn_scores.json")
        
        with open(be_path) as f:
            be_data = json.load(f)
        with open(jsn_path) as f:
            jsn_data = json.load(f)
            
        for img, scores in be_data.items():
            assert len(scores) == 16
            for joint, val in scores.items():
                assert 0 <= val <= 5, f"BE score {val} out of bounds for {joint} in {img}"
            assert sum(scores.values()) <= 80, "Total hand BE must not exceed 80"

        for img, scores in jsn_data.items():
            assert len(scores) == 15
            for joint, val in scores.items():
                assert 0 <= val <= 4, f"JSN score {val} out of bounds for {joint} in {img}"
            assert sum(scores.values()) <= 60, "Total hand JSN must not exceed 60"


def test_ram_h1200_real_image_loading():
    """Verify physical loading and tensor preprocessing of a real RAM-H1200 radiograph."""
    # Use official val split which is verified downloaded
    ds = RAMH1200Dataset(split="val", split_type="official", use_mock_data=False, load_rois=True)
    assert len(ds) == 140
    
    item = ds[0]
    assert isinstance(item["image"], torch.Tensor)
    assert item["image"].shape == (3, 224, 224)
    assert item["image"].dtype == torch.float32
    assert "patient_id" in item
    assert "image_id" in item
    assert item["laterality"] in ["L", "R"]
    assert item["total_be"] >= 0.0
    assert item["total_jsn"] >= 0.0
    assert item["total_svdh"] == item["total_be"] + item["total_jsn"]
    assert item["be_vector"].shape == (16,)
    assert item["jsn_vector"].shape == (15,)
    assert len(item["rois"]) > 0


def test_ram_h1200_no_silent_synthetic_fallback():
    """Verify that missing images strictly raise FileNotFoundError when use_mock_data=False."""
    with pytest.raises(FileNotFoundError, match="Silent synthetic generation is disabled by default"):
        ds = RAMH1200Dataset(
            split="val",
            data_dir="data/nonexistent_directory",
            use_mock_data=False
        )
        _ = ds[0]


def test_ram_h1200_explicit_mock_fallback_for_testing():
    """Verify that passing use_mock_data=True explicitly permits test simulations."""
    ds = RAMH1200Dataset(
        split="val",
        data_dir="data/nonexistent_directory",
        use_mock_data=True
    )
    item = ds[0]
    assert isinstance(item["image"], torch.Tensor)
    assert item["image"].shape == (3, 224, 224)


def test_ram_h1200_preprocessing_determinism():
    """Verify deterministic preprocessing without stochastic augmentations during evaluation."""
    cfg = PreprocessingConfig(image_size=224, enable_training_augmentation=False)
    t_val = get_ram_h1200_transform(config=cfg, is_training=False)
    
    # Create sample PIL Image
    img = Image.new("L", (800, 1400), color=100)
    out1 = t_val(img)
    out2 = t_val(img)
    
    # Must be exactly identical
    assert torch.allclose(out1, out2), "Evaluation transform must be strictly deterministic"
    assert out1.shape == (3, 224, 224)


def test_ram_h1200_corrupted_image_handling(tmp_path):
    """Verify appropriate error handling when attempting to load a corrupted image file."""
    corrupt_file = tmp_path / "corrupt.bmp"
    corrupt_file.write_bytes(b"NOT_A_VALID_BMP_HEADER_DATA")
    
    with pytest.raises((IOError, SyntaxError, Image.UnidentifiedImageError)), Image.open(corrupt_file) as im:
        im.verify()



def test_ram_h1200_stage2_artifacts_exist():
    """Verify that all required Stage 2 artifacts are generated and non-empty."""
    required_artifacts = [
        "artifacts/ram_h1200/data_provenance.json",
        "artifacts/ram_h1200/dataset_inventory.csv",
        "artifacts/ram_h1200/patient_split_map.csv",
        "artifacts/ram_h1200/patient_split_report.md",
        "artifacts/ram_h1200/image_quality_report.csv",
        "artifacts/ram_h1200/annotation_validation_report.md",
    ]
    for art in required_artifacts:
        p = Path(art)
        assert p.exists(), f"Artifact missing: {art}"
        assert p.stat().st_size > 0, f"Artifact empty: {art}"
