"""Comprehensive Unit and Invariant Tests for RAM-H1200 Stage 3:
Pretrained DenseNet Feature Engineering, Embedding Integrity, and Baselines.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch
from torchvision import models

from dataset_ram_h1200 import PreprocessingConfig, RAMH1200Dataset
from embeddings_ram_h1200 import (
    DenseNet121Extractor,
    compute_embedding_quality_metrics,
    extract_ram_h1200_embeddings,
    validate_input_tensor,
)
from evaluation_ram_h1200 import (
    evaluate_damage_regression_baseline,
    evaluate_ra_classification_baseline,
    verify_split_disjointness,
)


def test_densenet_initialization():
    """1. Verify DenseNet-121 extractor initializes with 1024-D feature dimension and Identity head."""
    model = DenseNet121Extractor(freeze=True)
    assert model.feature_dim == 1024
    assert isinstance(model.backbone.classifier, torch.nn.Identity)
    # Check that parameters are frozen
    for param in model.backbone.parameters():
        assert not param.requires_grad


def test_pretrained_backbone_loading():
    """2. Verify that modern torchvision pretrained weights are loaded non-trivially."""
    model = DenseNet121Extractor(freeze=True)
    # Weights should not be zero or uninitialized
    first_conv_weight = model.backbone.features.conv0.weight
    assert first_conv_weight.shape == (64, 3, 7, 7)
    assert not torch.all(first_conv_weight == 0)
    assert torch.isfinite(first_conv_weight).all()


def test_input_tensor_validation():
    """3. Verify input tensor validation checks shape, channels, dimensions, and finite values."""
    # Valid tensor
    valid_t = torch.randn(2, 3, 224, 224, dtype=torch.float32)
    validate_input_tensor(valid_t, expected_channels=3, expected_size=224)

    # Invalid dimension (3D)
    with pytest.raises(ValueError, match="Expected 4D batch tensor"):
        validate_input_tensor(torch.randn(3, 224, 224))

    # Invalid channels (1 instead of 3)
    with pytest.raises(ValueError, match="Expected 3 channels"):
        validate_input_tensor(torch.randn(2, 1, 224, 224))

    # Invalid spatial size (128 instead of 224)
    with pytest.raises(ValueError, match="Expected spatial dimensions"):
        validate_input_tensor(torch.randn(2, 3, 128, 128))

    # NaN input
    nan_t = torch.randn(2, 3, 224, 224)
    nan_t[0, 0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="contains NaN or infinite"):
        validate_input_tensor(nan_t)

    # Inf input
    inf_t = torch.randn(2, 3, 224, 224)
    inf_t[0, 0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="contains NaN or infinite"):
        validate_input_tensor(inf_t)


def test_feature_dimensionality():
    """4. Verify that feature extraction produces exactly (B, 1024) output tensor."""
    model = DenseNet121Extractor(freeze=True)
    model.eval()
    x = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        out = model.extract_features(x)
    assert out.shape == (4, 1024)
    assert out.dtype == torch.float32


def test_deterministic_embedding_generation():
    """5. Verify that identical inputs produce bitwise identical embeddings."""
    model = DenseNet121Extractor(freeze=True)
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out1 = model(x)
        out2 = model(x)
    assert torch.equal(out1, out2), "Feature extraction must be bitwise deterministic"


def test_embedding_quality_metrics_and_nan_detection():
    """6. Verify embedding quality computation correctly detects stats, NaNs, and Infs."""
    clean_embs = np.random.randn(10, 1024).astype(np.float32)
    clean_q = compute_embedding_quality_metrics(clean_embs)
    assert clean_q["num_embeddings"] == 10
    assert clean_q["embedding_dim"] == 1024
    assert clean_q["nan_count"] == 0
    assert clean_q["inf_count"] == 0
    assert clean_q["zero_vector_count"] == 0
    assert clean_q["mean_norm"] > 0

    # Inject NaN
    nan_embs = clean_embs.copy()
    nan_embs[3, 50] = np.nan
    nan_q = compute_embedding_quality_metrics(nan_embs)
    assert nan_q["nan_count"] == 1

    # Inject Inf
    inf_embs = clean_embs.copy()
    inf_embs[7, 100] = np.inf
    inf_q = compute_embedding_quality_metrics(inf_embs)
    assert inf_q["inf_count"] == 1


def test_metadata_to_embedding_alignment():
    """7. Verify exact 1-to-1 alignment between embeddings and manifest rows."""
    emb_path = Path("artifacts/ram_h1200/embeddings/image_embeddings.npy")
    man_path = Path("artifacts/ram_h1200/embeddings/image_embedding_manifest.csv")
    assert emb_path.exists(), "image_embeddings.npy must exist"
    assert man_path.exists(), "image_embedding_manifest.csv must exist"

    embs = np.load(emb_path)
    man_df = pd.read_csv(man_path)

    assert len(embs) == 1200, f"Expected 1200 embeddings, got {len(embs)}"
    assert embs.shape == (1200, 1024), f"Unexpected shape {embs.shape}"
    assert len(man_df) == 1200, f"Expected 1200 manifest records, got {len(man_df)}"
    assert (man_df["embedding_index"].values == np.arange(1200)).all()
    assert (man_df["embedding_dimension"].values == 1024).all()
    assert man_df["patient_id"].nunique() == 218


def test_patient_split_integrity_in_manifest():
    """8. Verify strict zero patient leakage across patient-disjoint splits."""
    man_df = pd.read_csv("artifacts/ram_h1200/embeddings/image_embedding_manifest.csv")
    verify_split_disjointness(man_df)

    train_pids = set(man_df[man_df["split"] == "train"]["patient_id"])
    val_pids = set(man_df[man_df["split"] == "val"]["patient_id"])
    test_pids = set(man_df[man_df["split"] == "test"]["patient_id"])

    assert len(train_pids) == 152
    assert len(val_pids) == 33
    assert len(test_pids) == 33
    assert len(train_pids & val_pids) == 0
    assert len(train_pids & test_pids) == 0
    assert len(val_pids & test_pids) == 0


def test_frozen_backbone_behavior():
    """9. Verify freeze and unfreeze toggles on DenseNet extractor."""
    model = DenseNet121Extractor(freeze=True)
    for p in model.backbone.parameters():
        assert not p.requires_grad

    model.unfreeze_backbone()
    for p in model.backbone.parameters():
        assert p.requires_grad

    model.freeze_backbone()
    for p in model.backbone.parameters():
        assert not p.requires_grad


def test_no_silent_mock_fallback():
    """10. Verify that dataset raises FileNotFoundError when images are missing and use_mock_data=False."""
    ds = RAMH1200Dataset(
        split="val",
        data_dir="data/nonexistent_dir",
        use_mock_data=False,
    )
    with pytest.raises(FileNotFoundError, match="Silent synthetic generation is disabled by default"):
        _ = ds[0]


def test_stage3_artifacts_and_figures_exist():
    """11. Verify that all required Stage 3 artifacts, figures, and reports exist and are non-empty."""
    required_files = [
        "artifacts/ram_h1200/embeddings/image_embeddings.npy",
        "artifacts/ram_h1200/embeddings/image_embedding_manifest.csv",
        "artifacts/ram_h1200/embedding_provenance.json",
        "artifacts/ram_h1200/embedding_quality_report.md",
        "artifacts/ram_h1200/embedding_integrity_report.md",
        "artifacts/ram_h1200/embedding_analysis.md",
        "artifacts/ram_h1200/stage3_report.md",
        "artifacts/ram_h1200/figures/embedding_pca_ra_status.png",
        "artifacts/ram_h1200/figures/embedding_pca_split.png",
        "artifacts/ram_h1200/figures/embedding_pca_laterality.png",
        "artifacts/ram_h1200/figures/embedding_pca_svdh_damage.png",
        "artifacts/ram_h1200/figures/embedding_scree_plot.png",
        "artifacts/ram_h1200/figures/embedding_norm_distribution.png",
        "configs/ram_h1200_embedding.yaml",
    ]
    for rf in required_files:
        p = Path(rf)
        assert p.exists(), f"Missing required Stage 3 artifact: {rf}"
        assert p.stat().st_size > 0, f"Artifact is empty: {rf}"
