"""Unit tests for the deep-learning and multimodal patient stratification components."""

import os
from pathlib import Path
import shutil
import tempfile
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import ImageDataset, get_image_transform, generate_mock_dataset
from model import DenseNetBinaryClassifier
from embeddings import aggregate_patient_embeddings, ClinicalEncoder, MultimodalFusion
from gradcam import GradCAM


@pytest.fixture
def temp_mura_dataset():
    """Create a temporary mock MURA dataset directory."""
    temp_dir = tempfile.mkdtemp()
    # Generate 4 patients, 2 images per patient
    generate_mock_dataset(temp_dir, num_patients=4, images_per_patient=2)
    yield temp_dir
    # Cleanup after test
    shutil.rmtree(temp_dir)


def test_image_dataset(temp_mura_dataset):
    """Verify ImageDataset shapes, labels parsing, and patient ID mapping."""
    train_csv = os.path.join(temp_mura_dataset, "train_image_paths.csv")
    df = pd.read_csv(train_csv, header=None, names=["path"])
    
    transform = get_image_transform(image_size=224, is_training=False)
    dataset = ImageDataset(df, root_dir=temp_mura_dataset, transform=transform)
    
    # 4 patients * 2 images = 8 images
    assert len(dataset) == 8
    
    # Verify dataset attributes are parsed correctly
    assert len(dataset.patient_ids) == 8
    assert len(dataset.labels) == 8
    
    # Check class balancing in mock generation
    # patient1 (neg), patient2 (pos), patient3 (neg), patient4 (pos)
    # 4 images should be positive, 4 should be negative
    assert sum(dataset.labels) == 4
    
    # Test __getitem__ output
    image, label = dataset[0]
    assert isinstance(image, torch.Tensor)
    assert image.shape == (3, 224, 224)
    assert label.item() in [0.0, 1.0]


def test_densenet_binary_classifier():
    """Verify DenseNetBinaryClassifier output shapes and freezing logic."""
    model = DenseNetBinaryClassifier()
    model.eval()
    
    # Input batch: [batch_size, 3, 224, 224]
    x = torch.randn(2, 3, 224, 224)
    
    # Forward pass predictions
    with torch.no_grad():
        logits = model(x)
        features = model.extract_features(x)
        
    assert logits.shape == (2, 1)
    assert features.shape == (2, 1024)
    
    # Test freezing
    model.freeze_features()
    for param in model.backbone.parameters():
        assert not param.requires_grad
        
    # Test unfreezing
    model.unfreeze_features()
    for param in model.backbone.parameters():
        assert param.requires_grad


def test_patient_level_aggregation():
    """Verify pooling image embeddings to patient-level embeddings."""
    # Mock image embeddings: 6 images from 3 patients
    emb_array = np.array([
        [1.0, 2.0], [3.0, 4.0],  # patient1
        [5.0, 6.0], [7.0, 8.0],  # patient2
        [9.0, 10.0], [11.0, 12.0] # patient3
    ])
    
    rec_df = pd.DataFrame({
        "image_path": [f"img_{i}.png" for i in range(6)],
        "patient_id": ["pat1", "pat1", "pat2", "pat2", "pat3", "pat3"],
        "study_id": ["study1_positive", "study1_positive", "study1_negative", "study1_negative", "study1_positive", "study1_positive"],
        "label": [1, 1, 0, 0, 1, 1]
    })
    
    # Mean pooling aggregation
    pat_embs_mean, df_meta_mean = aggregate_patient_embeddings(emb_array, rec_df, pooling="mean")
    assert pat_embs_mean.shape == (3, 2)
    np.testing.assert_array_almost_equal(pat_embs_mean[0], [2.0, 3.0])
    np.testing.assert_array_almost_equal(pat_embs_mean[1], [6.0, 7.0])
    
    # Max pooling aggregation
    pat_embs_max, df_meta_max = aggregate_patient_embeddings(emb_array, rec_df, pooling="max")
    assert pat_embs_max.shape == (3, 2)
    np.testing.assert_array_almost_equal(pat_embs_max[0], [3.0, 4.0])
    np.testing.assert_array_almost_equal(pat_embs_max[1], [7.0, 8.0])


def test_multimodal_fusion():
    """Verify clinical encoder and multimodal fusion output shapes."""
    batch_size = 3
    clinical_dim = 9
    image_dim = 1024
    clinical_embed_dim = 128
    fusion_dim = 256
    
    # Inputs
    image_emb = torch.randn(batch_size, image_dim)
    clinical_data = torch.randn(batch_size, clinical_dim)
    
    # Initialize networks
    clinical_encoder = ClinicalEncoder(input_dim=clinical_dim, embed_dim=clinical_embed_dim)
    multimodal_fusion = MultimodalFusion(
        clinical_dim=clinical_dim,
        image_dim=image_dim,
        clinical_embed_dim=clinical_embed_dim,
        fusion_dim=fusion_dim
    )
    
    clinical_encoder.eval()
    multimodal_fusion.eval()
    
    with torch.no_grad():
        c_emb = clinical_encoder(clinical_data)
        f_emb = multimodal_fusion(image_emb, clinical_data)
        
    assert c_emb.shape == (batch_size, clinical_embed_dim)
    assert f_emb.shape == (batch_size, fusion_dim)


def test_gradcam(temp_mura_dataset):
    """Verify Grad-CAM forward/backward hooks registration and map dimensions."""
    model = DenseNetBinaryClassifier()
    model.eval()
    
    target_layer = model.backbone.features.denseblock4.denselayer16.conv2
    gradcam = GradCAM(model, target_layer)
    
    # Input tensor [1, 3, 224, 224]
    input_tensor = torch.randn(1, 3, 224, 224)
    
    try:
        heatmap, prob = gradcam.generate(input_tensor)
        assert heatmap.shape == (7, 7)  # DenseNet-121 final block conv shape is 7x7
        assert 0.0 <= prob <= 1.0
    finally:
        gradcam.remove_hooks()


def test_safe_resolve_path():
    """Verify that safe_resolve_path correctly checks traversal and security bounds."""
    from dataset import safe_resolve_path
    
    with tempfile.TemporaryDirectory() as temp_dir:
        real_root = Path(temp_dir).resolve()
        valid_file = real_root / "subdir" / "image.png"
        valid_file.parent.mkdir(parents=True, exist_ok=True)
        valid_file.write_text("dummy", encoding="utf-8")
        
        resolved = safe_resolve_path(real_root, "subdir/image.png")
        assert resolved == valid_file
        
        # 2. Nested path
        resolved_nested = safe_resolve_path(real_root, "subdir/../subdir/image.png")
        assert resolved_nested == valid_file
        
        # 3. Path traversal outside root
        with pytest.raises(ValueError, match="outside root"):
            safe_resolve_path(real_root, "../../outside.png")
            
        # 4. Absolute external path
        with pytest.raises(ValueError, match="outside root"):
            safe_resolve_path(real_root, "/etc/passwd")


def test_missing_and_corrupt_image(temp_mura_dataset):
    """Verify that FileNotFoundError and RuntimeError are raised for missing/corrupted files."""
    # 1. Missing image
    df = pd.DataFrame({"path": ["MURA-v1.1/train/XR_SHOULDER/patient99999/study1_positive/image_nonexistent.png"]})
    dataset = ImageDataset(df, root_dir=temp_mura_dataset)
    with pytest.raises(FileNotFoundError, match="not found"):
        _ = dataset[0]
        
    # 2. Corrupted image
    corrupt_rel_path = "MURA-v1.1/train/XR_SHOULDER/patient00001/study1_positive/image1.png"
    corrupt_abs_path = Path(temp_mura_dataset) / "train/XR_SHOULDER/patient00001/study1_positive/image1.png"
    corrupt_abs_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_abs_path.write_text("NOT_AN_IMAGE_CONTENT", encoding="utf-8")
    
    df_corrupt = pd.DataFrame({"path": [corrupt_rel_path]})
    dataset_corrupt = ImageDataset(df_corrupt, root_dir=temp_mura_dataset)
    with pytest.raises(RuntimeError, match="Failed to open/decode"):
        _ = dataset_corrupt[0]


def test_patient_split_leakage():
    """Verify that split_by_patient ensures complete disjointness without leakage."""
    from dataset import split_by_patient
    
    df = pd.DataFrame({
        "path": [
            "MURA-v1.1/train/XR_SHOULDER/patient00001/study1_pos/image1.png",
            "MURA-v1.1/train/XR_SHOULDER/patient00001/study1_pos/image2.png",
            "MURA-v1.1/train/XR_SHOULDER/patient00002/study1_neg/image1.png",
            "MURA-v1.1/train/XR_SHOULDER/patient00003/study1_pos/image1.png",
        ]
    })
    
    train_df, valid_df = split_by_patient(df, train_ratio=0.5, seed=42)
    
    # Extract patient IDs
    train_patients = set(train_df["patient_id"])
    valid_patients = set(valid_df["patient_id"])
    
    assert train_patients.isdisjoint(valid_patients)
    assert len(train_patients) + len(valid_patients) == 3


def test_label_aggregation_with_conflict():
    """Verify that conflicting study labels are detected and abnormal-dominant (max) rule is applied."""
    from embeddings import aggregate_patient_embeddings
    
    emb_array = np.array([
        [1.0, 1.0], [2.0, 2.0]
    ])
    
    rec_df = pd.DataFrame({
        "image_path": ["img1.png", "img2.png"],
        "patient_id": ["patient00001", "patient00001"],
        "study_id": ["study1_positive", "study2_negative"],
        "label": [1, 0]  # Conflicting study labels!
    })
    
    pat_embs, df_meta = aggregate_patient_embeddings(emb_array, rec_df, pooling="mean")
    
    assert len(df_meta) == 1
    assert df_meta.loc[0, "patient_id"] == "patient00001"
    # Enforces abnormal-dominant (max) rule -> label should be 1
    assert df_meta.loc[0, "label"] == 1
    assert df_meta.loc[0, "label_aggregation_rule"] == "abnormal-dominant"


def test_safe_checkpoint_loading():
    """Verify that validate_checkpoint_path checks format and path traversal correctly."""
    from utils import validate_checkpoint_path
    
    # 1. Invalid extension
    with tempfile.NamedTemporaryFile(suffix=".exe") as tmp:
        with pytest.raises(ValueError, match="Invalid checkpoint extension"):
            validate_checkpoint_path(tmp.name)
            
    # 2. Non-existent checkpoint
    with pytest.raises(FileNotFoundError, match="Checkpoint file not found"):
        validate_checkpoint_path("models/nonexistent_checkpoint.pth")


def test_dataset_mode_behavior(temp_mura_dataset):
    """Verify that dataset real/mock mode behavior is enforced."""
    from train import train_dl_pipeline
    
    # 1. Invalid Mode Config
    config_invalid = {
        "seed": 42,
        "device": "cpu",
        "data": {
            "mode": "invalid_mode",
            "mura_root": temp_mura_dataset
        }
    }
    with pytest.raises(ValueError, match="Unknown data mode"):
        train_dl_pipeline(config_invalid)
        
    # 2. Real mode with missing mura root
    config_real_missing = {
        "seed": 42,
        "device": "cpu",
        "data": {
            "mode": "real",
            "mura_root": "/tmp/nonexistent_dataset_root_123"
        }
    }
    with pytest.raises(FileNotFoundError, match="MURA dataset root not found"):
        train_dl_pipeline(config_real_missing)


def test_secret_and_config_validation():
    """Verify that configuration parses without hardcoded sensitive secrets."""
    from config import load_config
    
    config = load_config("configs/deep_learning.yaml")
    assert "data" in config
    assert "seed" in config
    
    # Check for hardcoded API keys/passwords in config
    for k, v in config.items():
        assert "password" not in str(k).lower()
        assert "key" not in str(k).lower()

