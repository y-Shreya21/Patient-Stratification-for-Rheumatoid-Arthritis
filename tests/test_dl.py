"""Unit tests for the deep-learning and multimodal patient stratification components."""

import os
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
