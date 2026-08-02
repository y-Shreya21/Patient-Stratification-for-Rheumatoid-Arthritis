"""Unit tests for embeddings module."""

import numpy as np
import pandas as pd
import torch
from patient_stratification.embeddings import (
    aggregate_patient_embeddings,
    build_model,
    extract_batch_feats,
)


def test_build_model():
    """Verify that model loads and sets up in evaluation mode."""
    device = torch.device("cpu")
    model = build_model(device)
    assert model is not None
    assert isinstance(model, torch.nn.Module)
    assert not model.training


def test_extract_batch_feats():
    """Verify feature extraction shape on a dummy tensor batch."""
    device = torch.device("cpu")
    model = build_model(device)
    dummy_batch = torch.randn(2, 3, 224, 224)

    feats = extract_batch_feats(model, dummy_batch, device)

    assert isinstance(feats, np.ndarray)
    assert feats.shape == (2, 1024)


def test_aggregate_patient_embeddings():
    """Verify patient-level mean pooling aggregation logic."""
    emb_array = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    rec_df = pd.DataFrame(
        {
            "patient_id": ["patient1", "patient1", "patient2"],
            "image_path": ["path1", "path2", "path3"],
        }
    )

    patient_embs, patient_ids = aggregate_patient_embeddings(emb_array, rec_df)

    assert len(patient_ids) == 2
    assert "patient1" in patient_ids
    assert "patient2" in patient_ids

    # Check that patient1 is mean-pooled: (1+3)/2 = 2.0, (2+4)/2 = 3.0
    p1_idx = patient_ids.index("patient1")
    assert np.allclose(patient_embs[p1_idx], [2.0, 3.0])

    p2_idx = patient_ids.index("patient2")
    assert np.allclose(patient_embs[p2_idx], [5.0, 6.0])
