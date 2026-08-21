"""Embedding extraction, patient aggregation, and multimodal feature fusion."""

import logging
import os
from typing import Any, Dict, Tuple, Union
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import ImageDataset
from model import DenseNetBinaryClassifier
from utils import validate_checkpoint_path

logger = logging.getLogger("patient_stratification")


def build_model(device: torch.device, checkpoint_path: str = "models/densenet_ra_best.pth") -> nn.Module:
    """Load model with trained weights safely or fallback to default weights.
    
    Validates checkpoint path before loading and enforces weights_only=True. Only trusted
    checkpoints should be loaded.
    """
    model = DenseNetBinaryClassifier()
    if os.path.exists(checkpoint_path):
        try:
            # Security validation
            validate_checkpoint_path(checkpoint_path)
            # Safe checkpoint load
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
            if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                model.load_state_dict(checkpoint["state_dict"])
            else:
                model.load_state_dict(checkpoint)
            logger.info(f"Loaded trained classifier weights safely from {checkpoint_path}")
        except Exception as e:
            logger.error(f"Failed to load checkpoint from {checkpoint_path} safely. Error: {e}")
            raise
    else:
        logger.info(f"Checkpoint not found at {checkpoint_path}. Using default pre-trained DenseNet-121 backbone.")
    model = model.to(device)
    model.eval()
    return model


def run_embedding_extraction(
    model: nn.Module,
    dataset: ImageDataset,
    batch_size: int = 4,
    device: Union[str, torch.device] = "cpu"
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Extract 1024-dimensional features for each image in the dataset."""
    device = torch.device(device)
    model.to(device)
    model.eval()
    
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    embeddings = []
    
    logger.info(f"Extracting image embeddings for {len(dataset)} images...")
    with torch.no_grad():
        for inputs, _ in loader:
            inputs = inputs.to(device)
            # Extract representations before custom classifier head
            feats = model.extract_features(inputs)
            embeddings.append(feats.cpu().numpy())
            
    emb_array = np.concatenate(embeddings, axis=0)
    
    # Metadata record mapping DataFrame
    rec_df = pd.DataFrame({
        "image_path": dataset.image_paths,
        "patient_id": dataset.patient_ids,
        "study_id": dataset.study_ids,
        "label": dataset.labels
    })
    
    return emb_array, rec_df


def aggregate_patient_embeddings(
    emb_array: np.ndarray,
    rec_df: pd.DataFrame,
    pooling: str = "mean"
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Aggregate multiple image embeddings per patient.
    
    Supports 'mean' and 'max' pooling for features. 
    Implements a strict, deterministic patient-level label aggregation rule:
    abnormal-dominant (max): if a patient has any positive/abnormal study, their patient-level label is 1; otherwise 0.
    Identifies and logs any conflicting study labels.
    """
    logger.info(f"Aggregating image embeddings at patient level using '{pooling}' pooling...")
    
    # Keep track of unique patients in stable order
    unique_patients = rec_df["patient_id"].unique()
    
    aggregated_embeddings = []
    patient_metadata = []
    
    for pid in unique_patients:
        # Find indices corresponding to this patient
        idxs = rec_df[rec_df["patient_id"] == pid].index.values
        patient_embs = emb_array[idxs]
        
        # Pool features
        if pooling == "max":
            pooled = np.max(patient_embs, axis=0)
        else:
            pooled = np.mean(patient_embs, axis=0)
            
        aggregated_embeddings.append(pooled)
        
        # Get patient label and study context
        sub_df = rec_df.iloc[idxs]
        
        # Group by study_id to get study-level labels
        study_labels = sub_df.groupby("study_id")["label"].first()
        unique_study_labels = study_labels.unique()
        
        # Conflict detection
        if len(unique_study_labels) > 1:
            logger.warning(
                f"Conflicting study labels detected for patient {pid}: {study_labels.to_dict()}. "
                f"Applying abnormal-dominant (max) rule."
            )
            patient_label = int(np.max(unique_study_labels))
            rule_applied = "abnormal-dominant"
        else:
            patient_label = int(unique_study_labels[0])
            rule_applied = "unanimous"

        # Unique study IDs joined
        studies_list = ",".join(sub_df["study_id"].unique())
        
        patient_metadata.append({
            "patient_id": pid,
            "label": patient_label,
            "study_id": studies_list,
            "images_count": len(idxs),
            "label_aggregation_rule": rule_applied
        })
        
    patient_emb_array = np.vstack(aggregated_embeddings)
    df_patient_meta = pd.DataFrame(patient_metadata)
    
    logger.info(f"Aggregated {len(emb_array)} images into {len(patient_emb_array)} patient representations.")
    return patient_emb_array, df_patient_meta


class ClinicalEncoder(nn.Module):
    """Multi-Layer Perceptron (MLP) clinical encoder model."""

    def __init__(self, input_dim: int, embed_dim: int = 128, dropout_rate: float = 0.2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # If input shape is 1D (single sample), add batch dimension
        if len(x.shape) == 1:
            x = x.unsqueeze(0)
        return self.encoder(x)


class MultimodalFusion(nn.Module):
    """Fused Multimodal representation pipeline (Image Embedding + Clinical features)."""

    def __init__(
        self,
        clinical_dim: int,
        image_dim: int = 1024,
        clinical_embed_dim: int = 128,
        fusion_dim: int = 256,
        dropout_rate: float = 0.2
    ):
        super().__init__()
        self.clinical_encoder = ClinicalEncoder(
            input_dim=clinical_dim,
            embed_dim=clinical_embed_dim,
            dropout_rate=dropout_rate
        )
        
        combined_dim = image_dim + clinical_embed_dim
        
        self.fusion_layer = nn.Sequential(
            nn.Linear(combined_dim, fusion_dim * 2),
            nn.BatchNorm1d(fusion_dim * 2),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.BatchNorm1d(fusion_dim),
            nn.ReLU()
        )

    def forward(self, image_emb: torch.Tensor, clinical_data: torch.Tensor) -> torch.Tensor:
        """Fuse patient image embeddings with their clinical features."""
        # 1. Encode clinical features
        clinical_emb = self.clinical_encoder(clinical_data)
        
        # 2. Concatenate
        combined = torch.cat([image_emb, clinical_emb], dim=1)
        
        # 3. Fuse representation
        fused = self.fusion_layer(combined)
        return fused
