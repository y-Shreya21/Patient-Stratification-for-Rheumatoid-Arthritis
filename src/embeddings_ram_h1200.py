"""DenseNet-121 Pretrained Feature Extractor and Embedding Pipeline for RAM-H1200.

Reference:
RAM-H1200: A Unified Evaluation and Dataset on Hand Radiographs for Rheumatoid Arthritis
(Tokyo Tech / RIKEN, arXiv:2605.05616, CC BY-NC-SA 4.0).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

from dataset_ram_h1200 import RAMH1200Dataset

logger = logging.getLogger("patient_stratification")


class DenseNet121Extractor(nn.Module):
    """Pretrained DenseNet-121 feature extractor for radiographic hand embeddings.
    
    Extracts 1024-dimensional feature representations after Global Average Pooling,
    prior to any classification head.
    """
    def __init__(self, freeze: bool = True, weights: Any = None):
        super().__init__()
        # Use torchvision modern weights API
        if weights is None:
            weights = models.DenseNet121_Weights.DEFAULT
        
        self.weights_name = str(weights)
        self.backbone = models.densenet121(weights=weights)
        self.feature_dim = self.backbone.classifier.in_features  # 1024
        
        # Replace classification layer with Identity to extract 1024-D pooled features
        self.backbone.classifier = nn.Identity()
        
        if freeze:
            self.freeze_backbone()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through frozen/active convolutional backbone."""
        return self.backbone(x)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract 1024-dimensional feature embeddings."""
        return self.forward(x)

    def freeze_backbone(self) -> None:
        """Freeze all backbone parameters to prevent gradient updates."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.eval()

    def unfreeze_backbone(self) -> None:
        """Unfreeze backbone parameters for end-to-end fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True


def validate_input_tensor(tensor: torch.Tensor, expected_channels: int = 3, expected_size: int = 224) -> None:
    """Validates tensor shape, dtype, and finite value bounds."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(tensor)}")
    if tensor.ndim != 4:
        raise ValueError(f"Expected 4D batch tensor (B, C, H, W), got shape {tensor.shape}")
    if tensor.shape[1] != expected_channels:
        raise ValueError(f"Expected {expected_channels} channels, got {tensor.shape[1]}")
    if tensor.shape[2] != expected_size or tensor.shape[3] != expected_size:
        raise ValueError(f"Expected spatial dimensions ({expected_size}, {expected_size}), got ({tensor.shape[2]}, {tensor.shape[3]})")
    if not torch.isfinite(tensor).all():
        raise ValueError("Input batch contains NaN or infinite values")


def extract_ram_h1200_embeddings(
    dataset: RAMH1200Dataset,
    model: DenseNet121Extractor | None = None,
    batch_size: int = 32,
    device: str | torch.device = "cpu",
    seed: int = 42,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Extracts 1024-D embeddings for all items in a RAMH1200Dataset deterministically.

    Returns:
        embeddings: np.ndarray of shape (N, 1024), dtype float32.
        manifest_df: pd.DataFrame with metadata alignment for each embedding row.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    device = torch.device(device)
    if model is None:
        model = DenseNet121Extractor(freeze=True)
    
    model.to(device)
    model.eval()
    
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    embeddings_list = []
    manifest_records = []
    
    current_idx = 0
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            validate_input_tensor(images, expected_channels=3, expected_size=dataset.config.image_size)
            
            feats = model(images)
            feats_np = feats.cpu().numpy().astype(np.float32)
            
            # Check for NaN / Inf in batch embeddings
            if not np.isfinite(feats_np).all():
                raise RuntimeError(f"NaN or Inf encountered in extracted embeddings at index {current_idx}")
            
            embeddings_list.append(feats_np)
            
            batch_len = len(feats_np)
            for i in range(batch_len):
                img_fn = str(batch["image_id"][i])
                split_val = str(batch["split"][i])
                rel_path = f"data/raw/ram_h1200/images/{split_val}/{img_fn}"
                
                rec = {
                    "embedding_index": current_idx + i,
                    "image_id": img_fn,
                    "image_path": rel_path,
                    "patient_id": int(batch["patient_id"][i]),
                    "split": split_val,
                    "laterality": str(batch["laterality"][i]),
                    "source_center": str(batch["source_center"][i]),
                    "is_ra": int(batch["is_ra"][i]),
                    "embedding_dimension": int(feats_np.shape[1]),
                    "total_be": float(batch["total_be"][i].item()) if "total_be" in batch else np.nan,
                    "total_jsn": float(batch["total_jsn"][i].item()) if "total_jsn" in batch else np.nan,
                    "total_svdh": float(batch["total_svdh"][i].item()) if "total_svdh" in batch else np.nan,
                }
                manifest_records.append(rec)
            
            current_idx += batch_len
            
    if not embeddings_list:
        return np.empty((0, 1024), dtype=np.float32), pd.DataFrame()
        
    all_embeddings = np.vstack(embeddings_list)
    manifest_df = pd.DataFrame(manifest_records)
    
    return all_embeddings, manifest_df


def compute_embedding_quality_metrics(embeddings: np.ndarray) -> dict[str, Any]:
    """Computes comprehensive numerical quality metrics on extracted embeddings."""
    if len(embeddings) == 0:
        return {
            "num_embeddings": 0,
            "embedding_dim": 0,
            "nan_count": 0,
            "inf_count": 0,
            "zero_vector_count": 0,
            "mean_norm": 0.0,
            "min_norm": 0.0,
            "max_norm": 0.0,
            "std_norm": 0.0,
            "mean_feature_val": 0.0,
            "std_feature_val": 0.0,
        }

    nan_count = int(np.isnan(embeddings).sum())
    inf_count = int(np.isinf(embeddings).sum())
    
    # Compute row norms safely
    norms = np.linalg.norm(np.nan_to_num(embeddings, nan=0.0, posinf=0.0, neginf=0.0), axis=1)
    zero_vectors = int((norms == 0).sum())

    finite_mask = np.isfinite(embeddings)
    mean_val = float(np.mean(embeddings[finite_mask])) if finite_mask.any() else 0.0
    std_val = float(np.std(embeddings[finite_mask])) if finite_mask.any() else 0.0

    return {
        "num_embeddings": int(embeddings.shape[0]),
        "embedding_dim": int(embeddings.shape[1]),
        "nan_count": nan_count,
        "inf_count": inf_count,
        "zero_vector_count": zero_vectors,
        "mean_norm": float(np.mean(norms)),
        "min_norm": float(np.min(norms)),
        "max_norm": float(np.max(norms)),
        "std_norm": float(np.std(norms)),
        "mean_feature_val": mean_val,
        "std_feature_val": std_val,
    }


