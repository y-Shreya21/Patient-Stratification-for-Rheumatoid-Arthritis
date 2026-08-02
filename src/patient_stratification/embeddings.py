"""CNN Embedding extraction and patient-level aggregation."""

import os
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models
from tqdm import tqdm


def build_model(device: torch.device) -> nn.Module:
    """Build DenseNet121 model and load pretrained ImageNet weights.

    Ensures compatibility across PyTorch versions.
    """
    try:
        # Try new weights API first (PyTorch >= 1.13)
        weights = models.DenseNet121_Weights.DEFAULT
        model = models.densenet121(weights=weights)
    except AttributeError:
        # Fallback to deprecated API
        model = models.densenet121(pretrained=True)
    model.eval()
    model.to(device)
    return model


def extract_batch_feats(
    model: nn.Module, batch_tensor: torch.Tensor, device: torch.device
) -> np.ndarray:
    """Extract features from a batch of images using the CNN model."""
    with torch.no_grad():
        feats = model.features(batch_tensor.to(device))  # [B,1024,H,W]
        pooled = F.adaptive_avg_pool2d(feats, (1, 1)).reshape(
            feats.size(0), -1
        )  # [B,1024]
        return pooled.cpu().numpy()


def run_embedding_extraction(
    model: nn.Module,
    dataset,
    batch_size: int = 32,
    device: torch.device = torch.device("cpu"),
    num_workers: int = 0,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Run feature extraction on the entire image dataset in batches.

    Returns:
        Tuple[np.ndarray, pd.DataFrame]: Embeddings matrix and metadata DataFrame.
    """
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    embeddings_list = []
    records = []

    for batch_imgs, batch_paths, batch_pids in tqdm(
        dataloader, desc="Extracting Image Embeddings"
    ):
        feats = extract_batch_feats(model, batch_imgs, device)
        embeddings_list.append(feats)

        for path, pid in zip(batch_paths, batch_pids):
            # Derive split if possible, otherwise use default
            split = "train" if "train" in str(path).lower() else "valid"
            records.append(
                {"image_path": path, "patient_id": pid, "split": split}
            )

    if not embeddings_list:
        return np.zeros((0, 1024)), pd.DataFrame()

    emb_array = np.vstack(embeddings_list)
    rec_df = pd.DataFrame(records)
    return emb_array, rec_df


def aggregate_patient_embeddings(
    emb_array: np.ndarray, rec_df: pd.DataFrame
) -> Tuple[np.ndarray, List[str]]:
    """Aggregate image-level embeddings to patient-level embeddings by taking the mean."""
    if len(rec_df) == 0:
        raise RuntimeError("No records provided for aggregation.")

    D = emb_array.shape[1]
    emb_cols = [f"emb_{i}" for i in range(D)]
    emb_df = pd.DataFrame(emb_array, columns=emb_cols)
    emb_df["patient_id"] = rec_df["patient_id"].values

    # Mean pooling per patient
    patient_group = emb_df.groupby("patient_id").mean(numeric_only=True)
    patient_ids = patient_group.index.astype(str).tolist()
    patient_embs = patient_group.values

    return patient_embs, patient_ids
