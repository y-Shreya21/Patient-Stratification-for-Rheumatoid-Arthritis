"""Training and validation pipeline for the DenseNet-121 binary classifier."""

import logging
import os
import subprocess  # nosec B404
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import ImageDataset, get_image_transform, load_image_paths_csv
from model import DenseNetBinaryClassifier
from utils import get_device, set_seeds, validate_checkpoint_path

logger = logging.getLogger("patient_stratification")


class EarlyStopping:
    """Early stopping utility to stop training when validation loss stops improving."""

    def __init__(self, patience: int = 5, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        return self.early_stop


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    is_training: bool = True
) -> Tuple[float, float]:
    """Execute a single epoch of training or validation.
    
    Returns:
        Tuple[float, float]: Epoch average loss and accuracy.
    """
    if is_training:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    correct_preds = 0
    total_samples = 0

    with torch.set_grad_enabled(is_training):
        for inputs, targets in loader:
            inputs = inputs.to(device)
            # BCEWithLogitsLoss expects [batch_size, 1] target dimension
            targets = targets.to(device).unsqueeze(1)

            if is_training:
                optimizer.zero_grad()

            logits = model(inputs)
            loss = criterion(logits, targets)

            if is_training:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            
            # Predict probabilities
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()
            correct_preds += (preds == targets).sum().item()
            total_samples += inputs.size(0)

    epoch_loss = running_loss / total_samples
    epoch_acc = correct_preds / total_samples
    return epoch_loss, epoch_acc


def train_stage(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: Any,
    epochs: int,
    device: torch.device,
    early_stopping_patience: int,
    stage_name: str,
    checkpoint_path: str,
    config: Dict[str, Any] = None
) -> Dict[str, List[float]]:
    """Train the model for a specific stage.
    
    Returns:
        Dict of lists containing stage-specific training history.
    """
    logger.info(f"Starting {stage_name} (max epochs: {epochs})...")
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    
    early_stopper = EarlyStopping(patience=early_stopping_patience)
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        # Run train and validation steps
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, is_training=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, is_training=False)

        # Log epoch history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        logger.info(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}"
        )

        # Step scheduler
        if scheduler is not None:
            if isinstance(scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        # Save best model of current stage
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
            
            # Extract git hash deterministically
            git_commit = "unknown"
            try:
                # nosec is applied to subprocess calls since the command array is static and vetted
                git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("utf-8").strip()  # nosec B603 B607
            except Exception as e:
                logger.debug(f"Could not resolve git commit hash: {e}")

            # Create state dictionary package containing security/reproducibility metadata
            checkpoint = {
                "state_dict": model.state_dict(),
                "metadata": {
                    "model_architecture": "DenseNet-121",
                    "framework_version": str(torch.__version__),
                    "creation_time": pd.Timestamp.now().isoformat(),
                    "git_commit": git_commit,
                    "stage": stage_name,
                    "seed": config.get("seed", 42) if config else 42
                }
            }
            torch.save(checkpoint, checkpoint_path)
            logger.info(f"New best validation loss: {val_loss:.4f}. Saved model weights with metadata.")

        # Check early stopping
        if early_stopper(val_loss):
            logger.info(f"Early stopping triggered at epoch {epoch}.")
            break

    return history


def train_dl_pipeline(config: Dict[str, Any]) -> Dict[str, Any]:
    """Execute the end-to-end deep learning training pipeline (Stage 1 and Stage 2)."""
    # 1. Seeding and device selection
    set_seeds(config.get("seed", 42))
    device = get_device(config.get("device", "cpu"))
    logger.info(f"Running deep-learning training on device: {device}")

    # 2. Data directories and loaders
    data_cfg = config["data"]
    mura_root = data_cfg["mura_root"]
    data_mode = data_cfg.get("mode", "real")
    
    logger.info(f"Configured dataset mode: {data_mode}")

    if data_mode == "real":
        # REQUIRE MURA dataset to exist on disk in real mode (no silent fallback)
        if not os.path.exists(mura_root):
            raise FileNotFoundError(
                f"Error: MURA dataset root not found at '{mura_root}' in 'real' mode. "
                "Please verify the dataset exists or set 'data.mode' to 'mock' for testing."
            )
        
        train_csv = os.path.join(mura_root, data_cfg.get("train_csv", "train_image_paths.csv"))
        valid_csv = os.path.join(mura_root, data_cfg.get("valid_csv", "valid_image_paths.csv"))
        
        if not os.path.exists(train_csv) or not os.path.exists(valid_csv):
            raise FileNotFoundError(
                f"Error: MURA train/validation path CSVs not found in 'real' mode. "
                f"Expected paths: '{train_csv}' and '{valid_csv}'."
            )
            
        train_df = load_image_paths_csv(train_csv)
        valid_df = load_image_paths_csv(valid_csv)
        
        # Verify patient overlap between splits to avoid leakage in real mode
        train_patients = set(train_df["path"].apply(lambda x: x.split('/')[-3] if len(x.split('/')) >= 3 else x))
        valid_patients = set(valid_df["path"].apply(lambda x: x.split('/')[-3] if len(x.split('/')) >= 3 else x))
        overlap = train_patients.intersection(valid_patients)
        if overlap:
            logger.warning(
                f"DATA LEAKAGE WARNING: Patients overlap between train and validation splits: {overlap}. "
                "Enforcing split disjointness using split_by_patient."
            )
            # Combine and split cleanly by patient
            combined_df = pd.concat([train_df, valid_df], ignore_index=True)
            from dataset import split_by_patient
            train_df, valid_df = split_by_patient(combined_df, train_ratio=0.8, seed=config.get("seed", 42))

    elif data_mode == "mock":
        logger.info("[MOCK MODE] Explicitly generating disjoint mock MURA dataset...")
        from dataset import generate_mock_dataset
        generate_mock_dataset(
            root_dir=mura_root,
            num_patients=data_cfg.get("mock_patients", 10),
            images_per_patient=data_cfg.get("mock_images_per_patient", 2),
            seed=config.get("seed", 42)
        )
        train_df = load_image_paths_csv(os.path.join(mura_root, data_cfg.get("train_csv", "train_image_paths.csv")))
        valid_df = load_image_paths_csv(os.path.join(mura_root, data_cfg.get("valid_csv", "valid_image_paths.csv")))
    else:
        raise ValueError(f"Unknown data mode '{data_mode}'. Allowed values: 'real', 'mock'")

    # Setup Image datasets
    image_size = config.get("preprocessing", {}).get("image_size", 224)
    train_dataset = ImageDataset(train_df, root_dir=mura_root, transform=get_image_transform(image_size, is_training=True))
    valid_dataset = ImageDataset(valid_df, root_dir=mura_root, transform=get_image_transform(image_size, is_training=False))

    # Log class distribution and split disjointness check
    train_labels = pd.Series(train_dataset.labels)
    valid_labels = pd.Series(valid_dataset.labels)
    
    train_p_ids = set(train_dataset.patient_ids)
    valid_p_ids = set(valid_dataset.patient_ids)
    if not train_p_ids.isdisjoint(valid_p_ids):
        raise ValueError("DATA LEAKAGE: Patient IDs in training and validation splits are not disjoint!")
    
    logger.info(f"Loaded {len(train_dataset)} training images (Class distribution:\n{train_labels.value_counts().to_string()})")
    logger.info(f"Loaded {len(valid_dataset)} validation images (Class distribution:\n{valid_labels.value_counts().to_string()})")
    logger.info(f"Disjointness check passed. Total Train Patients: {len(train_p_ids)} | Valid Patients: {len(valid_p_ids)}")

    # DataLoader
    batch_size = config.get("training", {}).get("batch_size", 4)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)

    # Initialize model
    model = DenseNetBinaryClassifier(dropout_rate=config.get("training", {}).get("dropout", 0.5))
    model = model.to(device)

    # Loss function (binary classification)
    criterion = nn.BCEWithLogitsLoss()

    checkpoint_dir = config.get("output", {}).get("models_dir", "models")
    checkpoint_path = os.path.join(checkpoint_dir, "densenet_ra_best.pth")

    # STAGE 1: Train classification head (conv backbone frozen)
    model.freeze_features()
    s1_cfg = config.get("training", {}).get("stage1", {})
    optimizer_s1 = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=s1_cfg.get("lr", 1e-3),
        weight_decay=s1_cfg.get("weight_decay", 1e-5)
    )
    scheduler_s1 = optim.lr_scheduler.ReduceLROnPlateau(optimizer_s1, mode="min", factor=0.5, patience=2)
    
    history_s1 = train_stage(
        model=model,
        train_loader=train_loader,
        val_loader=valid_loader,
        criterion=criterion,
        optimizer=optimizer_s1,
        scheduler=scheduler_s1,
        epochs=s1_cfg.get("epochs", 5),
        device=device,
        early_stopping_patience=s1_cfg.get("patience", 3),
        stage_name="Stage 1: Classification Head Tuning",
        checkpoint_path=checkpoint_path,
        config=config
    )

    # Load the best model weights safely before starting Stage 2
    if os.path.exists(checkpoint_path):
        validate_checkpoint_path(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model.load_state_dict(checkpoint)
        logger.info("Loaded best Stage 1 weights safely for Stage 2 fine-tuning.")

    # STAGE 2: Fine-tune backbone and head (unfrozen)
    model.unfreeze_features()
    s2_cfg = config.get("training", {}).get("stage2", {})
    optimizer_s2 = optim.Adam(
        model.parameters(),
        lr=s2_cfg.get("lr", 1e-5),
        weight_decay=s2_cfg.get("weight_decay", 1e-5)
    )
    scheduler_s2 = optim.lr_scheduler.ReduceLROnPlateau(optimizer_s2, mode="min", factor=0.5, patience=2)

    history_s2 = train_stage(
        model=model,
        train_loader=train_loader,
        val_loader=valid_loader,
        criterion=criterion,
        optimizer=optimizer_s2,
        scheduler=scheduler_s2,
        epochs=s2_cfg.get("epochs", 5),
        device=device,
        early_stopping_patience=s2_cfg.get("patience", 3),
        stage_name="Stage 2: Full Backbone Fine-Tuning",
        checkpoint_path=checkpoint_path,
        config=config
    )

    # Load the absolute best weights safely across all stages
    if os.path.exists(checkpoint_path):
        validate_checkpoint_path(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model.load_state_dict(checkpoint)
        logger.info(f"Model training complete safely. Best model checkpoint loaded from {checkpoint_path}.")

    return {
        "model": model,
        "history_s1": history_s1,
        "history_s2": history_s2,
        "device": device,
        "train_loader": train_loader,
        "valid_loader": valid_loader,
        "train_dataset": train_dataset,
        "valid_dataset": valid_dataset
    }
