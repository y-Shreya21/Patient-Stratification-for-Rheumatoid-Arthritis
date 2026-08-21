"""Evaluation metrics and plotting modules for medical image classification."""

import json
import logging
import os
from typing import Any, Dict, List
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger("patient_stratification")


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    output_dir: str = "artifacts"
) -> Dict[str, Any]:
    """Evaluate classifier on loader and return dictionary of performance metrics.
    
    Computes Accuracy, Precision, Recall/Sensitivity, Specificity, F1-Score, and ROC-AUC.
    """
    model.eval()
    all_targets = []
    all_probs = []
    all_preds = []

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            logits = model(inputs)
            probs = torch.sigmoid(logits)
            
            all_targets.extend(targets.numpy())
            all_probs.extend(probs.cpu().numpy().flatten())

    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)
    all_preds = (all_probs >= 0.5).astype(float)

    # Class distribution statistics
    unique_classes, counts = np.unique(all_targets, return_counts=True)
    class_counts = dict(zip(unique_classes.astype(int).astype(str), counts.tolist()))
    
    # Check if there is imbalance
    class_ratio = ""
    if len(unique_classes) > 1:
        imbalance_ratio = max(counts) / min(counts)
        class_ratio = f"Imbalance Ratio: {imbalance_ratio:.2f}"
        if imbalance_ratio > 2.0:
            logger.warning(f"Class imbalance detected! {class_ratio}")

    # Standard metrics
    acc = accuracy_score(all_targets, all_preds)
    
    # Handle single class edge cases (e.g. if dataset contains only one label)
    if len(np.unique(all_targets)) < 2:
        logger.warning("Only one class present in target set. Precision, Recall, Specificity, and ROC-AUC may be undefined.")
        prec = 1.0 if np.all(all_preds == all_targets) else 0.0
        rec = 1.0 if np.all(all_preds == all_targets) else 0.0
        spec = 1.0 if np.all(all_preds == all_targets) else 0.0
        f1 = 1.0 if np.all(all_preds == all_targets) else 0.0
        roc_auc = 0.5  # default baseline
        cm = confusion_matrix(all_targets, all_preds, labels=[0, 1])
    else:
        prec = precision_score(all_targets, all_preds, zero_division=0)
        rec = recall_score(all_targets, all_preds, zero_division=0)  # Sensitivity
        
        # Specificity (True Negative Rate)
        cm = confusion_matrix(all_targets, all_preds)
        tn, fp, fn, tp = cm.ravel()
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        
        f1 = f1_score(all_targets, all_preds, zero_division=0)
        
        try:
            roc_auc = roc_auc_score(all_targets, all_probs)
        except Exception as e:
            logger.warning(f"Failed to calculate ROC-AUC: {e}")
            roc_auc = 0.5

    metrics = {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall_sensitivity": float(rec),
        "specificity": float(spec),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "class_distribution": class_counts,
        "class_imbalance_description": class_ratio or "Only one class present in data",
        "confusion_matrix": cm.tolist()
    }

    # Save metrics JSON
    os.makedirs(output_dir, exist_ok=True)
    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    logger.info(f"Evaluation metrics saved to {metrics_path}")

    # Generate plots
    plot_evaluation_visualizations(all_targets, all_probs, all_preds, cm, metrics, output_dir)

    return metrics


def plot_evaluation_visualizations(
    targets: np.ndarray,
    probs: np.ndarray,
    preds: np.ndarray,
    cm: np.ndarray,
    metrics: Dict[str, Any],
    output_dir: str
) -> None:
    """Generate and save validation ROC curve and Confusion Matrix plots."""
    # 1. Confusion Matrix Plot
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Normal (0)", "Abnormal (1)"],
                yticklabels=["Normal (0)", "Abnormal (1)"])
    plt.title(f"Confusion Matrix\nAcc: {metrics['accuracy']:.4f} | F1: {metrics['f1_score']:.4f}")
    plt.ylabel("Actual Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150)
    plt.close()

    # 2. ROC Curve Plot (only if there are 2 classes present)
    if len(np.unique(targets)) >= 2:
        plt.figure(figsize=(6, 5))
        fpr, tpr, _ = roc_curve(targets, probs)
        plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {metrics['roc_auc']:.4f})")
        plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate (1 - Specificity)")
        plt.ylabel("True Positive Rate (Sensitivity)")
        plt.title("Receiver Operating Characteristic (ROC)")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "roc_curve.png"), dpi=150)
        plt.close()
    else:
        logger.info("ROC plot skipped: target set contains only 1 unique class.")


def plot_training_history(
    history_s1: Dict[str, List[float]],
    history_s2: Dict[str, List[float]],
    output_dir: str = "artifacts"
) -> None:
    """Plot training and validation curves across the two training stages."""
    epochs_s1 = len(history_s1["train_loss"])
    epochs_s2 = len(history_s2["train_loss"])
    total_epochs = epochs_s1 + epochs_s2

    if total_epochs == 0:
        return

    # Combine lists
    train_loss = history_s1["train_loss"] + history_s2["train_loss"]
    val_loss = history_s1["val_loss"] + history_s2["val_loss"]
    train_acc = history_s1["train_acc"] + history_s2["train_acc"]
    val_acc = history_s1["val_acc"] + history_s2["val_acc"]

    epochs_range = range(1, total_epochs + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Loss Curve
    axes[0].plot(epochs_range, train_loss, "b-", label="Train Loss")
    axes[0].plot(epochs_range, val_loss, "r-", label="Val Loss")
    if epochs_s1 > 0:
        axes[0].axvline(x=epochs_s1, color="gray", linestyle="--", label="Stage 2 Start")
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    # Accuracy Curve
    axes[1].plot(epochs_range, train_acc, "b-", label="Train Acc")
    axes[1].plot(epochs_range, val_acc, "r-", label="Val Acc")
    if epochs_s1 > 0:
        axes[1].axvline(x=epochs_s1, color="gray", linestyle="--", label="Stage 2 Start")
    axes[1].set_title("Training & Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, "training_curves.png"), dpi=150)
    plt.close()
    logger.info(f"Training curves saved to {os.path.join(output_dir, 'training_curves.png')}")
