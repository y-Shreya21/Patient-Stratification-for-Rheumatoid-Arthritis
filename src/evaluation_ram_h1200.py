"""Image-Level Baseline Models on Frozen DenseNet-121 Embeddings for RAM-H1200.

Evaluates simple, reproducible linear baselines strictly on patient-disjoint splits:
- Task 1: RA vs Control Disease Classification (Logistic Regression / Ridge)
- Task 2: Structural Joint Damage Prediction (Ridge Regression on total SvdH, BE, JSN)
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge, RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    confusion_matrix,
)

logger = logging.getLogger("patient_stratification")


def verify_split_disjointness(manifest_df: pd.DataFrame) -> None:
    """Verifies that patient sets across train, val, and test splits are strictly disjoint."""
    train_pids = set(manifest_df[manifest_df["split"] == "train"]["patient_id"])
    val_pids = set(manifest_df[manifest_df["split"] == "val"]["patient_id"])
    test_pids = set(manifest_df[manifest_df["split"] == "test"]["patient_id"])

    if train_pids & val_pids:
        raise ValueError(f"Patient leakage between train and val: {train_pids & val_pids}")
    if train_pids & test_pids:
        raise ValueError(f"Patient leakage between train and test: {train_pids & test_pids}")
    if val_pids & test_pids:
        raise ValueError(f"Patient leakage between val and test: {val_pids & test_pids}")


def evaluate_ra_classification_baseline(
    embeddings: np.ndarray,
    manifest_df: pd.DataFrame,
    random_state: int = 42,
) -> dict[str, Any]:
    """Evaluates frozen embedding RA vs Control classification on patient-disjoint splits."""
    verify_split_disjointness(manifest_df)

    train_mask = (manifest_df["split"] == "train").values
    val_mask = (manifest_df["split"] == "val").values
    test_mask = (manifest_df["split"] == "test").values

    X_train, y_train = embeddings[train_mask], manifest_df.loc[train_mask, "is_ra"].values
    X_val, y_val = embeddings[val_mask], manifest_df.loc[val_mask, "is_ra"].values
    X_test, y_test = embeddings[test_mask], manifest_df.loc[test_mask, "is_ra"].values

    clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=random_state)
    clf.fit(X_train, y_train)

    results = {
        "task": "RA vs Control Binary Classification",
        "model": "LogisticRegression(class_weight=balanced)",
        "train_samples": int(len(y_train)),
        "train_patients": int(manifest_df.loc[train_mask, "patient_id"].nunique()),
        "val_samples": int(len(y_val)),
        "val_patients": int(manifest_df.loc[val_mask, "patient_id"].nunique()),
        "test_samples": int(len(y_test)),
        "test_patients": int(manifest_df.loc[test_mask, "patient_id"].nunique()),
        "splits": {},
    }

    for split_name, X, y in [("train", X_train, y_train), ("val", X_val, y_val), ("test", X_test, y_test)]:
        y_pred = clf.predict(X)
        try:
            y_prob = clf.predict_proba(X)[:, 1]
            auc = float(roc_auc_score(y, y_prob)) if len(np.unique(y)) > 1 else 0.5
        except Exception:
            auc = 0.5

        acc = float(accuracy_score(y, y_pred))
        bal_acc = float(balanced_accuracy_score(y, y_pred))
        f1 = float(f1_score(y, y_pred, average="weighted", zero_division=0))
        cm = confusion_matrix(y, y_pred).tolist()

        results["splits"][split_name] = {
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "roc_auc": auc,
            "f1_weighted": f1,
            "confusion_matrix": cm,
        }

    return results


def evaluate_damage_regression_baseline(
    embeddings: np.ndarray,
    manifest_df: pd.DataFrame,
    target_col: str = "total_svdh",
    alpha: float = 10.0,
    random_state: int = 42,
) -> dict[str, Any]:
    """Evaluates frozen embedding joint damage score prediction on patient-disjoint splits."""
    verify_split_disjointness(manifest_df)

    train_mask = (manifest_df["split"] == "train").values
    val_mask = (manifest_df["split"] == "val").values
    test_mask = (manifest_df["split"] == "test").values

    X_train, y_train = embeddings[train_mask], manifest_df.loc[train_mask, target_col].values
    X_val, y_val = embeddings[val_mask], manifest_df.loc[val_mask, target_col].values
    X_test, y_test = embeddings[test_mask], manifest_df.loc[test_mask, target_col].values

    reg = Ridge(alpha=alpha, random_state=random_state)
    reg.fit(X_train, y_train)

    results = {
        "task": f"Joint Damage Score Prediction ({target_col})",
        "target": target_col,
        "model": f"Ridge(alpha={alpha})",
        "train_samples": int(len(y_train)),
        "train_patients": int(manifest_df.loc[train_mask, "patient_id"].nunique()),
        "val_samples": int(len(y_val)),
        "val_patients": int(manifest_df.loc[val_mask, "patient_id"].nunique()),
        "test_samples": int(len(y_test)),
        "test_patients": int(manifest_df.loc[test_mask, "patient_id"].nunique()),
        "splits": {},
    }

    for split_name, X, y in [("train", X_train, y_train), ("val", X_val, y_val), ("test", X_test, y_test)]:
        y_pred = reg.predict(X)
        mae = float(mean_absolute_error(y, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y, y_pred)))
        r2 = float(r2_score(y, y_pred))
        rho, p_val = spearmanr(y, y_pred)
        rho_val = float(rho) if not np.isnan(rho) else 0.0

        results["splits"][split_name] = {
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "spearman_rho": rho_val,
        }

    return results


def run_all_image_baselines(
    embeddings: np.ndarray,
    manifest_df: pd.DataFrame,
) -> dict[str, Any]:
    """Runs the complete suite of image-level frozen baseline tasks."""
    ra_metrics = evaluate_ra_classification_baseline(embeddings, manifest_df)
    svdh_metrics = evaluate_damage_regression_baseline(embeddings, manifest_df, target_col="total_svdh")
    be_metrics = evaluate_damage_regression_baseline(embeddings, manifest_df, target_col="total_be")
    jsn_metrics = evaluate_damage_regression_baseline(embeddings, manifest_df, target_col="total_jsn")

    return {
        "ra_classification": ra_metrics,
        "total_svdh_regression": svdh_metrics,
        "total_be_regression": be_metrics,
        "total_jsn_regression": jsn_metrics,
    }
