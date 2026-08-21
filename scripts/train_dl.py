"""Script to run the deep-learning and multimodal patient stratification training pipeline."""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Any, List
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
import torchvision
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# Add src to path for direct imports and prioritize it over scripts directory
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
scripts_path = os.path.abspath(os.path.dirname(__file__))
if scripts_path in sys.path:
    sys.path.remove(scripts_path)
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from config import load_config
from dataset import ImageDataset, get_image_transform, load_image_paths_csv, safe_resolve_path
from model import DenseNetBinaryClassifier
from train import train_dl_pipeline
from evaluate import evaluate_model, plot_training_history
from embeddings import run_embedding_extraction, aggregate_patient_embeddings, MultimodalFusion
from gradcam import generate_gradcam_visualizations
import visualization as viz
from utils import get_device, set_seeds, setup_logging
from data_validation import validate_dataset

logger = logging.getLogger("patient_stratification")


def prepare_clinical_data_for_patients(
    patient_ids: list,
    multimodal_csv_path: str = "data/processed/multimodal_patient_data.csv"
) -> pd.DataFrame:
    """Load clinical features aligned with image patient IDs.
    
    Generates realistic fallback features if the ID is missing.
    """
    if os.path.exists(multimodal_csv_path):
        clinical_df = pd.read_csv(multimodal_csv_path)
    else:
        logger.warning(f"Multimodal clinical CSV not found at {multimodal_csv_path}. Creating blank DataFrame.")
        clinical_df = pd.DataFrame(columns=["patient_id"])

    # Ensure patient_id is string and index it
    clinical_df["patient_id"] = clinical_df["patient_id"].astype(str)
    clinical_df = clinical_df.set_index("patient_id")

    clinical_features = []
    
    # Feature columns to extract
    feature_cols = [
        "pain_level", "stiffness", "fatigue", "htn", "diabetes", 
        "obesity", "depression", "smoker", "disease_duration_years"
    ]

    np.random.seed(42)
    for pid in patient_ids:
        pid_str = str(pid)
        if pid_str in clinical_df.index:
            row = clinical_df.loc[pid_str]
            # Handle duplicates if any by taking first
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            feats = row[feature_cols].to_dict()
            feats["data_source"] = "synthetic"  # Mark provenance explicitly
        else:
            # Fallback mock values
            feats = {
                "pain_level": np.random.uniform(2.0, 8.5),
                "stiffness": np.random.uniform(1.0, 8.0),
                "fatigue": np.random.uniform(2.0, 9.0),
                "htn": np.random.choice([0, 1], p=[0.7, 0.3]),
                "diabetes": np.random.choice([0, 1], p=[0.8, 0.2]),
                "obesity": np.random.choice([0, 1], p=[0.75, 0.25]),
                "depression": np.random.choice([0, 1], p=[0.8, 0.2]),
                "smoker": np.random.choice([0, 1], p=[0.85, 0.15]),
                "disease_duration_years": np.random.uniform(0.5, 20.0),
                "data_source": "generated_fallback"  # Mark provenance explicitly
            }
        feats["patient_id"] = pid_str
        clinical_features.append(feats)

    return pd.DataFrame(clinical_features)


def perform_clustering_comparison(
    embeddings_dict: Dict[str, np.ndarray],
    patient_ids: list,
    n_clusters: int = 4,
    output_dir: str = "artifacts",
    seed: int = 42
) -> pd.DataFrame:
    """Run KMeans and Hierarchical clustering on multiple representations and compare quality.
    
    Evaluates both algorithms across Silhouette, Davies-Bouldin, and Calinski-Harabasz metrics.
    """
    results = pd.DataFrame({"patient_id": patient_ids})
    comparison_metrics = []

    for name, X in embeddings_dict.items():
        if len(X) < n_clusters:
            logger.warning(f"Skipping clustering for {name}: too few samples ({len(X)}) for {n_clusters} clusters.")
            continue

        # 1. KMeans Clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
        km_labels = kmeans.fit_predict(X)
        results[f"cluster_kmeans_{name}"] = km_labels + 1  # 1-indexed

        # 2. Hierarchical (Ward Linkage) Clustering
        Z = linkage(X, method="ward")
        hc_labels = fcluster(Z, t=n_clusters, criterion="maxclust")
        results[f"cluster_hierarchical_{name}"] = hc_labels

        # Calculate scores for KMeans
        km_sil = silhouette_score(X, km_labels)
        km_db = davies_bouldin_score(X, km_labels)
        km_ch = calinski_harabasz_score(X, km_labels)

        # Calculate scores for Hierarchical
        hc_sil = silhouette_score(X, hc_labels - 1)
        hc_db = davies_bouldin_score(X, hc_labels - 1)
        hc_ch = calinski_harabasz_score(X, hc_labels - 1)

        comparison_metrics.append({
            "representation": name,
            "kmeans": {
                "silhouette_score": float(km_sil),
                "davies_bouldin_index": float(km_db),
                "calinski_harabasz_score": float(km_ch)
            },
            "hierarchical": {
                "silhouette_score": float(hc_sil),
                "davies_bouldin_index": float(hc_db),
                "calinski_harabasz_score": float(hc_ch)
            }
        })

        logger.info(
            f"Clustering {name} (KMeans) -> "
            f"Silhouette: {km_sil:.4f} | DB Index: {km_db:.4f} | CH Score: {km_ch:.2f}"
        )
        logger.info(
            f"Clustering {name} (Hierarchical) -> "
            f"Silhouette: {hc_sil:.4f} | DB Index: {hc_db:.4f} | CH Score: {hc_ch:.2f}"
        )

    # Save metric comparisons
    comparison_path = os.path.join(output_dir, "clustering_comparison_metrics.json")
    with open(comparison_path, "w", encoding="utf-8") as f:
        json.dump(comparison_metrics, f, indent=4)
        
    return results


def save_run_metadata(config: dict, device_name: str, output_dir: str):
    """Save training run metadata for scientific reproducibility and security auditing."""
    import subprocess  # nosec B404
    from datetime import datetime, timezone
    
    git_commit = "unknown"
    try:
        # nosec is applied to subprocess calls since the command array is static and vetted
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("utf-8").strip()  # nosec B603 B607
    except Exception as e:
        logger.debug(f"Could not resolve git commit hash: {e}")
        
    # Sanitize config to remove local absolute paths
    safe_config = {}
    for k, v in config.items():
        if isinstance(v, dict):
            safe_config[k] = {sk: (os.path.basename(str(sv)) if "filepath" in sk or "root" in sk or "dir" in sk else sv) for sk, sv in v.items()}
        else:
            safe_config[k] = v
            
    metadata = {
        "random_seed": config.get("seed", 42),
        "python_version": sys.version.split()[0],
        "pytorch_version": str(torch.__version__),
        "torchvision_version": str(torchvision.__version__),
        "device": str(device_name),
        "git_commit": git_commit,
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "configuration": safe_config,
        "dataset_mode": config["data"].get("mode", "real"),
        "dataset_source": "synthetic" if config["data"].get("mode", "real") == "mock" else "MURA"
    }
    
    path = os.path.join(output_dir, "run_metadata.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
    logger.info(f"Run metadata saved safely to {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Run deep learning and multimodal patient stratification."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/deep_learning.yaml",
        help="Path to YAML configuration file.",
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)
    output_dir = config.get("output", {}).get("dir", "artifacts")
    os.makedirs(output_dir, exist_ok=True)

    # Setup Logging to outputs/logs/pipeline.log and console
    setup_logging(output_dir)

    logger.info("==================================================")
    logger.info("STAGE 0: Dataset Validation and Security Auditing")
    logger.info("==================================================")
    
    # Run verification check on raw/mock dataset
    validate_dataset(config)

    logger.info("==================================================")
    logger.info("STAGE 1 & 2: DenseNet-121 Training and Fine-Tuning")
    logger.info("==================================================")
    
    # Run the two-stage training loop
    train_results = train_dl_pipeline(config)
    model = train_results["model"]
    device = train_results["device"]
    valid_loader = train_results["valid_loader"]
    history_s1 = train_results["history_s1"]
    history_s2 = train_results["history_s2"]

    logger.info("Plotting training loss and accuracy curves...")
    plot_training_history(history_s1, history_s2, output_dir=output_dir)

    logger.info("==================================================")
    logger.info("STAGE 3: Medical-ML Performance Evaluation")
    logger.info("==================================================")
    
    # Run full classification evaluation on validation loader
    eval_metrics = evaluate_model(model, valid_loader, device, output_dir=output_dir)
    logger.info(f"Accuracy: {eval_metrics['accuracy']:.4f} | ROC-AUC: {eval_metrics['roc_auc']:.4f}")

    # Inject dataset mode/source parameters into metrics JSON for validation integrity
    metrics_path = os.path.join(output_dir, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics_data = json.load(f)
        metrics_data["dataset_mode"] = config["data"].get("mode", "real")
        metrics_data["dataset_source"] = "synthetic" if config["data"].get("mode", "real") == "mock" else "MURA"
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(metrics_data, f, indent=4)

    logger.info("==================================================")
    logger.info("STAGE 4: RA-Specific Embedding Extraction")
    logger.info("==================================================")
    
    # Run embedding extraction on validation dataset
    val_dataset = train_results["valid_dataset"]
    img_embs, img_meta = run_embedding_extraction(model, val_dataset, batch_size=config["training"]["batch_size"], device=device)
    
    # Save image embeddings
    np.save(os.path.join(output_dir, "image_embeddings.npy"), img_embs)
    img_meta.to_csv(os.path.join(output_dir, "image_embedding_metadata.csv"), index=False)
    logger.info(f"Saved {len(img_meta)} image embeddings to artifacts/image_embeddings.npy.")

    logger.info("==================================================")
    logger.info("STAGE 5: Patient-Level Aggregation")
    logger.info("==================================================")
    
    # Pool image embeddings per patient
    pat_embs, pat_meta = aggregate_patient_embeddings(img_embs, img_meta, pooling="mean")
    np.save(os.path.join(output_dir, "patient_embeddings.npy"), pat_embs)
    pat_meta.to_csv(os.path.join(output_dir, "patient_embedding_metadata.csv"), index=False)
    logger.info(f"Saved {len(pat_meta)} patient aggregated embeddings.")

    logger.info("==================================================")
    logger.info("STAGE 6: Clinical Data + Multimodal Fusion")
    logger.info("==================================================")
    
    # Load and align clinical features with the patients present in our subset
    patient_ids = pat_meta["patient_id"].tolist()
    clinical_filepath = config["data"].get("clinical_filepath", "data/processed/multimodal_patient_data.csv")
    
    # Provenance warning for synthetic clinical features
    if os.path.exists(clinical_filepath):
        clinical_df = pd.read_csv(clinical_filepath)
        is_synthetic = True
        if "data_source" in clinical_df.columns:
            is_synthetic = "synthetic" in [s.lower() for s in clinical_df["data_source"].unique()]
            
        if is_synthetic:
            logger.warning(
                "WARNING: The multimodal experiment uses synthetic clinical features "
                "and should not be interpreted as clinical validation."
            )
            
    clinical_df = prepare_clinical_data_for_patients(patient_ids, clinical_filepath)
    
    # Select feature columns (excluding ID and source)
    feature_cols = [c for c in clinical_df.columns if c not in ["patient_id", "data_source"]]
    X_clinical = clinical_df[feature_cols].values.astype(np.float32)

    # Standardize clinical features
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_clinical_scaled = scaler.fit_transform(X_clinical)

    # Initialize Multimodal fusion network
    clinical_dim = X_clinical_scaled.shape[1]
    fusion_net = MultimodalFusion(
        clinical_dim=clinical_dim,
        image_dim=1024,
        clinical_embed_dim=128,
        fusion_dim=256
    )
    fusion_net.eval()
    
    # Execute multimodal projection
    with torch.no_grad():
        t_pat_embs = torch.tensor(pat_embs, dtype=torch.float32)
        t_clinical = torch.tensor(X_clinical_scaled, dtype=torch.float32)
        fused_embs_torch = fusion_net(t_pat_embs, t_clinical)
        fused_embs = fused_embs_torch.numpy()

    np.save(os.path.join(output_dir, "patient_embeddings_multimodal.npy"), fused_embs)
    logger.info("Successfully completed clinical-image multimodal fusion.")

    logger.info("==================================================")
    logger.info("STAGE 7: Patient Clustering and Visualization")
    logger.info("==================================================")
    
    # Perform clustering on:
    # A. Precalculated Image embeddings (ImageNet or local mean-pooled)
    # B. Fused Multimodal representations
    embeddings_to_compare = {
        "image_only": pat_embs,
        "multimodal": fused_embs
    }
    
    clust_df = perform_clustering_comparison(
        embeddings_dict=embeddings_to_compare,
        patient_ids=patient_ids,
        n_clusters=config.get("clustering", {}).get("n_clusters", 4),
        output_dir=output_dir,
        seed=config.get("seed", 42)
    )
    
    # Add labels for output
    clust_df["cluster"] = clust_df["cluster_kmeans_multimodal"] if "cluster_kmeans_multimodal" in clust_df.columns else clust_df["cluster_kmeans_image_only"]
    clust_df.to_csv(os.path.join(output_dir, "patient_clusters_deep_learning.csv"), index=False)
    logger.info("Saved clusters to artifacts/patient_clusters_deep_learning.csv")

    # Generate PCA and UMAP plots for the fused embeddings
    pca_coords = viz.compute_pca_projection(pd.DataFrame(fused_embs), list(range(fused_embs.shape[1])), config["seed"])
    viz.plot_scatter_projection(
        coords=pca_coords,
        clusters=clust_df["cluster"].values,
        title="PCA 2D Projection of Multimodal Fused Space",
        save_path=os.path.join(output_dir, "patient_clusters_pca_dl.png")
    )

    try:
        umap_coords = viz.compute_umap_projection(pd.DataFrame(fused_embs), list(range(fused_embs.shape[1])), [], config["seed"])
        viz.plot_scatter_projection(
            coords=umap_coords,
            clusters=clust_df["cluster"].values,
            title="UMAP 2D Projection of Multimodal Fused Space",
            save_path=os.path.join(output_dir, "patient_clusters_umap_dl.png")
        )
    except Exception as e:
        logger.warning(f"UMAP projection skipped: {e}")

    logger.info("==================================================")
    logger.info("STAGE 8: Grad-CAM Heatmap Explainability")
    logger.info("==================================================")
    
    # Choose 3 images for explanation
    mura_root = config["data"]["mura_root"]
    example_paths = img_meta["image_path"].head(3).tolist()
    for idx, path in enumerate(example_paths):
        # Image paths are written relative to parent data root or absolute
        try:
            full_path = safe_resolve_path(mura_root, path)
            logger.info(f"Generating Grad-CAM for image: {full_path}")
            generate_gradcam_visualizations(model, str(full_path), output_dir=os.path.join(output_dir, "gradcam"), device=device)
        except Exception as e:
            logger.error(f"Failed to generate Grad-CAM for {path}: {e}")

    # 9. Save Run Metadata
    save_run_metadata(config, device, output_dir)
    logger.info("Deep learning stratification pipeline executed successfully.")


if __name__ == "__main__":
    main()
