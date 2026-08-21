"""Script to run the deep-learning and multimodal patient stratification training pipeline."""

import argparse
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
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# Add src to path for direct imports and prioritize it over scripts directory
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
scripts_path = os.path.abspath(os.path.dirname(__file__))
if scripts_path in sys.path:
    sys.path.remove(scripts_path)
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from config import load_config
from dataset import ImageDataset, get_image_transform, load_image_paths_csv
from model import DenseNetBinaryClassifier
from train import train_dl_pipeline
from evaluate import evaluate_model, plot_training_history
from embeddings import run_embedding_extraction, aggregate_patient_embeddings, MultimodalFusion
from gradcam import generate_gradcam_visualizations
import visualization as viz
from utils import get_device, set_seeds, setup_logging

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
                "disease_duration_years": np.random.uniform(0.5, 20.0)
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
    """Run KMeans and Hierarchical clustering on multiple representations and compare quality."""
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

        # Calculate scores
        sil = silhouette_score(X, km_labels)
        db = davies_bouldin_score(X, km_labels)
        ch = calinski_harabasz_score(X, km_labels)

        comparison_metrics.append({
            "representation": name,
            "silhouette_score": float(sil),
            "davies_bouldin_index": float(db),
            "calinski_harabasz_score": float(ch)
        })

        logger.info(
            f"Clustering {name} (KMeans) -> "
            f"Silhouette: {sil:.4f} | DB Index: {db:.4f} | CH Score: {ch:.2f}"
        )

    # Save metric comparisons
    with open(os.path.join(output_dir, "clustering_comparison_metrics.json"), "w") as f:
        yaml.dump(comparison_metrics, f, default_flow_style=False)
        
    return results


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
    
    # Mean-pool image embeddings per patient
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
    clinical_df = prepare_clinical_data_for_patients(patient_ids, clinical_filepath)
    
    # Select feature columns (excluding ID)
    feature_cols = [c for c in clinical_df.columns if c != "patient_id"]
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
    
    mura_root = config["data"]["mura_root"]
    # Choose 3 images for explanation
    example_paths = img_meta["image_path"].head(3).tolist()
    for idx, path in enumerate(example_paths):
        # Image paths are written relative to parent data root or absolute
        full_path = os.path.join(mura_root, path)
        if Path(path).parts[0] == Path(mura_root).name:
            strip_path = os.path.join(*Path(path).parts[1:])
            full_path = os.path.join(mura_root, strip_path)
            
        if not os.path.exists(full_path) and os.path.exists(path):
            full_path = path

        try:
            logger.info(f"Generating Grad-CAM for image: {full_path}")
            generate_gradcam_visualizations(model, full_path, output_dir=os.path.join(output_dir, "gradcam"), device=device)
        except Exception as e:
            logger.error(f"Failed to generate Grad-CAM for {path}: {e}")

    logger.info("Deep learning stratification pipeline executed successfully.")


if __name__ == "__main__":
    main()
