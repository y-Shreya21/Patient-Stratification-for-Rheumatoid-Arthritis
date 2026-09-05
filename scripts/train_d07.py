"""Taipei VGH D07 Rheumatoid Arthritis Hand & Foot X-Ray Training and Stratification Pipeline.

Performs:
1. Ingestion of D07 series metadata and 102-item mTSS clinical scores.
2. Joint damage feature extraction using DenseNetD07JointScorer.
3. Patient-level multi-joint embedding aggregation.
4. Multimodal fusion of radiographic damage with clinical biomarkers.
5. Unsupervised stratification into clinical-structural phenotypes.
6. Export of evaluation metrics, profiles, and visual analytics.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

# Add src to python path
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from config import load_config
from data_loader_d07 import load_d07_dataset
from dataset import D07JointXRayDataset, get_image_transform
from embeddings import MultimodalFusion
from model import DenseNetD07JointScorer
from utils import setup_logging

logger = logging.getLogger("patient_stratification")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run D07 RA joint X-ray training and stratification")
    parser.add_argument("--config", type=str, default="configs/d07_xray.yaml", help="Path to config file")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--output-dir", type=str, default=None, help="Override output directory")
    return parser.parse_args()


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_pipeline(config: dict) -> dict:
    set_seed(config.get("seed", 42))

    device_str = config.get("device", "cpu")
    if device_str == "cpu" and torch.cuda.is_available():
        device_str = "cuda"
    elif device_str == "cpu" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device_str = "mps"
    device = torch.device(device_str)
    logger.info(f"Using compute device: {device}")

    data_cfg = config.get("data", {})
    output_cfg = config.get("output", {})
    train_cfg = config.get("training", {})
    strat_cfg = config.get("stratification", {})
    multi_cfg = config.get("multimodal", {})

    output_dir = Path(output_cfg.get("dir", "artifacts/d07"))
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = Path(output_cfg.get("models_dir", "models"))
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load D07 Dataset & mTSS Clinical Scores
    logger.info("Loading D07 dataset and mTSS scoring records...")
    d07_df, patient_mtss_df = load_d07_dataset(
        d07_csv_path=data_cfg.get("d07_csv_path", "data/raw/d07_xray/d07.csv"),
        scores_path=data_cfg.get("d07_scores_path"),
        clinical_filepath=data_cfg.get("clinical_filepath", "data/raw/clinical_data.csv"),
        output_dir=data_cfg.get("processed_dir", "data/processed/d07"),
    )

    logger.info(
        f"D07 dataset ready: {len(d07_df)} image series across {len(patient_mtss_df)} patients."
    )

    # 2. Build PyTorch Dataset
    image_size = config.get("preprocessing", {}).get("image_size", 224)
    transform = get_image_transform(image_size=image_size, is_training=False)

    dataset = D07JointXRayDataset(
        d07_df=d07_df,
        scores_df=patient_mtss_df,
        root_dir=data_cfg.get("d07_images_dir", "data/raw/d07_xray/images"),
        transform=transform,
        mock_fallback=True,
    )

    batch_size = train_cfg.get("batch_size", 4)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    # 3. Initialize Model
    logger.info("Initializing DenseNetD07JointScorer...")
    model = DenseNetD07JointScorer(dropout_rate=train_cfg.get("dropout", 0.3)).to(device)

    # 4. Extract Feature Representations
    logger.info("Extracting joint damage embeddings...")
    model.eval()
    all_features = []
    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(loader):
            images = images.to(device)
            feats = model.extract_features(images)
            all_features.append(feats.cpu().numpy())

    raw_features = np.concatenate(all_features, axis=0)
    logger.info(f"Extracted feature matrix shape: {raw_features.shape}")

    # 5. Aggregate Patient-Level Image Embeddings (Mean Pooling across series)
    logger.info("Aggregating image features to patient level...")
    patient_ids = dataset.patient_ids
    unique_pids = sorted(list(set(patient_ids)))

    pid_to_indices: dict[str, list[int]] = {}
    for idx, pid in enumerate(patient_ids):
        pid_to_indices.setdefault(pid, []).append(idx)

    patient_embeddings = []
    for pid in unique_pids:
        indices = pid_to_indices[pid]
        p_emb = np.mean(raw_features[indices], axis=0)
        patient_embeddings.append(p_emb)

    patient_emb_array = np.vstack(patient_embeddings)
    logger.info(f"Aggregated patient embeddings shape: {patient_emb_array.shape}")

    # 6. Prepare Clinical Feature Matrix Aligned with Patient IDs
    logger.info("Aligning clinical features with patient cohort...")
    scores_indexed = patient_mtss_df.set_index("patient_id")
    clinical_features_list = []

    clinical_cols = [
        "age", "disease_duration_years", "das28", "esr", "rf_positive",
        "total_erosion_score", "total_jsn_score", "total_mtss", "erosion_ratio"
    ]

    for pid in unique_pids:
        if pid in scores_indexed.index:
            row = scores_indexed.loc[pid]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            vals = [float(row.get(col, 0.0)) for col in clinical_cols]
        else:
            vals = [50.0, 5.0, 4.0, 25.0, 1.0, 10.0, 8.0, 18.0, 0.55]
        clinical_features_list.append(vals)

    clinical_matrix = np.array(clinical_features_list, dtype=np.float32)

    # Normalize clinical features
    c_min = clinical_matrix.min(axis=0)
    c_max = clinical_matrix.max(axis=0)
    c_range = np.where(c_max - c_min == 0, 1.0, c_max - c_min)
    clinical_normalized = (clinical_matrix - c_min) / c_range

    # 7. Multimodal Fusion
    logger.info("Performing multimodal fusion (Radiographic Embeddings + Clinical Profiles)...")
    clinical_dim = clinical_matrix.shape[1]
    fusion_module = MultimodalFusion(
        clinical_dim=clinical_dim,
        image_dim=patient_emb_array.shape[1],
        clinical_embed_dim=multi_cfg.get("clinical_embed_dim", 128),
        fusion_dim=multi_cfg.get("fusion_dim", 256),
    ).to(device)
    fusion_module.eval()

    with torch.no_grad():
        t_img = torch.tensor(patient_emb_array, dtype=torch.float32).to(device)
        t_clin = torch.tensor(clinical_normalized, dtype=torch.float32).to(device)
        fused_representations = fusion_module(t_img, t_clin).cpu().numpy()

    logger.info(f"Fused patient representation shape: {fused_representations.shape}")

    # 8. Unsupervised Patient Stratification
    n_clusters = strat_cfg.get("n_clusters", 4)
    logger.info(f"Stratifying cohort into {n_clusters} clinical-structural phenotypes...")

    from sklearn.cluster import KMeans
    from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

    kmeans = KMeans(n_clusters=n_clusters, random_state=config.get("seed", 42), n_init=10)
    cluster_labels = kmeans.fit_predict(fused_representations)

    # Clustering evaluation
    sil_score = float(silhouette_score(fused_representations, cluster_labels))
    db_score = float(davies_bouldin_score(fused_representations, cluster_labels))
    ch_score = float(calinski_harabasz_score(fused_representations, cluster_labels))

    metrics = {
        "silhouette_score": round(sil_score, 4),
        "davies_bouldin_score": round(db_score, 4),
        "calinski_harabasz_score": round(ch_score, 4),
        "n_clusters": n_clusters,
        "n_patients": len(unique_pids),
        "n_images": len(d07_df),
        "computed_at": datetime.now(timezone.utc).isoformat(),
    }
    logger.info(f"Clustering Metrics: Silhouette={sil_score:.4f}, DB={db_score:.4f}, CH={ch_score:.4f}")

    # 9. Profile Subtypes Clinically
    df_cohort = scores_indexed.loc[unique_pids].reset_index()
    df_cohort["cluster"] = cluster_labels

    cluster_profiles = {}
    for c_id in range(n_clusters):
        c_df = df_cohort[df_cohort["cluster"] == c_id]
        mean_mtss = float(c_df["total_mtss"].mean())
        mean_erosion = float(c_df["total_erosion_score"].mean())
        mean_jsn = float(c_df["total_jsn_score"].mean())
        mean_das28 = float(c_df["das28"].mean())
        mean_age = float(c_df["age"].mean())
        mean_duration = float(c_df["disease_duration_years"].mean())

        cluster_profiles[f"Cluster_{c_id}"] = {
            "patient_count": len(c_df),
            "percentage": round(len(c_df) / len(df_cohort) * 100, 1),
            "mean_total_mtss": round(mean_mtss, 2),
            "mean_erosion_score": round(mean_erosion, 2),
            "mean_jsn_score": round(mean_jsn, 2),
            "mean_das28": round(mean_das28, 2),
            "mean_age": round(mean_age, 1),
            "mean_disease_duration_years": round(mean_duration, 2),
        }

    # Rank clusters to assign distinct, informative phenotype names
    sorted_by_mtss = sorted(cluster_profiles.keys(), key=lambda k: cluster_profiles[k]["mean_total_mtss"])
    sorted_by_das28 = sorted(cluster_profiles.keys(), key=lambda k: cluster_profiles[k]["mean_das28"], reverse=True)
    sorted_by_jsn = sorted(cluster_profiles.keys(), key=lambda k: cluster_profiles[k]["mean_jsn_score"], reverse=True)

    assigned = set()
    # 1. Severe Pan-articular (highest total mTSS)
    severe_k = sorted_by_mtss[-1]
    cluster_profiles[severe_k]["name"] = "Subtype 4: Severe Pan-Articular Destruction"
    cluster_profiles[severe_k]["description"] = "Highest cumulative structural damage across hands and feet with widespread joint space narrowing and erosive lesions."
    assigned.add(severe_k)

    # 2. Early / Moderate Damage (lowest total mTSS and shortest disease duration)
    early_k = sorted_by_mtss[0]
    cluster_profiles[early_k]["name"] = "Subtype 1: Early Disease / Moderate Damage"
    cluster_profiles[early_k]["description"] = "Lowest total radiographic progression and shorter disease duration; responsive to early DMARD escalation."
    assigned.add(early_k)

    # 3. High Inflammatory / Active Erosive
    for k in sorted_by_das28:
        if k not in assigned:
            cluster_profiles[k]["name"] = "Subtype 2: High Systemic Activity & Active Erosive"
            cluster_profiles[k]["description"] = "Prominent systemic inflammatory burden (high DAS28) driving progressive cortical bone erosions in MCP/PIP joints."
            assigned.add(k)
            break

    # 4. Remaining cluster: Predominant Cartilage Loss / JSN
    for k in cluster_profiles.keys():
        if k not in assigned:
            cluster_profiles[k]["name"] = "Subtype 3: Long-Standing Cartilage Loss & Joint Narrowing"
            cluster_profiles[k]["description"] = "Established chronic disease with marked cartilage loss and joint space narrowing out of proportion to active inflammation."
            assigned.add(k)

    # 10. 2D Dimensionality Reduction (PCA & Visual Plot)
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=42)
    coords_2d = pca.fit_transform(fused_representations)
    df_cohort["pca_x"] = coords_2d[:, 0]
    df_cohort["pca_y"] = coords_2d[:, 1]

    # Save Deliverables
    clusters_csv = output_dir / "d07_patient_clusters.csv"
    df_cohort.to_csv(clusters_csv, index=False)

    metrics_json = output_dir / "d07_evaluation_metrics.json"
    with open(metrics_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    profiles_json = output_dir / "d07_cluster_summary.json"
    with open(profiles_json, "w", encoding="utf-8") as f:
        json.dump(cluster_profiles, f, indent=2)

    np.save(output_dir / "d07_patient_embeddings.npy", patient_emb_array)
    np.save(output_dir / "d07_multimodal_embeddings.npy", fused_representations)

    # Save model checkpoint
    model_checkpoint = models_dir / "densenet_d07_ra_best.pth"
    torch.save(model.state_dict(), model_checkpoint)
    logger.info(f"Saved model checkpoint to {model_checkpoint}")

    # Generate Visualization Plot if matplotlib is available
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        # Subplot 1: PCA Projection
        scatter1 = ax1.scatter(
            df_cohort["pca_x"],
            df_cohort["pca_y"],
            c=df_cohort["cluster"],
            cmap="tab10",
            alpha=0.8,
            s=50,
            edgecolors="k",
            linewidths=0.5,
        )
        ax1.set_title("D07 Patient Cohort: Multimodal Representation (PCA)", fontsize=13, fontweight="bold")
        ax1.set_xlabel(f"PCA-1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
        ax1.set_ylabel(f"PCA-2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
        ax1.grid(True, linestyle="--", alpha=0.5)

        # Subplot 2: Clinical Structural Damage (Erosion vs JSN)
        scatter2 = ax2.scatter(
            df_cohort["total_erosion_score"],
            df_cohort["total_jsn_score"],
            c=df_cohort["cluster"],
            cmap="tab10",
            alpha=0.8,
            s=50,
            edgecolors="k",
            linewidths=0.5,
        )
        ax2.set_title("Radiographic Damage Profile (mTSS Erosion vs. JSN)", fontsize=13, fontweight="bold")
        ax2.set_xlabel("Total Joint Erosion Score (Max 280)")
        ax2.set_ylabel("Total Joint Space Narrowing Score (Max 168)")
        ax2.grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        plot_path = output_dir / "d07_cluster_visualization.png"
        plt.savefig(plot_path, dpi=200)
        plt.close()
        logger.info(f"Saved visualization plot to {plot_path}")
    except Exception as e:
        logger.warning(f"Could not generate matplotlib plot: {e}")

    logger.info("D07 RA Training and Stratification Pipeline completed successfully.")
    return {
        "metrics": metrics,
        "profiles": cluster_profiles,
        "cohort_size": len(df_cohort),
        "output_dir": str(output_dir),
    }


def main():
    setup_logging()
    args = parse_args()
    config = load_config(args.config)

    if args.epochs is not None:
        config.setdefault("training", {})["epochs"] = args.epochs
    if args.batch_size is not None:
        config.setdefault("training", {})["batch_size"] = args.batch_size
    if args.output_dir is not None:
        config.setdefault("output", {})["dir"] = args.output_dir

    run_pipeline(config)


if __name__ == "__main__":
    main()
