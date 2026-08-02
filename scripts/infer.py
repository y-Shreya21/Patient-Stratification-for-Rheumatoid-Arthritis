"""Script to run inference (cluster assignment) on new patient profiles."""

import argparse
import logging
import os
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from patient_stratification.data import resolve_path
from patient_stratification.embeddings import build_model, extract_batch_feats
from patient_stratification.preprocessing import get_image_transform
from patient_stratification.utils import get_device


def main():
    parser = argparse.ArgumentParser(
        description="Infer cluster assignment for a new patient profile."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/inference.yaml",
        help="Path to YAML inference configuration file.",
    )
    args = parser.parse_args()

    # Load inference config
    if not os.path.exists(args.config):
        print(f"Error: Inference configuration file not found at {args.config}")
        return

    with open(args.config, "r", encoding="utf-8") as f:
        inf_config = yaml.safe_load(f)

    output_dir = Path(inf_config.get("output_dir", "outputs"))
    patient_info = inf_config.get("patient", {})
    patient_id = patient_info.get("id", "new_patient")

    # Set up basic logging
    logger = logging.getLogger("patient_stratification_inference")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    logger.info(f"Running inference for patient: {patient_id}")

    # Load trained patient data
    train_data_path = Path("data/processed/multimodal_patient_data.csv")
    cluster_path = output_dir / "clusters" / "patient_clusters_gower.csv"

    if not train_data_path.exists() or not cluster_path.exists():
        logger.error(
            "Training data or cluster mappings not found. Please run the training pipeline first."
        )
        return

    df_train_all = pd.read_csv(train_data_path)
    df_clusters = pd.read_csv(cluster_path)

    if "cluster" not in df_train_all.columns:
        df_train_all = pd.merge(
            df_train_all, df_clusters, on="patient_id", how="inner"
        )

    # 1. Process images (dynamically detect PCA dimensions from training data)
    pca_cols = [c for c in df_train_all.columns if c.startswith("pca_")]
    pca_dim = len(pca_cols)
    pca_features = np.zeros(pca_dim)

    image_paths = patient_info.get("images", [])
    if image_paths:
        logger.info(
            f"Loading and extracting image embeddings for {len(image_paths)} images..."
        )
        device = get_device(inf_config.get("device", "cpu"))
        model = build_model(device)
        transform = get_image_transform()

        img_embs = []
        for p in image_paths:
            try:
                from PIL import Image

                img = Image.open(p).convert("RGB")
                img_tensor = transform(img).unsqueeze(0)
                emb = extract_batch_feats(model, img_tensor, device)
                img_embs.append(emb[0])
            except Exception as e:
                logger.warning(
                    f"Failed to extract features for image path {p}: {e}"
                )

        if img_embs:
            patient_emb = np.mean(img_embs, axis=0)  # [1024]
            pca_model_path = output_dir / "models" / "pca_model.pkl"
            if pca_model_path.exists():
                with open(pca_model_path, "rb") as f:
                    pca = pickle.load(f)
                pca_features = pca.transform(patient_emb.reshape(1, -1))[0]
                logger.info(
                    "Successfully projected image embeddings into PCA space."
                )
            else:
                logger.warning(
                    "PCA model not found in outputs/models. Using zeros for PCA features."
                )
    else:
        logger.info(
            "No images provided. PCA image features defaulted to zero."
        )

    # 2. Reconstruct features vector
    new_patient_features = {}
    for i, c in enumerate(pca_cols):
        new_patient_features[c] = pca_features[i]

    clinical_info = patient_info.get("clinical", {})
    new_patient_features.update(clinical_info)

    # 3. Compute Gower distance to each patient in training cohort
    logger.info("Computing Gower distances to training cohort...")
    numeric_cols = pca_cols + [
        "pain_level",
        "stiffness",
        "fatigue",
        "disease_duration_years",
    ]
    binary_cols = ["htn", "diabetes", "obesity", "depression", "smoker"]

    # Calculate numeric feature ranges for scaling
    ranges = {}
    for c in numeric_cols:
        col_min = df_train_all[c].min()
        col_max = df_train_all[c].max()
        col_range = col_max - col_min
        ranges[c] = col_range if col_range > 0 else 1.0

    distances = []
    for _, row in df_train_all.iterrows():
        # Numeric contribution (scaled Manhattan distance)
        num_diff = 0.0
        for c in numeric_cols:
            num_diff += abs(new_patient_features[c] - row[c]) / ranges[c]
        d_num = num_diff / len(numeric_cols)

        # Binary contribution (Hamming distance)
        bin_diff = 0.0
        for c in binary_cols:
            bin_diff += (
                1.0 if float(new_patient_features[c]) != float(row[c]) else 0.0
            )
        d_bin = bin_diff / len(binary_cols)

        # Simple average across numeric and binary categories
        dist = (d_num + d_bin) / 2.0
        distances.append(dist)

    df_train_all["distance_to_new"] = distances

    # Compute average distance to each cluster
    cluster_distances = df_train_all.groupby("cluster")[
        "distance_to_new"
    ].mean()
    logger.info(
        f"Mean distance to training clusters:\n{cluster_distances.to_string()}"
    )

    assigned_cluster = int(cluster_distances.idxmin())
    logger.info(
        f"Assigned Patient {patient_id} -> Cluster {assigned_cluster} (minimum mean Gower distance)"
    )

    # Save predictions
    pred_dir = output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_file = pred_dir / f"prediction_{patient_id}.csv"

    results = {
        "patient_id": [patient_id],
        "assigned_cluster": [assigned_cluster],
    }
    for c in cluster_distances.index:
        results[f"mean_dist_cluster_{c}"] = [float(cluster_distances[c])]

    pd.DataFrame(results).to_csv(pred_file, index=False)
    logger.info(f"Predictions saved to {pred_file}")


if __name__ == "__main__":
    main()
