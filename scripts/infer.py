"""Script to run inference and explain patient cluster assignments."""

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from evaluation import gower_distance_matrix
from explainability import explain_patient_assignment
from profiling import profile_cohort_clusters

logger = logging.getLogger("patient_stratification_inference")
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")


def main():
    parser = argparse.ArgumentParser(
        description="Infer cluster assignment and explain stratification for a new patient profile."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/inference.yaml",
        help="Path to YAML inference configuration file.",
    )
    args = parser.parse_args()

    if not os.path.exists(args.config):
        logger.error(f"Inference config not found at {args.config}")
        return

    with open(args.config, "r", encoding="utf-8") as f:
        inf_config = yaml.safe_load(f)

    output_dir = Path(inf_config.get("output_dir", "outputs"))
    patient_info = inf_config.get("patient", {})
    patient_id = patient_info.get("id", "new_patient")
    patient_clinical = patient_info.get("clinical", {})

    logger.info(f"Running clinical stratification inference for patient: {patient_id}")

    # Load cohort data
    raw_cohort_path = Path("data/raw/clinical_data.csv")
    cluster_path = output_dir / "clusters.csv"

    if not raw_cohort_path.exists() or not cluster_path.exists():
        logger.error(
            "Training cohort or cluster mappings not found. Please run scripts/train.py first."
        )
        return

    df_cohort = pd.read_csv(raw_cohort_path)
    df_clusters = pd.read_csv(cluster_path)
    clusters = df_clusters["cluster"].values

    # 1. Calculate Gower distance to the cohort
    # We append the new patient to the cohort, compute Gower distance, and read the distances
    df_new_patient = pd.DataFrame([patient_clinical])
    df_new_patient["patient_id"] = patient_id
    
    # Reorder columns to match
    cols = [c for c in df_cohort.columns if c in df_new_patient.columns]
    df_new_patient = df_new_patient[cols]
    
    # Concatenate
    df_combined = pd.concat([df_cohort[cols], df_new_patient], ignore_index=True)
    
    feature_types = {
        "age": "numeric", "bmi": "numeric", "disease_duration_years": "numeric",
        "morning_stiffness_minutes": "numeric", "pain_score": "numeric",
        "tender_joint_count": "numeric", "swollen_joint_count": "numeric",
        "esr": "numeric", "crp": "numeric", "das28": "numeric",
        "gender": "categorical", "smoking_status": "categorical",
        "rf_positive": "binary", "anti_ccp_positive": "binary",
        "comorbidities": "categorical", "medication_history": "categorical",
        "previous_treatments": "categorical", "family_history": "binary"
    }
    
    logger.info("Computing Gower distances of the new patient against training cohort...")
    D = gower_distance_matrix(df_combined, feature_types)
    
    # Distance from new patient (last row) to all cohort members
    distances_to_cohort = D[-1, :-1]
    
    # Compute average Gower distance per cluster
    df_dist = pd.DataFrame({
        "cluster": clusters,
        "distance": distances_to_cohort
    })
    mean_cluster_distances = df_dist.groupby("cluster")["distance"].mean()
    logger.info(f"Mean Gower distance to each cluster:\n{mean_cluster_distances.to_string()}")
    
    assigned_cluster = int(mean_cluster_distances.idxmin())
    
    # 2. Generate explanation
    # Create cluster summaries using existing cohort
    summaries = profile_cohort_clusters(df_cohort, clusters)
    
    # Append the new patient with its predicted cluster to df_cohort for explaining
    df_cohort_with_new = pd.concat([df_cohort, df_new_patient], ignore_index=True)
    new_clusters = np.append(clusters, assigned_cluster)
    
    explanation = explain_patient_assignment(patient_id, df_cohort_with_new, new_clusters, summaries)
    
    logger.info("\n==================================================")
    logger.info(explanation["explanation_text"])
    logger.info("==================================================")
    
    # Save output predictions
    pred_dir = output_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_file = pred_dir / f"prediction_{patient_id}.csv"
    
    results = {
        "patient_id": [patient_id],
        "assigned_cluster": [assigned_cluster],
    }
    for c in mean_cluster_distances.index:
        results[f"mean_dist_cluster_{c}"] = [float(mean_cluster_distances[c])]
        
    pd.DataFrame(results).to_csv(pred_file, index=False)
    logger.info(f"Predictions successfully saved to {pred_file}")


if __name__ == "__main__":
    main()
