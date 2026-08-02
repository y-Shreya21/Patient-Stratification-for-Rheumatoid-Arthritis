"""Script to regenerate diagnostic plots from saved clinical outputs."""

import argparse
import logging
import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from config import load_config
from preprocessing import ClinicalPreprocessingPipeline
from feature_engineering import FeatureEngineer
from utils import setup_logging
import visualization as viz

logger = logging.getLogger("patient_stratification")


def main():
    parser = argparse.ArgumentParser(
        description="Regenerate Patient Stratification visualizations from saved clinical outputs."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = Path(config["output"]["dir"])
    setup_logging(str(output_dir))

    logger.info("Starting standalone visualization regeneration...")

    raw_file = Path(config["data"]["raw_filepath"])
    cluster_file = output_dir / "clusters.csv"

    if not raw_file.exists() or not cluster_file.exists():
        logger.error(
            f"Missing required outputs: {raw_file} and/or {cluster_file}. "
            "Please execute train.py first."
        )
        return

    logger.info("Loading clinical features and cluster assignments...")
    df_raw = pd.read_csv(raw_file)
    df_clusters = pd.read_csv(cluster_file)
    clusters = df_clusters["cluster"].values

    numerical_cols = [
        "age", "bmi", "disease_duration_years", "morning_stiffness_minutes", 
        "pain_score", "tender_joint_count", "swollen_joint_count", "esr", "crp", "das28"
    ]
    categorical_cols = [
        "gender", "smoking_status", "rf_positive", "anti_ccp_positive", 
        "comorbidities", "medication_history", "previous_treatments", "family_history"
    ]

    # Preprocess
    preprocessor = ClinicalPreprocessingPipeline(normalize=True)
    df_preprocessed = preprocessor.fit_transform(df_raw)
    
    # Feature engineering
    engineer = FeatureEngineer()
    df_feats = engineer.fit_transform(df_preprocessed)

    # PCA/UMAP
    logger.info("Computing 2D projections...")
    pca_coords = viz.compute_pca_projection(df_preprocessed, numerical_cols, config["seed"])
    umap_coords = viz.compute_umap_projection(df_preprocessed, numerical_cols, categorical_cols, config["seed"])

    # Plot
    logger.info("Generating and saving plots...")
    viz.plot_scatter_projection(
        coords=pca_coords,
        clusters=clusters,
        title="PCA 2D Projection of Clinical Numeric Space",
        save_path=str(output_dir / "cluster_visualization.png")
    )
    
    viz.plot_scatter_projection(
        coords=umap_coords,
        clusters=clusters,
        title="UMAP 2D Projection of Mixed Clinical Profile",
        save_path=str(output_dir / "umap_visualization.png")
    )
    
    df_feats_for_imp = df_feats.drop(columns=["patient_id", "comorbidities", "medication_history", "previous_treatments"], errors="ignore")
    viz.plot_unsupervised_feature_importance(
        df_preprocessed=df_feats_for_imp,
        clusters=clusters,
        feature_cols=list(df_feats_for_imp.columns),
        save_path=str(output_dir / "feature_importance.png"),
        seed=config["seed"]
    )
    
    viz.plot_cluster_distributions(clusters, str(output_dir / "cohort_distribution.png"))

    logger.info(f"All visualizations regenerated inside {output_dir}.")


if __name__ == "__main__":
    main()
