"""Central pipeline orchestrator for clinical Patient Stratification."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Tuple
import numpy as np
import pandas as pd
import yaml

from data_loader import load_patient_data
from feature_engineering import FeatureEngineer
from preprocessing import ClinicalPreprocessingPipeline
from clustering import run_kprototypes
from evaluation import evaluate_clinical_clustering, save_evaluation_metrics
from profiling import profile_cohort_clusters, write_profiling_reports
from explainability import explain_patient_assignment
import visualization as viz
from utils import get_device, set_seeds, setup_logging

logger = logging.getLogger("patient_stratification")


class ClinicalPatientStratificationPipeline:
    """End-to-end ML pipeline for mixed-data patient stratification."""

    def __init__(self, config_path_or_dict: Any = None):
        if isinstance(config_path_or_dict, dict):
            self.config = config_path_or_dict
        else:
            from config import load_config
            self.config = load_config(config_path_or_dict)

        self.output_dir = Path(self.config["output"]["dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Setup logging
        setup_logging(str(self.output_dir))

        # Set seed
        set_seeds(self.config["seed"])

        # Define clinical variable groupings
        self.numerical_cols = [
            "age", "bmi", "disease_duration_years", "morning_stiffness_minutes", 
            "pain_score", "tender_joint_count", "swollen_joint_count", "esr", "crp", "das28"
        ]
        self.categorical_cols = [
            "gender", "smoking_status", "rf_positive", "anti_ccp_positive", 
            "comorbidities", "medication_history", "previous_treatments", "family_history"
        ]
        
        # Mappings for Gower distance calculations
        self.feature_types = {
            "age": "numeric", "bmi": "numeric", "disease_duration_years": "numeric",
            "morning_stiffness_minutes": "numeric", "pain_score": "numeric",
            "tender_joint_count": "numeric", "swollen_joint_count": "numeric",
            "esr": "numeric", "crp": "numeric", "das28": "numeric",
            "gender": "categorical", "smoking_status": "categorical",
            "rf_positive": "binary", "anti_ccp_positive": "binary",
            "comorbidities": "categorical", "medication_history": "categorical",
            "previous_treatments": "categorical", "family_history": "binary"
        }

        logger.info(
            f"Initialized clinical pipeline: Output dir={self.output_dir}, Seed={self.config['seed']}"
        )

    def run(self) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Execute the stratification pipeline."""
        logger.info("Executing Patient Stratification Pipeline...")

        # 1. Load Data
        logger.info("Stage 1: Loading patient data...")
        data_config = self.config["data"]
        raw_df = load_patient_data(
            filepath=data_config["raw_filepath"],
            generate_fallback=data_config.get("generate_mock_data", True),
            fallback_size=data_config.get("mock_patients", 500),
            seed=self.config["seed"]
        )
        logger.info(f"Loaded patient cohort with shape: {raw_df.shape}")

        # Save copies of the raw profiles in output
        raw_df.to_csv(self.output_dir / "patient_profiles.csv", index=False)

        # 2. Preprocessing & Feature Engineering
        logger.info("Stage 2: Running preprocessing and feature engineering...")
        # Fit-transform clinical pipeline
        preprocessor = ClinicalPreprocessingPipeline(
            normalize=self.config["preprocessing"].get("normalize", True)
        )
        df_preprocessed = preprocessor.fit_transform(raw_df)
        
        # Binary flag comorbidity/medication parsing
        engineer = FeatureEngineer()
        df_feats = engineer.fit_transform(df_preprocessed)
        logger.info("Finished preprocessing clinical variable transformations.")

        # 3. Clustering via K-Prototypes
        logger.info("Stage 3: Running K-Prototypes clustering algorithm...")
        kproto_cfg = self.config["clustering"]
        kproto_model, clusters, X_cols = run_kprototypes(
            df_preprocessed=df_preprocessed,
            numerical_cols=self.numerical_cols,
            categorical_cols=self.categorical_cols,
            n_clusters=kproto_cfg["n_clusters"],
            max_iter=kproto_cfg.get("max_iter", 100),
            n_init=kproto_cfg.get("n_init", 10),
            gamma=kproto_cfg.get("gamma", None),
            seed=self.config["seed"]
        )
        
        # Save cluster CSV
        df_out_clusters = pd.DataFrame({
            "patient_id": raw_df["patient_id"],
            "cluster": clusters
        })
        df_out_clusters.to_csv(self.output_dir / "clusters.csv", index=False)
        logger.info("Saved patient cluster mappings.")

        # 4. Evaluation
        logger.info("Stage 4: Evaluating clustering partitions...")
        eval_metrics = evaluate_clinical_clustering(
            df_raw=raw_df,
            df_preprocessed=df_preprocessed,
            clusters=clusters,
            numerical_cols=self.numerical_cols,
            feature_types=self.feature_types
        )
        save_evaluation_metrics(eval_metrics, str(self.output_dir / "evaluation_metrics.json"))
        logger.info(f"Silhouette Score: {eval_metrics.get('silhouette_score'):.4f} | Davies-Bouldin: {eval_metrics.get('davies_bouldin_index'):.4f}")

        # 5. Profiling
        logger.info("Stage 5: Profiling cluster subtypes...")
        summaries = profile_cohort_clusters(raw_df, clusters)
        write_profiling_reports(
            summaries=summaries,
            output_json=str(self.output_dir / "cluster_summary.json"),
            output_csv=str(self.output_dir / "patient_profiles.csv")
        )
        logger.info("Generated subtype clinical profiles.")

        # 6. Explainability
        logger.info("Stage 6: Generating natural language patient explanations...")
        explanations = {}
        for pid in raw_df["patient_id"].tolist():
            exp = explain_patient_assignment(pid, raw_df, clusters, summaries)
            explanations[pid] = exp
        logger.info(f"Generated explanations for {len(explanations)} patients.")

        # 7. Visualization
        logger.info("Stage 7: Projecting clusters for 2D visualizations...")
        pca_coords = viz.compute_pca_projection(df_preprocessed, self.numerical_cols, self.config["seed"])
        umap_coords = viz.compute_umap_projection(df_preprocessed, self.numerical_cols, self.categorical_cols, self.config["seed"])
        
        viz.plot_scatter_projection(
            coords=pca_coords,
            clusters=clusters,
            title="PCA 2D Projection of Clinical Numeric Space",
            save_path=str(self.output_dir / "cluster_visualization.png")
        )
        
        viz.plot_scatter_projection(
            coords=umap_coords,
            clusters=clusters,
            title="UMAP 2D Projection of Mixed Clinical Profile",
            save_path=str(self.output_dir / "umap_visualization.png")
        )
        
        # Calculate feature importances
        df_feats_for_imp = df_feats.drop(columns=["patient_id", "comorbidities", "medication_history", "previous_treatments"], errors="ignore")
        df_imp = viz.plot_unsupervised_feature_importance(
            df_preprocessed=df_feats_for_imp,
            clusters=clusters,
            feature_cols=list(df_feats_for_imp.columns),
            save_path=str(self.output_dir / "feature_importance.png"),
            seed=self.config["seed"]
        )
        df_imp.to_csv(self.output_dir / "feature_statistics.csv", index=False)
        
        # Plot cluster count distributions
        viz.plot_cluster_distributions(clusters, str(self.output_dir / "cohort_distribution.png"))
        logger.info("Visual plots generated.")

        # 8. Export Consolidated Dashboard Data JSON
        logger.info("Stage 8: Exporting dashboard assets data...")
        dashboard_data = {
            "patients": raw_df.to_dict(orient="records"),
            "cluster_assignments": df_out_clusters.to_dict(orient="records"),
            "summaries": summaries,
            "explanations": explanations,
            "feature_importance": df_imp.to_dict(orient="records"),
            "umap_coordinates": [
                {"patient_id": pid, "x": float(u[0]), "y": float(u[1]), "cluster": int(c)}
                for pid, u, c in zip(raw_df["patient_id"], umap_coords, clusters)
            ],
            "pca_coordinates": [
                {"patient_id": pid, "x": float(p[0]), "y": float(p[1]), "cluster": int(c)}
                for pid, p, c in zip(raw_df["patient_id"], pca_coords, clusters)
            ]
        }
        
        with open(self.output_dir / "dashboard_data.json", "w", encoding="utf-8") as f:
            json.dump(dashboard_data, f, indent=4)
            
        logger.info("Pipeline run executed successfully.")
        return raw_df, eval_metrics
