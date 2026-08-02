"""Pipeline orchestrator for multimodal Patient Stratification."""

import logging
import os
from pathlib import Path
from typing import Any, Dict, Tuple
import numpy as np
import pandas as pd
import torch

from patient_stratification.clustering import (
    gower_matrix,
    run_hierarchical_clustering,
)
from patient_stratification.config import load_config
from patient_stratification.data import (
    ImageDataset,
    generate_clinical_data,
    generate_mock_dataset,
    load_image_paths_csv,
)
from patient_stratification.dimensionality import run_pca, run_tsne, run_umap
from patient_stratification.embeddings import (
    aggregate_patient_embeddings,
    build_model,
    run_embedding_extraction,
)
from patient_stratification.evaluation import (
    evaluate_clustering,
    save_evaluation_json,
)
from patient_stratification.preprocessing import get_image_transform
from patient_stratification.utils import get_device, set_seeds, setup_logging
import patient_stratification.visualization as viz

logger = logging.getLogger("patient_stratification")


class PatientStratificationPipeline:
    """Orchestrator for the Patient Stratification ML Pipeline."""

    def __init__(self, config_path_or_dict: Any = None):
        if isinstance(config_path_or_dict, dict):
            self.config = config_path_or_dict
        else:
            self.config = load_config(config_path_or_dict)

        self.output_dir = Path(self.config["output"]["dir"])
        self.embeddings_dir = self.output_dir / "embeddings"
        self.clusters_dir = self.output_dir / "clusters"
        self.figures_dir = self.output_dir / "figures"

        # Ensure all output subdirectories exist
        self.embeddings_dir.mkdir(parents=True, exist_ok=True)
        self.clusters_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)

        # Setup logging inside output_dir/logs/
        setup_logging(str(self.output_dir))

        # Set seeds for reproducibility
        set_seeds(self.config["seed"])

        # Determine target execution device
        self.device = get_device(self.config["device"])

        logger.info(
            f"Initialized pipeline: Output directory={self.output_dir}, "
            f"Device={self.device}, Seed={self.config['seed']}"
        )

    def run(self) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Run the end-to-end pipeline stages.

        Returns:
            Tuple[pd.DataFrame, Dict]: Combined patient DataFrame and evaluation metrics.
        """
        logger.info("Starting Patient Stratification Pipeline execution...")

        pca_file = self.embeddings_dir / "patient_embeddings_pca50.npz"
        id_file = self.embeddings_dir / "patient_ids.csv"

        can_skip_extraction = (
            not self.config["embedding"]["extract_from_scratch"]
            and pca_file.exists()
            and id_file.exists()
        )

        if can_skip_extraction:
            logger.info(
                "Found existing patient PCA embeddings. Skipping CNN extraction stage."
            )
            tmp = np.load(pca_file)
            reduced = tmp["embeddings"]
            patient_ids = pd.read_csv(id_file)["patient_id"].astype(str).tolist()
            logger.info(
                f"Loaded {len(patient_ids)} patients. Reduced shape: {reduced.shape}"
            )
        else:
            # 1. Load Data
            logger.info("Stage 1: Loading Data...")
            mura_root = Path(self.config["data"]["mura_root"])
            train_csv = mura_root / self.config["data"]["train_csv"]
            valid_csv = mura_root / self.config["data"]["valid_csv"]

            # If dataset doesn't exist, try to generate a mock dataset
            if not mura_root.exists():
                logger.warning(
                    f"MURA dataset root directory not found at: {mura_root}"
                )
                if self.config["data"]["generate_mock_data"]:
                    logger.info("Generating mock dataset for testing...")
                    generate_mock_dataset(
                        dest_dir=mura_root,
                        num_patients=self.config["data"]["mock_patients"],
                        images_per_patient=self.config["data"][
                            "mock_images_per_patient"
                        ],
                    )
                else:
                    raise FileNotFoundError(
                        f"MURA root directory does not exist: {mura_root}. "
                        "To run without a dataset, set data.generate_mock_data=True."
                    )

            logger.info("Loading image CSV path mappings...")
            train_df = (
                load_image_paths_csv(str(train_csv))
                if train_csv.exists()
                else pd.DataFrame()
            )
            valid_df = (
                load_image_paths_csv(str(valid_csv))
                if valid_csv.exists()
                else pd.DataFrame()
            )

            if len(train_df) == 0 and len(valid_df) == 0:
                raise ValueError(
                    "Both train and validation image mapping CSVs are empty."
                )

            combined_df = pd.concat([train_df, valid_df], ignore_index=True)
            logger.info(f"Loaded mappings for {len(combined_df)} images.")

            # 2. Preprocess
            logger.info("Stage 2: Preprocessing images...")
            transform = get_image_transform(
                image_size=self.config["preprocessing"]["image_size"],
                mean=self.config["preprocessing"]["mean"],
                std=self.config["preprocessing"]["std"],
            )
            dataset = ImageDataset(
                combined_df, root_dir=str(mura_root), transform=transform
            )

            # 3. Extract Embeddings
            logger.info("Stage 3: Loading CNN Model and extracting embeddings...")
            model = build_model(self.device)

            emb_array, rec_df = run_embedding_extraction(
                model=model,
                dataset=dataset,
                batch_size=self.config["embedding"]["batch_size"],
                device=self.device,
            )
            logger.info(f"Extracted image embeddings shape: {emb_array.shape}")

            # Save raw image embeddings
            if self.config["output"]["save_embeddings"]:
                np.savez_compressed(
                    self.embeddings_dir / "image_embeddings_1024.npz",
                    embeddings=emb_array,
                )
                rec_df.to_csv(
                    self.embeddings_dir / "image_embedding_map.csv", index=False
                )
                logger.info("Saved image-level embeddings and mapping.")

            # Aggregate per patient
            logger.info("Aggregating image embeddings per patient...")
            patient_embs, patient_ids = aggregate_patient_embeddings(
                emb_array, rec_df
            )
            logger.info(
                f"Aggregated {len(patient_ids)} patient-level embeddings."
            )

            # Save patient mean embeddings
            np.savez_compressed(
                self.embeddings_dir / "patient_embeddings_mean_1024.npz",
                embeddings=patient_embs,
                patient_ids=np.array(patient_ids),
            )
            pd.DataFrame({"patient_id": patient_ids}).to_csv(
                id_file, index=False
            )

            # Run PCA on patient embeddings
            logger.info("Running PCA reduction to 50 dimensions...")
            pca, reduced = run_pca(
                patient_embs,
                n_components=self.config["dimensionality"]["pca_components"],
                seed=self.config["seed"],
            )

            # Save fitted PCA model using pickle
            import pickle
            pca_model_path = self.output_dir / "models" / "pca_model.pkl"
            with open(pca_model_path, "wb") as f:
                pickle.dump(pca, f)
            logger.info(f"Saved fitted PCA model to {pca_model_path}")

            # Save PCA patient embeddings
            np.savez_compressed(
                pca_file, embeddings=reduced, patient_ids=np.array(patient_ids)
            )
            logger.info("Saved PCA patient embeddings.")

        # 4. Merge Clinical Features
        logger.info("Stage 4: Generating and merging clinical features...")
        df_clin = generate_clinical_data(patient_ids, seed=self.config["seed"])

        # Create combined PCA + clinical DataFrame
        pca_cols = [f"pca_{i}" for i in range(reduced.shape[1])]
        df_pca = pd.DataFrame(reduced, columns=pca_cols)
        df_pca["patient_id"] = patient_ids

        df_all = pd.merge(df_pca, df_clin, on="patient_id", how="left")

        processed_dir = Path(self.config["data"].get("processed_dir", "data/processed"))
        processed_dir.mkdir(parents=True, exist_ok=True)
        df_all.to_csv(processed_dir / "multimodal_patient_data.csv", index=False)
        logger.info(f"Combined features shape: {df_all.shape}")

        # 5. Gower Distance & Clustering
        logger.info("Stage 5: Computing Gower distance and clustering...")
        feature_types = {}
        for c in pca_cols:
            feature_types[c] = "numeric"
        feature_types.update(
            {
                "pain_level": "numeric",
                "stiffness": "numeric",
                "fatigue": "numeric",
                "disease_duration_years": "numeric",
                "htn": "binary",
                "diabetes": "binary",
                "obesity": "binary",
                "depression": "binary",
                "smoker": "binary",
            }
        )

        gower_input = df_all[list(feature_types.keys())].copy()
        D = gower_matrix(gower_input, feature_types=feature_types)

        if self.config["output"]["save_embeddings"]:
            np.savez_compressed(
                self.embeddings_dir / "gower_distance_matrix.npz",
                distance_matrix=D,
            )

        logger.info("Running hierarchical clustering on Gower distance matrix...")
        Z, clusters = run_hierarchical_clustering(
            D,
            linkage_method=self.config["clustering"]["linkage"],
            n_clusters=self.config["clustering"]["n_clusters"],
        )
        df_all["cluster"] = clusters

        # Save clusters
        df_all[["patient_id", "cluster"]].to_csv(
            self.clusters_dir / "patient_clusters_gower.csv", index=False
        )
        logger.info("Saved patient clusters.")

        # 6. Evaluate
        logger.info("Stage 6: Evaluating clustering results...")
        eval_metrics = evaluate_clustering(df_all, D)
        save_evaluation_json(
            eval_metrics, str(self.output_dir / "evaluation.json")
        )
        logger.info(
            f"Clustering silhouette score: {eval_metrics.get('silhouette_score'):.4f}"
        )

        # 7. Dimensionality reduction for visualization
        logger.info(
            "Stage 7: Running UMAP and t-SNE projection for visualization..."
        )
        viz_cols = pca_cols[:20] + [
            "pain_level",
            "stiffness",
            "fatigue",
            "disease_duration_years",
        ]
        X_viz = df_all[viz_cols].values

        try:
            umap_coords = run_umap(
                X_viz,
                n_neighbors=self.config["dimensionality"]["umap_neighbors"],
                min_dist=self.config["dimensionality"]["umap_min_dist"],
                metric=self.config["dimensionality"]["umap_metric"],
                seed=self.config["seed"],
            )
            df_all["umap_x"] = umap_coords[:, 0]
            df_all["umap_y"] = umap_coords[:, 1]
            if self.config["output"]["save_embeddings"]:
                np.savez_compressed(
                    self.embeddings_dir / "umap_projection.npz",
                    embeddings=umap_coords,
                )
        except Exception as e:
            logger.error(f"Failed to run UMAP: {e}")

        try:
            tsne_coords = run_tsne(
                X_viz,
                perplexity=self.config["dimensionality"]["tsne_perplexity"],
                seed=self.config["seed"],
            )
            df_all["tsne_x"] = tsne_coords[:, 0]
            df_all["tsne_y"] = tsne_coords[:, 1]
            if self.config["output"]["save_embeddings"]:
                np.savez_compressed(
                    self.embeddings_dir / "tsne_projection.npz",
                    embeddings=tsne_coords,
                )
        except Exception as e:
            logger.error(f"Failed to run t-SNE: {e}")

        # 8. Save Visualizations
        if self.config["output"]["save_plots"]:
            logger.info("Stage 8: Generating diagnostic plots...")
            viz.plot_dendrogram(Z, str(self.figures_dir / "dendrogram.png"))
            viz.plot_symptom_boxplots(
                df_all, str(self.figures_dir / "symptom_boxplots.png")
            )
            viz.plot_comorbidity_heatmap(
                df_all, str(self.figures_dir / "comorbidity_heatmap.png")
            )
            viz.plot_clinical_profile_heatmap(
                df_all, str(self.figures_dir / "clinical_profile_heatmap.png")
            )
            viz.plot_pca_heatmap(
                df_all, str(self.figures_dir / "pca_heatmap.png")
            )
            viz.plot_umap(df_all, str(self.figures_dir / "umap_projection.png"))
            viz.plot_tsne(df_all, str(self.figures_dir / "tsne_projection.png"))
            viz.plot_radar(
                df_all, str(self.figures_dir / "radar_symptom_profiles.png")
            )
            logger.info(f"Plots saved inside: {self.figures_dir}")

        logger.info("Pipeline execution completed successfully.")
        return df_all, eval_metrics
