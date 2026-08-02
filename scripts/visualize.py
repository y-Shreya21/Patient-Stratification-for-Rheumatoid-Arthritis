"""Script to regenerate diagnostic plots from saved embeddings and clustering results."""

import argparse
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from patient_stratification.config import load_config
from patient_stratification.data import generate_clinical_data
from patient_stratification.utils import setup_logging
import patient_stratification.visualization as viz


def main():
    parser = argparse.ArgumentParser(
        description="Regenerate Patient Stratification visualizations from saved outputs."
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
    figures_dir = output_dir / "figures"
    embeddings_dir = output_dir / "embeddings"
    clusters_dir = output_dir / "clusters"

    setup_logging(str(output_dir))
    logger = logging.getLogger("patient_stratification")
    logger.info("Starting standalone visualization regeneration...")

    cluster_file = clusters_dir / "patient_clusters_gower.csv"
    pca_file = embeddings_dir / "patient_embeddings_pca50.npz"

    if not cluster_file.exists() or not pca_file.exists():
        logger.error(
            f"Missing required outputs: {cluster_file} and/or {pca_file}. "
            "Please execute train.py first."
        )
        return

    logger.info("Loading cluster assignments and PCA patient embeddings...")
    df_clusters = pd.read_csv(cluster_file)
    tmp_pca = np.load(pca_file)
    pca_embs = tmp_pca["embeddings"]
    patient_ids = tmp_pca["patient_ids"].astype(str).tolist()

    pca_cols = [f"pca_{i}" for i in range(pca_embs.shape[1])]
    df_pca = pd.DataFrame(pca_embs, columns=pca_cols)
    df_pca["patient_id"] = patient_ids

    # Merge PCA embeddings and clusters
    df_all = pd.merge(df_pca, df_clusters, on="patient_id", how="inner")

    # Generate clinical features (reproduce with seed)
    df_clin = generate_clinical_data(patient_ids, seed=config["seed"])
    df_all = pd.merge(df_all, df_clin, on="patient_id", how="left")

    # Load projections if available
    umap_file = embeddings_dir / "umap_projection.npz"
    if umap_file.exists():
        df_all["umap_x"] = np.load(umap_file)["embeddings"][:, 0]
        df_all["umap_y"] = np.load(umap_file)["embeddings"][:, 1]

    tsne_file = embeddings_dir / "tsne_projection.npz"
    if tsne_file.exists():
        df_all["tsne_x"] = np.load(tsne_file)["embeddings"][:, 0]
        df_all["tsne_y"] = np.load(tsne_file)["embeddings"][:, 1]

    # Reconstruct linkage matrix Z if distance matrix exists
    gower_file = embeddings_dir / "gower_distance_matrix.npz"
    if gower_file.exists():
        D = np.load(gower_file)["distance_matrix"]
        condensed = squareform(D, checks=False)
        Z = linkage(condensed, method=config["clustering"]["linkage"])

        logger.info("Regenerating dendrogram plot...")
        viz.plot_dendrogram(Z, str(figures_dir / "dendrogram.png"))

    logger.info("Regenerating symptom boxplots...")
    viz.plot_symptom_boxplots(df_all, str(figures_dir / "symptom_boxplots.png"))

    logger.info("Regenerating prevalence and clinical profile heatmaps...")
    viz.plot_comorbidity_heatmap(
        df_all, str(figures_dir / "comorbidity_heatmap.png")
    )
    viz.plot_clinical_profile_heatmap(
        df_all, str(figures_dir / "clinical_profile_heatmap.png")
    )
    viz.plot_pca_heatmap(df_all, str(figures_dir / "pca_heatmap.png"))

    logger.info("Regenerating projections and radar profiles...")
    viz.plot_umap(df_all, str(figures_dir / "umap_projection.png"))
    viz.plot_tsne(df_all, str(figures_dir / "tsne_projection.png"))
    viz.plot_radar(
        df_all, str(figures_dir / "radar_symptom_profiles.png")
    )

    logger.info(f"All visualizations regenerated inside {figures_dir}.")


if __name__ == "__main__":
    main()
