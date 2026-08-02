"""Visualization modules for clustering results (dendrogram, boxplots, heatmaps, projections)."""

from math import pi
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram

# Set non-interactive backend by default to avoid GUI/thread errors in scripts
matplotlib.use("Agg")


def plot_dendrogram(Z, save_path: str = None) -> None:
    """Plot hierarchical clustering dendrogram."""
    plt.figure(figsize=(14, 6))
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=40,
        leaf_rotation=90,
        leaf_font_size=10,
        color_threshold=0.7 * max(Z[:, 2]),
    )
    plt.title("Hierarchical Clustering Dendrogram (Gower Distance)")
    plt.xlabel("Merged Clusters")
    plt.ylabel("Distance")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_symptom_boxplots(df_all: pd.DataFrame, save_path: str = None) -> None:
    """Plot boxplots of pain, stiffness, and fatigue across clusters."""
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    sns.boxplot(data=df_all, x="cluster", y="pain_level")
    plt.title("Pain by cluster")
    plt.subplot(1, 3, 2)
    sns.boxplot(data=df_all, x="cluster", y="stiffness")
    plt.title("Stiffness by cluster")
    plt.subplot(1, 3, 3)
    sns.boxplot(data=df_all, x="cluster", y="fatigue")
    plt.title("Fatigue by cluster")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_comorbidity_heatmap(
    df_all: pd.DataFrame, save_path: str = None
) -> None:
    """Plot heatmap of comorbidity prevalence across clusters."""
    comorb_cols = ["htn", "diabetes", "obesity", "depression", "smoker"]
    # Filter only available columns
    cols = [c for c in comorb_cols if c in df_all.columns]
    if not cols:
        return

    comorb_by_cluster = df_all.groupby("cluster")[cols].mean()
    plt.figure(figsize=(8, 4))
    sns.heatmap(comorb_by_cluster, annot=True, fmt=".2f", cmap="Blues")
    plt.title("Comorbidity prevalence by cluster (fraction)")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_clinical_profile_heatmap(
    df_all: pd.DataFrame, save_path: str = None
) -> None:
    """Plot heatmap of overall clinical profile across clusters."""
    clinical_cols = [
        "pain_level",
        "stiffness",
        "fatigue",
        "disease_duration_years",
        "htn",
        "diabetes",
        "obesity",
        "depression",
        "smoker",
    ]
    cols = [c for c in clinical_cols if c in df_all.columns]
    if not cols:
        return

    heat = df_all.groupby("cluster")[cols].mean().round(2)
    plt.figure(figsize=(10, 5))
    sns.heatmap(heat, annot=True, cmap="coolwarm", linewidths=0.5)
    plt.title("Clinical Feature Profiles by Cluster")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_pca_heatmap(df_all: pd.DataFrame, save_path: str = None) -> None:
    """Plot differences in imaging PCA dimensions across clusters."""
    pca_cols = [c for c in df_all.columns if c.startswith("pca_")]
    if not pca_cols:
        return
    # Use first 10 dimensions for heatmap
    pca_cols = pca_cols[:10]

    pca_heat = df_all.groupby("cluster")[pca_cols].mean()
    plt.figure(figsize=(12, 6))
    sns.heatmap(pca_heat, cmap="viridis", annot=False)
    plt.title("Imaging PCA Feature Differences Across Clusters")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_umap(df_all: pd.DataFrame, save_path: str = None) -> None:
    """Plot UMAP projection of multimodal patient embeddings."""
    if "umap_x" not in df_all.columns or "umap_y" not in df_all.columns:
        return

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=df_all,
        x="umap_x",
        y="umap_y",
        hue="cluster",
        palette="tab10",
        s=60,
    )
    plt.title("UMAP Projection of Multimodal Patient Embeddings")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_tsne(df_all: pd.DataFrame, save_path: str = None) -> None:
    """Plot t-SNE projection of multimodal patient embeddings."""
    if "tsne_x" not in df_all.columns or "tsne_y" not in df_all.columns:
        return

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=df_all,
        x="tsne_x",
        y="tsne_y",
        hue="cluster",
        palette="tab10",
        s=60,
    )
    plt.title("t-SNE Projection of Multimodal Patient Embeddings")
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def plot_radar(df_all: pd.DataFrame, save_path: str = None) -> None:
    """Plot symptom radar chart for clusters."""
    features = ["pain_level", "stiffness", "fatigue", "disease_duration_years"]
    cols = [f for f in features if f in df_all.columns]
    if len(cols) < 3:
        return

    cluster_stats = df_all.groupby("cluster")[cols].mean()

    # Normalize for radar plot
    denom = cluster_stats.max() - cluster_stats.min()
    denom = denom.replace(0, 1.0)
    cluster_norm = (cluster_stats - cluster_stats.min()) / denom

    plt.figure(figsize=(8, 8))
    for idx, row in cluster_norm.iterrows():
        values = row.values.flatten().tolist()
        values += values[:1]
        angles = [n / float(len(cols)) * 2 * pi for n in range(len(cols))]
        angles += angles[:1]
        plt.polar(angles, values, label=f"Cluster {idx}")

    plt.title("Cluster Symptom Profiles (Radar Plot)")
    plt.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
