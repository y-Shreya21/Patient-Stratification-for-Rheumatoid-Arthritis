"""Visualization modules for patient clustering and feature importance."""

import logging
from typing import List
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
import umap.umap_ as umap

# Headless backend setup
matplotlib.use("Agg")

logger = logging.getLogger("patient_stratification")


def compute_pca_projection(df_preprocessed: pd.DataFrame, numerical_cols: List[str], seed: int = 42) -> np.ndarray:
    """Project normalized numerical features to 2D using PCA."""
    nums = [c for c in numerical_cols if c in df_preprocessed.columns]
    X_num = df_preprocessed[nums].values
    pca = PCA(n_components=2, random_state=seed)
    return pca.fit_transform(X_num)


def compute_umap_projection(
    df_preprocessed: pd.DataFrame,
    numerical_cols: List[str],
    categorical_cols: List[str],
    seed: int = 42
) -> np.ndarray:
    """Project combined numerical and categorical preprocessed features to 2D using UMAP."""
    nums = [c for c in numerical_cols if c in df_preprocessed.columns]
    cats = [c for c in categorical_cols if c in df_preprocessed.columns]
    X = df_preprocessed[nums + cats].values
    
    # Use euclidean on normalized representations
    umap_model = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="euclidean", random_state=seed)
    return umap_model.fit_transform(X)


def plot_scatter_projection(
    coords: np.ndarray,
    clusters: np.ndarray,
    title: str,
    save_path: str
) -> None:
    """Generate and save a 2D scatter plot colored by cluster assignments."""
    plt.figure(figsize=(9, 7))
    sns.scatterplot(
        x=coords[:, 0],
        y=coords[:, 1],
        hue=clusters,
        palette="tab10",
        s=70,
        alpha=0.8,
        edgecolor="w"
    )
    plt.title(title, fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Component 1", fontsize=11)
    plt.ylabel("Component 2", fontsize=11)
    plt.legend(title="Subtype", loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_unsupervised_feature_importance(
    df_preprocessed: pd.DataFrame,
    clusters: np.ndarray,
    feature_cols: List[str],
    save_path: str,
    seed: int = 42
) -> pd.DataFrame:
    """Calculate and plot feature importances using a Random Forest Classifier trained on cluster labels."""
    cols = [c for c in feature_cols if c in df_preprocessed.columns]
    X = df_preprocessed[cols].values
    y = clusters
    
    rf = RandomForestClassifier(n_estimators=100, random_state=seed)
    rf.fit(X, y)
    
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    # Extract top features
    df_imp = pd.DataFrame({
        "feature": [cols[i] for i in indices],
        "importance": importances[indices]
    })
    
    # Plot top 12 features
    top_df = df_imp.head(12)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(
        x="importance",
        y="feature",
        data=top_df,
        palette="viridis",
        hue="feature",
        legend=False
    )
    plt.title("Clinical Features Driving Patient Stratification", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Importance Score", fontsize=11)
    plt.ylabel("Clinical Attribute", fontsize=11)
    plt.grid(True, axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    
    return df_imp


def plot_cluster_distributions(clusters: np.ndarray, save_path: str) -> None:
    """Plot and save a cluster count distribution bar chart."""
    df_dist = pd.DataFrame({"cluster": clusters})
    counts = df_dist["cluster"].value_counts().sort_index()
    
    plt.figure(figsize=(8, 5))
    sns.barplot(
        x=counts.index,
        y=counts.values,
        palette="Set2",
        hue=counts.index,
        legend=False
    )
    plt.title("Patient Subtype Cohort Size Distribution", fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Cluster ID", fontsize=11)
    plt.ylabel("Patient Count", fontsize=11)
    
    # Add count labels on top of bars
    for i, v in enumerate(counts.values):
        plt.text(i, v + (max(counts.values)*0.02), str(v), ha="center", fontweight="bold")
        
    plt.grid(True, axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
from typing import List
