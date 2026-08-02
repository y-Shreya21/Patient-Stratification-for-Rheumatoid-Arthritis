"""Dimensionality reduction (PCA, UMAP, t-SNE)."""

from typing import Tuple
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap.umap_ as umap


def run_pca(
    embeddings: np.ndarray, n_components: int = 50, seed: int = 42
) -> Tuple[PCA, np.ndarray]:
    """Fit and apply PCA to reduce dimensions of patient-level embeddings.

    Args:
        embeddings: Patient embeddings [N, D]
        n_components: Number of components.
        seed: Random seed.

    Returns:
        Tuple[PCA, np.ndarray]: Fitted PCA object and the reduced embeddings [N, n_components].
    """
    n_samples, n_features = embeddings.shape
    actual_components = min(n_components, n_samples, n_features)
    pca = PCA(n_components=actual_components, random_state=seed)
    reduced = pca.fit_transform(embeddings)
    return pca, reduced


def run_umap(
    features: np.ndarray,
    n_neighbors: int = 20,
    min_dist: float = 0.1,
    metric: str = "euclidean",
    seed: int = 42,
) -> np.ndarray:
    """Project patient features to 2D using UMAP.

    Args:
        features: Combined clinical and PCA features [N, M].
        n_neighbors: UMAP neighborhood size.
        min_dist: UMAP minimum distance.
        metric: Metric for distance calculation.
        seed: Random seed.

    Returns:
        np.ndarray: Projected 2D coordinates [N, 2].
    """
    umap_model = umap.UMAP(
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric=metric,
        random_state=seed,
    )
    return umap_model.fit_transform(features)


def run_tsne(
    features: np.ndarray, perplexity: float = 30.0, seed: int = 42
) -> np.ndarray:
    """Project patient features to 2D using t-SNE.

    Args:
        features: Combined clinical and PCA features [N, M].
        perplexity: t-SNE perplexity parameter.
        seed: Random seed.

    Returns:
        np.ndarray: Projected 2D coordinates [N, 2].
    """
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=seed)
    return tsne.fit_transform(features)
