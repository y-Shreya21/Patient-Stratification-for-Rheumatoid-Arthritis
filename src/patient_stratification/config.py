"""Configuration management for patient stratification."""

import os
from typing import Any, Dict
import yaml

DEFAULT_CONFIG: Dict[str, Any] = {
    "seed": 42,
    "device": "cpu",
    "data": {
        "mura_root": "/Users/shreyayadav/Downloads/MURA-v1.1",
        "train_csv": "train_image_paths.csv",
        "valid_csv": "valid_image_paths.csv",
        "generate_mock_data": True,
        "mock_patients": 10,
        "mock_images_per_patient": 2,
    },
    "preprocessing": {
        "image_size": 224,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
    },
    "embedding": {
        "model_name": "densenet121",
        "pretrained": True,
        "batch_size": 32,
        "extract_from_scratch": False,
    },
    "dimensionality": {
        "pca_components": 50,
        "umap_neighbors": 20,
        "umap_min_dist": 0.1,
        "umap_metric": "euclidean",
        "tsne_perplexity": 30,
    },
    "clustering": {
        "algorithm": "hierarchical",
        "linkage": "average",
        "n_clusters": 4,
    },
    "output": {
        "dir": "outputs",
        "save_plots": True,
        "save_embeddings": True,
    }
}


def load_config(config_path: str = None) -> Dict[str, Any]:
    """Load configuration from a YAML file, merging with default values.

    Args:
        config_path: Path to the configuration file.

    Returns:
        Dict: Configuration dictionary.
    """
    config = _deep_copy(DEFAULT_CONFIG)
    if config_path and os.path.exists(config_path):
        with open(config_path, "r") as f:
            user_config = yaml.safe_load(f)
            if user_config:
                _update_dict(config, user_config)
    return config


def _deep_copy(d: Dict[str, Any]) -> Dict[str, Any]:
    """Helper to deep copy dictionary."""
    res = {}
    for k, v in d.items():
        if isinstance(v, dict):
            res[k] = _deep_copy(v)
        elif isinstance(v, list):
            res[k] = list(v)
        else:
            res[k] = v
    return res


def _update_dict(base: Dict[str, Any], update: Dict[str, Any]) -> None:
    """Recursively update a dictionary."""
    for k, v in update.items():
        if isinstance(v, dict) and k in base and isinstance(base[k], dict):
            _update_dict(base[k], v)
        else:
            base[k] = v
