"""Configuration manager for clinical patient stratification."""
from __future__ import annotations

import os
from typing import Any

import yaml

DEFAULT_CONFIG: dict[str, Any] = {
    "seed": 42,
    "device": "cpu",
    "data": {
        "raw_filepath": "data/raw/clinical_data.csv",
        "processed_dir": "data/processed",
        "generate_mock_data": True,
        "mock_patients": 500,
    },
    "preprocessing": {
        "normalize": True,
        "impute_missing": "median",
    },
    "clustering": {
        "algorithm": "kprototypes",
        "n_clusters": 4,
        "max_iter": 100,
        "n_init": 10,
        "gamma": None,
    },
    "visualization": {
        "use_umap": True,
    },
    "output": {
        "dir": "outputs",
    },
    "d07": {
        "csv_path": "data/raw/d07_xray/d07.csv",
        "scores_path": None,
        "images_dir": "data/raw/d07_xray/images",
        "processed_dir": "data/processed/d07",
        "n_clusters": 4,
        "batch_size": 4,
        "image_size": 224,
    }
}


def load_config(config_path: str | None = None) -> dict[str, Any]:
    """Load configuration from a YAML file, merging with default values."""
    config = _deep_copy(DEFAULT_CONFIG)
    if config_path and os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            user_config = yaml.safe_load(f)
            if user_config:
                _update_dict(config, user_config)
    return config


def _deep_copy(d: dict[str, Any]) -> dict[str, Any]:
    """Deep copy a nested dictionary."""
    res = {}
    for k, v in d.items():
        if isinstance(v, dict):
            res[k] = _deep_copy(v)
        elif isinstance(v, list):
            res[k] = list(v)
        else:
            res[k] = v
    return res


def _update_dict(base: dict[str, Any], update: dict[str, Any]) -> None:
    """Recursively update a base dictionary with overrides."""
    for k, v in update.items():
        if isinstance(v, dict) and k in base and isinstance(base[k], dict):
            _update_dict(base[k], v)
        else:
            base[k] = v
