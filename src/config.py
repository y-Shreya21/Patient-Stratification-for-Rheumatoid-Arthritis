"""Configuration manager for clinical patient stratification."""

import os
from typing import Any, Dict
import yaml

DEFAULT_CONFIG: Dict[str, Any] = {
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
    }
}


def load_config(config_path: str = None) -> Dict[str, Any]:
    """Load configuration from a YAML file, merging with default values."""
    config = _deep_copy(DEFAULT_CONFIG)
    if config_path and os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            user_config = yaml.safe_load(f)
            if user_config:
                _update_dict(config, user_config)
    return config


def _deep_copy(d: Dict[str, Any]) -> Dict[str, Any]:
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


def _update_dict(base: Dict[str, Any], update: Dict[str, Any]) -> None:
    """Recursively update a base dictionary with overrides."""
    for k, v in update.items():
        if isinstance(v, dict) and k in base and isinstance(base[k], dict):
            _update_dict(base[k], v)
        else:
            base[k] = v
