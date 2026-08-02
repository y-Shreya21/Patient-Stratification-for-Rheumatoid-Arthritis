"""Unit tests for config module."""

import yaml
from patient_stratification.config import load_config


def test_load_config_defaults():
    """Verify loading default values when no config file is provided."""
    config = load_config()
    assert config["seed"] == 42
    assert config["device"] == "cpu"
    assert config["clustering"]["n_clusters"] == 4
    assert config["preprocessing"]["image_size"] == 224


def test_load_config_with_override(tmp_path):
    """Verify configuration loading successfully merges and overrides defaults."""
    override_config = {
        "seed": 999,
        "device": "cuda",
        "clustering": {"n_clusters": 5},
    }
    config_file = tmp_path / "test_config.yaml"
    with open(config_file, "w", encoding="utf-8") as f:
        yaml.dump(override_config, f)

    config = load_config(str(config_file))
    # Overwritten values
    assert config["seed"] == 999
    assert config["device"] == "cuda"
    assert config["clustering"]["n_clusters"] == 5
    # Default preserved values
    assert config["preprocessing"]["image_size"] == 224
