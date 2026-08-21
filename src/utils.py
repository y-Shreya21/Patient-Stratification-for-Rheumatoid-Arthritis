"""Helper utilities for seeding, logging, and device selection."""

import logging
import os
import random
from pathlib import Path

import numpy as np
import torch


def set_seeds(seed: int = 42) -> None:
    """Set random seeds for python random, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def setup_logging(output_dir: str = "outputs") -> logging.Logger:
    """Set up logger to write to console and outputs/logs/pipeline.log."""
    log_dir = Path(output_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "pipeline.log"

    logger = logging.getLogger("patient_stratification")
    logger.setLevel(logging.INFO)

    if logger.handlers:
        logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Console Handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File Handler
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger


def get_device(device_name: str = "cpu") -> torch.device:
    """Resolve compute execution device."""
    name = device_name.lower()
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if name == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def validate_checkpoint_path(checkpoint_path: str) -> None:
    """Validate model checkpoint file path for security.
    
    Ensures file exists, is a valid file, and has allowed model checkpoint extensions.
    Only trusted checkpoints from verified sources should be loaded.
    """
    path = Path(checkpoint_path).resolve()
    
    if path.suffix not in [".pth", ".pt"]:
        raise ValueError(f"Security error: Invalid checkpoint extension '{path.suffix}'. Only .pth and .pt are allowed.")
        
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
        
    if not path.is_file():
        raise ValueError(f"Checkpoint path is not a valid file: {checkpoint_path}")

